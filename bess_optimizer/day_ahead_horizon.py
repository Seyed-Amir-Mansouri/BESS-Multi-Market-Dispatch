"""Compare a daily charge reset with a rolling two-day day-ahead plan."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .auction_calibration import WINDOW_DAYS
from .auction_history import confirmed_issues, gate_times
from .day_ahead_recourse import paired_history, solve_recourse
from .day_ahead_study import (
    DAY_AHEAD_RISK, PUBLISHED_SHAPE, RECENT_SHAPE, SCENARIOS, confirmed_prices, fitted_shape, published_history,
    shape_risk_comparison, summarize,
)
from .dispatch import Battery, PrefixCashLimit, TradingCosts, battery_model, load_solution, make_solver, solve_dispatch, trade_profit
from .forecast import feature_frame, verified_day_ahead_lags
from .market import MADRID, Market
from .omie import atomic_write
from .price_timing import timing_scores
from .activation_risk import REPEAT_CALL_QUANTILE, REPEAT_FIELDS, read_activation_history, repeat_call_fractions, repeat_guard_settings
from .reserve_day_ahead import capacity_forecast, plan_reserve_before_auction
from .weighted_price_timing import weighted_timing

RESET = "Daily charge reset"
CARRY = "Rolling two-day plan"
ALIGNED_CARRY = "Rolling plan with aligned price levels"
GUARDED_CARRY = "Rolling plan with a charge buffer"
CASH_LIMITED_CARRY = "Rolling plan with a cash limit"
SCENARIO_CARRY = "Two-day scenarios with one plan"
RECOURSE_CARRY = "Two-day scenarios with a forecast update"
TIMED_CARRY = "Rolling plan with trade-weighted prices"
RESERVE_CARRY = "Day-ahead plan with aFRR headroom"
OVERNIGHT_MARGIN_FRACTION = 0.25
CASH_TAIL_PROBABILITY = 0.10
RESET_ORACLE = "Perfect foresight with daily reset"
REFERENCE = "Perfect foresight"
FORWARD_FEATURES = ("quarter", "weekday", "year_sin", "year_cos", "lag_2d", "lag_7d", "lag_14d", "previous_week_mean")


def previous_intraday_spread(history, auctions, decision):
    preceding = Market.IDA1 if decision == Market.IDA2 else Market.IDA2
    earlier = auctions.loc[auctions["market"].eq(preceding) & auctions["status"].eq("cleared")].copy()
    local = pd.to_datetime(earlier["delivery_utc"], utc=True, format="mixed").dt.tz_convert(MADRID)
    earlier["date"] = local.dt.tz_localize(None).dt.normalize()
    earlier["quarter"] = local.dt.hour * 4 + local.dt.minute // 15
    earlier["issued"] = confirmed_issues(earlier["volume_report_issued_at"], gate_times(earlier["date"], preceding))
    prices = earlier.dropna(subset=["issued"]).groupby(["date", "quarter"]).agg(
        price=("price_eur_mwh", "mean"), issued=("issued", "max")
    )
    yesterday = history["date"] - pd.Timedelta(days=1)
    matching = prices.reindex(pd.MultiIndex.from_arrays([yesterday, history["quarter"]])).reset_index(drop=True)
    known_price = matching["price"].where(matching["issued"].lt(gate_times(yesterday, decision)))
    return known_price.to_numpy() - history["lag_1d"].to_numpy()


def forward_forecast(inputs, settings, timeline, *, as_of=Market.DAY_AHEAD, lead_days=1):
    if lead_days not in (1, 2) or (lead_days == 2 and as_of != Market.DAY_AHEAD):
        raise ValueError("The third delivery day forecast requires the day-ahead gate")
    history = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    nearest_lag = lead_days + 1
    history = history.assign(**verified_day_ahead_lags(history, as_of, lead_days=lead_days,
                                                       lag_days=(1, nearest_lag, 7, 14)),
                             known_at=confirmed_prices(history))
    features = list(FORWARD_FEATURES)
    features[features.index("lag_2d")] = f"lag_{nearest_lag}d"
    if as_of != Market.DAY_AHEAD:
        if as_of not in (Market.IDA2, Market.IDA3):
            raise ValueError("Intraday forward forecasts support the second and third auctions")
        history["previous_intraday_spread"] = previous_intraday_spread(history, inputs[0], as_of)
        features.extend(("lag_1d", "previous_intraday_spread"))
    history["anchor"] = history["previous_week_mean"].fillna(0.)
    next_day = pd.Timedelta(days=1)
    train_end, calibration_end = (pd.Timestamp(settings[key]) for key in ("train_end", "calibration_end"))
    train, calibration, audit = published_history(history, train_end + next_day, calibration_end + next_day)
    model = lgb.train({"objective": "quantile", "alpha": 0.5, "verbosity": -1, "learning_rate": 0.045,
                       "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                       "deterministic": True, "force_col_wise": True},
                      lgb.Dataset(train[features], label=train["price_eur_mwh"] - train["anchor"]),
                      num_boost_round=220)
    error = calibration["price_eur_mwh"] - calibration["anchor"] - model.predict(calibration[features], num_threads=2)
    rows = history.set_index("delivery_utc").loc[timeline]
    prices = rows["anchor"].to_numpy() + model.predict(rows[features], num_threads=2) + error.median()
    return prices, rows["price_eur_mwh"].to_numpy(), audit


def simulate(data, battery, costs, solver, *, cash_paths=None, cash_budget_eur=None, paired_paths=None, recourse_seconds=6.,
             timing_prices=None, reserve_prices=None, reserve_solver=None, reserve_recovery_quarters=8,
             activation_history=None, combine_full_call=False, repeat_call_quantile=REPEAT_CALL_QUANTILE):
    """Commit one day's schedule, carrying its charge into the next solve."""
    if battery.target_soc_mwh != battery.initial_soc_mwh:
        raise ValueError("The comparison needs equal charge at the start and end of the full evaluation")
    if (cash_paths is None) != (cash_budget_eur is None):
        raise ValueError("Supply both cash scenarios and a cash budget")
    if (paired_paths is not None or timing_prices is not None or reserve_prices is not None) and cash_paths is None:
        raise ValueError("The experimental plans require the same first-day cash limit")
    actual = data["price_eur_mwh"].to_numpy()
    duration = data["duration_minutes"].to_numpy() / 60
    current_prices = data["forecast_eur_mwh"].to_numpy()
    if timing_prices is not None and (timing_prices.shape != current_prices.shape or not np.isfinite(timing_prices).all()):
        raise ValueError("Trade-weighted prices must cover each delivery interval")
    if reserve_prices is not None and reserve_prices.shape != (len(data), 2):
        raise ValueError("Reserve forecasts must align with both directions of the delivery day")
    forward_prices = data["forward_price_eur_mwh"].to_numpy()
    horizon_oracle = solve_dispatch(actual, duration, battery, costs, solver)
    days = list(data.groupby("date", sort=True).indices.values())
    strategies = (CARRY, ALIGNED_CARRY, GUARDED_CARRY)
    if cash_paths is not None:
        strategies += (CASH_LIMITED_CARRY,)
    if paired_paths is not None:
        strategies += (SCENARIO_CARRY, RECOURSE_CARRY)
    if timing_prices is not None:
        strategies += (TIMED_CARRY,)
    soc = dict.fromkeys(strategies, battery.initial_soc_mwh)
    margin = battery.usable_mwh * OVERNIGHT_MARGIN_FRACTION
    low, high = max(0., battery.initial_soc_mwh - margin), min(battery.usable_mwh, battery.initial_soc_mwh + margin)
    output = []
    for i, today in enumerate(days):
        hours = duration[today]
        forecast = current_prices[today]
        tomorrow = days[i + 1] if i + 1 < len(days) else np.array([], dtype=int)
        future_hours = np.concatenate([hours, duration[tomorrow]])
        reset = solve_dispatch(forecast, hours, battery, costs, solver)
        oracle = solve_dispatch(actual[today], hours, battery, costs, solver)
        comparison = [(RESET, reset, battery.initial_soc_mwh, slice(None), 0.),
                      (RESET_ORACLE, oracle, battery.initial_soc_mwh, slice(None), 0.),
                      (REFERENCE, horizon_oracle, horizon_oracle.soc_mwh[today[0] - 1] if i else battery.initial_soc_mwh,
                       today, 0.)]
        # Use today's earlier forecast from the same forward model to put the
        # two price curves on the same scale. Tomorrow retains the forward
        # model's own change in level between the delivery days.
        alignment = float(np.median(forecast) - np.median(forward_prices[today]))
        forecast_cash_tail, optimize_status = {}, {}
        reserve_result = None
        duty = None
        for strategy in strategies:
            shift = 0. if strategy == CARRY else alignment
            today_prices = timing_prices[today] if strategy == TIMED_CARRY else forecast
            prices = np.concatenate([today_prices, forward_prices[tomorrow] + shift])
            opening = soc[strategy]
            cash_guarded = strategy in (CASH_LIMITED_CARRY, SCENARIO_CARRY, RECOURSE_CARRY, TIMED_CARRY)
            guarded = cash_guarded or strategy == GUARDED_CARRY
            bounds = (len(today) - 1, low, high) if guarded and tomorrow.size else None
            opening_battery = replace(battery, initial_soc_mwh=opening, terminal_soc_mwh=battery.target_soc_mwh)
            cash_limit = None
            rolling = None
            if cash_guarded and tomorrow.size:
                day = pd.Timestamp(data["date"].iloc[today[0]])
                scenarios = cash_paths[day]
                reference = solve_dispatch(forecast, hours, opening_battery, costs, solver)
                cash_limit = PrefixCashLimit(scenarios, reference.settle(scenarios, costs, hours=hours).sum(axis=1), cash_budget_eur)
                if strategy in (SCENARIO_CARRY, RECOURSE_CARRY):
                    rolling, optimize_status[strategy] = solve_recourse(
                        paired_paths[day], hours, duration[tomorrow], opening_battery, costs, solver, (low, high), cash_limit,
                        risk_weight=DAY_AHEAD_RISK, tail_probability=CASH_TAIL_PROBABILITY, time_limit=recourse_seconds,
                        allow_replan=strategy == RECOURSE_CARRY,
                    )
            if rolling is None:
                rolling = solve_dispatch(prices, future_hours, opening_battery, costs, solver,
                                         interim_soc_bounds=bounds, cash_limit=cash_limit, tail_probability=CASH_TAIL_PROBABILITY)
            if cash_limit is not None:
                n = len(today)
                committed = replace(rolling, imported_mwh=rolling.imported_mwh[:n], exported_mwh=rolling.exported_mwh[:n])
                relative = committed.settle(scenarios, costs, hours=hours).sum(axis=1) - cash_limit.reference_eur
                weights = np.clip(len(relative) * CASH_TAIL_PROBABILITY - np.arange(len(relative)), 0., 1.)
                forecast_cash_tail[strategy] = float(weights @ np.sort(relative) / weights.sum())
                if forecast_cash_tail[strategy] < -cash_budget_eur - 1e-4:
                    raise RuntimeError(f"{day:%Y-%m-%d}: forecast cash limit failed an independent check")
            comparison.append((strategy, rolling, opening, slice(len(today)), shift if tomorrow.size else 0.))
            soc[strategy] = float(np.clip(rolling.soc_mwh[len(today) - 1], 0., battery.usable_mwh))
            if strategy == CASH_LIMITED_CARRY and reserve_prices is not None:
                portion = slice(len(today))
                reference = replace(rolling, imported_mwh=rolling.imported_mwh[portion], exported_mwh=rolling.exported_mwh[portion],
                                    soc_mwh=rolling.soc_mwh[portion])
                median = reserve_prices[today]
                if activation_history is not None:
                    duty = repeat_call_fractions(activation_history, pd.DatetimeIndex(data["delivery_utc"].iloc[today]),
                                                 quantile=repeat_call_quantile)
                if not np.isfinite(median).all():
                    reserve_result = reference, np.zeros_like(median), "missing forecast", 0.
                elif activation_history is not None and duty is None:
                    reserve_result = reference, np.zeros_like(median), "missing activation history", 0.
                else:
                    day = pd.Timestamp(data["date"].iat[today[0]])
                    asset = replace(opening_battery, terminal_soc_mwh=soc[strategy])
                    reserve_result = plan_reserve_before_auction(median, forecast, cash_paths[day], reference, asset, costs,
                                                                 cash_budget_eur, CASH_TAIL_PROBABILITY, reserve_recovery_quarters,
                                                                 reserve_solver, solver, repeat_fractions=duty,
                                                                 combine_full_call=combine_full_call)
                comparison.append((RESERVE_CARRY, reserve_result[0], opening, portion, shift if tomorrow.size else 0.))
        for strategy, dispatch, start, periods, shift in comparison:
            committed = replace(dispatch, imported_mwh=dispatch.imported_mwh[periods],
                                exported_mwh=dispatch.exported_mwh[periods], soc_mwh=dispatch.soc_mwh[periods])
            rows = data.iloc[today].assign(
                strategy=strategy, net_eur=committed.settle(actual[today], costs, hours=hours), imported_mwh=committed.imported_mwh,
                exported_mwh=committed.exported_mwh, soc_mwh=committed.soc_mwh, opening_soc_mwh=start,
                second_day_level_correction_eur_mwh=shift,
            )
            if cash_paths is not None:
                rows["cash_tail_vs_reset_eur"] = forecast_cash_tail.get(strategy)
            if paired_paths is not None:
                rows["two_day_solver_status"] = optimize_status.get(strategy)
            if strategy == TIMED_CARRY:
                rows["forecast_eur_mwh"] = timing_prices[today]
            if strategy == RESERVE_CARRY:
                _, sizes, status, receipts = reserve_result
                rows = rows.assign(planned_up_mw=sizes[:, 0], planned_down_mw=sizes[:, 1], reserve_plan_status=status,
                                   expected_capacity_eur=receipts)
                if activation_history is not None:
                    values = duty if duty is not None else np.zeros_like(sizes)
                    rows = rows.assign(**dict(zip(REPEAT_FIELDS, values.T, strict=True)))
            output.append(rows)
    return pd.concat(output, ignore_index=True)


def attribute_day_ahead(ledger, asset, costs, solver, policies):
    """Measure the hindsight gains from trade timing and from changing overnight charge."""
    reference = ledger.loc[ledger["strategy"].eq(CASH_LIMITED_CARRY)]
    hours = reference["duration_minutes"].to_numpy() / 60
    prices = reference["price_eur_mwh"].to_numpy()
    model = battery_model(hours, asset, costs=costs)
    margin = asset.usable_mwh * OVERNIGHT_MARGIN_FRACTION
    bounds = max(0., asset.initial_soc_mwh - margin), min(asset.usable_mwh, asset.initial_soc_mwh + margin)
    for today in list(reference.groupby("date", sort=False).indices.values())[:-1]:
        model.soc[int(today[-1])].bounds = bounds
    model.objective = pyo.Objective(expr=trade_profit(model, prices, costs), sense=pyo.maximize)
    load_solution(model, solver)
    full = float(pyo.value(model.objective))
    attribution = {}
    for policy in policies:
        schedule = ledger.loc[ledger["strategy"].eq(policy)]
        fixed = 0.
        for _, today in schedule.groupby("date", sort=False):
            battery = replace(asset, initial_soc_mwh=today["opening_soc_mwh"].iat[0], terminal_soc_mwh=today["soc_mwh"].iat[-1])
            actual = today["price_eur_mwh"].to_numpy()
            duration = today["duration_minutes"].to_numpy() / 60
            result = solve_dispatch(actual, duration, battery, costs, solver)
            fixed += float(result.settle(actual, costs, hours=duration).sum())
        net = float(schedule["net_eur"].sum())
        if net > fixed + .02 or fixed > full + .02:
            raise RuntimeError("The day-ahead charge or timing benchmark excludes a feasible schedule")
        attribution[policy] = {"same_overnight_charge_eur": fixed,
                               "timing_gain_eur": max(0., fixed - net), "overnight_gain_eur": max(0., full - fixed)}
    return {"flexible_overnight_eur": full, "overnight_bounds_mwh": bounds, "policies": attribution}


def run(args):
    settings = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    if not (settings["calibration_end"] < args.start < args.end) or "shape_risk" not in settings:
        raise ValueError("Use at least two evaluation dates after calibration and a verified-history day-ahead study")
    source = pd.read_csv(args.study / "dispatch.csv")
    fields = ["date", "delivery_utc", "duration_minutes", "price_eur_mwh", "forecast_eur_mwh"]
    data = source.loc[source["strategy"].eq(PUBLISHED_SHAPE) & source["date"].between(args.start, args.end), fields].copy()
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data = data.sort_values("delivery_utc").reset_index(drop=True)
    dates = pd.date_range(args.start, args.end)
    expected = pd.DatetimeIndex([stamp for day in dates for stamp in Market.DAY_AHEAD.periods(day.date())])
    local_dates = data["delivery_utc"].dt.tz_convert(MADRID).dt.strftime("%Y-%m-%d")
    if (not expected.equals(pd.DatetimeIndex(data["delivery_utc"])) or not data["duration_minutes"].eq(15).all()
            or not data["date"].eq(local_dates).all()
            or not np.isfinite(data[["price_eur_mwh", "forecast_eur_mwh"]].to_numpy()).all()):
        raise ValueError("The day-ahead study must cover every requested quarter-hour")

    inputs = tuple(pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    cost_settings = settings["costs"]
    if args.cost_config is not None:
        cost_settings = {**cost_settings, **json.loads(args.cost_config.read_text(encoding="utf-8-sig"))}
    battery, costs = Battery(**settings["battery"]), TradingCosts(**cost_settings)
    fee = settings["auction_assumptions"]["final_import_fee_eur_mwh"]
    all_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    solver = make_solver(args.solver)
    cash_paths, budget, cash_audit = None, None, None
    paired_paths, paired_audit = None, None
    timing_prices, timing_audit = None, None
    if args.cash_guard_eur_per_mwh is not None:
        frozen_start = pd.Timestamp(settings["calibration_end"]) + pd.Timedelta(days=1)
        warm_start = max(frozen_start, dates[0] - pd.Timedelta(days=WINDOW_DAYS))
        warm = source.loc[source["strategy"].eq(PUBLISHED_SHAPE)
                          & source["date"].between(warm_start.date().isoformat(), args.end)].copy()
        warm["delivery_utc"] = pd.to_datetime(warm["delivery_utc"], utc=True, format="mixed")
        warm = warm.sort_values("delivery_utc").reset_index(drop=True)
        fitted = fitted_shape(inputs, warm, pd.Timestamp(settings["train_end"]), pd.Timestamp(settings["calibration_end"]))
        estimates, paths, audit, recent = shape_risk_comparison(fitted, recent=True)
        if not np.allclose(warm["forecast_eur_mwh"], estimates[PUBLISHED_SHAPE][:, 4], rtol=0, atol=1e-7):
            raise ValueError("Cash scenarios must be generated from the same day-ahead price model as the study")
        cash_paths = paths[RECENT_SHAPE]
        budget = args.cash_guard_eur_per_mwh * battery.usable_mwh
        cash_audit = {**audit, "daily_budget_eur": budget, "budget_eur_per_usable_mwh": args.cash_guard_eur_per_mwh,
                      "tail_probability": CASH_TAIL_PROBABILITY, "recent_calibration": recent}
        if args.trade_timing:
            timing_prices, timing_audit = weighted_timing(fitted, battery, all_costs, solver)
            timing_prices = pd.Series(timing_prices, index=warm["delivery_utc"]).reindex(data["delivery_utc"]).to_numpy()
    timeline = pd.DatetimeIndex(data["delivery_utc"])
    reserve_prices, reserve_audit, reserve_solver = None, None, None
    activation_history = read_activation_history(args.activation_history) if args.activation_history else None
    if args.reserve_forecast is not None:
        reserve_prices, metadata = capacity_forecast(args.reserve_forecast, timeline, settings)
        reserve_solver = make_solver(solver[0])
        reserve_solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.reserve_seconds
        reserve_audit = {"forecast": args.reserve_forecast.name, "forecast_start": metadata["test_start"],
                         "forecast_end": metadata["test_end"], "recovery_quarters": args.reserve_recovery_quarters,
                         "expected_capacity_receipt_fraction": .5, "terminal_margin_mwh": 2.,
                         "energy_cash_budget_eur": budget, "time_limit_seconds": args.reserve_seconds}
        if activation_history is not None:
            reserve_audit["repeat_call_guard"] = repeat_guard_settings(args.combined_call_guard, quantile=args.repeat_call_quantile)
    if args.replan_tomorrow:
        timeline = timeline.union(pd.DatetimeIndex(fitted.calibration["delivery_utc"]))
    prices, actual, training = forward_forecast(inputs, settings, timeline)
    forward = pd.Series(prices, index=timeline)
    actual = pd.Series(actual, index=timeline).reindex(data["delivery_utc"]).to_numpy()
    if not np.allclose(actual, data["price_eur_mwh"], rtol=0, atol=1e-8):
        raise ValueError("Day-ahead clearing prices differ between the study and the archives")
    data["forward_price_eur_mwh"] = forward.reindex(data["delivery_utc"]).to_numpy()
    if args.replan_tomorrow:
        samples = paired_history(fitted, forward)
        local = data["delivery_utc"].dt.tz_convert(MADRID)
        quarters = (local.dt.hour * 4 + local.dt.minute // 15).to_numpy()
        marginal = pd.DataFrame(estimates[RECENT_SHAPE], index=warm["delivery_utc"]).reindex(data["delivery_utc"]).to_numpy()
        fixed = data["forecast_eur_mwh"].to_numpy()
        early = data["forward_price_eur_mwh"].to_numpy()
        days = list(data.groupby("date", sort=True).indices.values())
        paired_paths = {}
        for current, following in zip(days[:-1], days[1:], strict=True):
            day = pd.Timestamp(data["date"].iat[current[0]])
            shift = np.median(fixed[current]) - np.median(early[current])
            paired_paths[day] = samples.paths(marginal[current], quarters[current], early[following] + shift, quarters[following],
                                             SCENARIOS, int(day.strftime("%Y%m%d")))
        paired_audit = {**samples.audit, "scenario_count": SCENARIOS, "risk_weight": DAY_AHEAD_RISK,
                        "time_limit_seconds": args.recourse_seconds}
    ledger = simulate(data, battery, all_costs, solver, cash_paths=cash_paths, cash_budget_eur=budget,
                      paired_paths=paired_paths, recourse_seconds=args.recourse_seconds, timing_prices=timing_prices,
                      reserve_prices=reserve_prices, reserve_solver=reserve_solver, reserve_recovery_quarters=args.reserve_recovery_quarters,
                      activation_history=activation_history, combine_full_call=args.combined_call_guard,
                      repeat_call_quantile=args.repeat_call_quantile)
    daily = ledger.groupby(["date", "strategy"], as_index=False).agg(
        net_eur=("net_eur", "sum"), closing_soc_mwh=("soc_mwh", "last"), opening_soc_mwh=("opening_soc_mwh", "first"),
    )
    results = summarize(daily.assign(window="evaluation"), control=RESET)["evaluation"]
    forward = data.loc[data["date"].ne(args.start)]
    mae = float((forward["forward_price_eur_mwh"] - forward["price_eur_mwh"]).abs().mean())
    report = {"first": args.start, "last": args.end, "days": len(dates), "solver": solver[0],
              "train_end": settings["train_end"], "calibration_end": settings["calibration_end"],
              "starting_and_final_soc_mwh": battery.initial_soc_mwh, "battery": settings["battery"], "costs": asdict(costs),
              "auction_assumptions": settings["auction_assumptions"],
              "final_import_fee_eur_mwh": fee, "forward_mae_eur_mwh": mae, "forward_training": training,
              "forward_features": FORWARD_FEATURES, "overnight_margin_fraction": OVERNIGHT_MARGIN_FRACTION,
              "summary": results}
    if cash_audit is not None:
        report["cash_guard"] = cash_audit
    if reserve_audit is not None:
        statuses = ledger.loc[ledger["strategy"].eq(RESERVE_CARRY), ["date", "reserve_plan_status"]].drop_duplicates()
        report["reserve_day_ahead_plan"] = {**reserve_audit, "solver_outcomes": statuses["reserve_plan_status"].value_counts().to_dict()}
    if paired_audit is not None:
        statuses = ledger[["date", "strategy", "two_day_solver_status"]].dropna().drop_duplicates()
        report["two_day_scenarios"] = {**paired_audit, "solver_outcomes": {
            strategy: rows["two_day_solver_status"].value_counts().to_dict() for strategy, rows in statuses.groupby("strategy")}}
        report["timing_attribution"] = attribute_day_ahead(ledger, battery, all_costs, solver,
                                                         (CASH_LIMITED_CARRY, SCENARIO_CARRY, RECOURSE_CARRY))
    if timing_audit is not None:
        policies = CASH_LIMITED_CARRY, TIMED_CARRY
        interval_scores = timing_scores(ledger.assign(window="evaluation"), policies)["evaluation"]
        report["trade_weighted_forecast"] = {**timing_audit, "interval_scores": interval_scores}
        report["timing_attribution"] = attribute_day_ahead(ledger, battery, all_costs, solver, policies)
    for name, table in (("dispatch.csv", ledger), ("daily.csv", daily)):
        atomic_write(args.output / name, table.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "horizon_study.json", json.dumps(report, indent=2).encode("utf-8"))
    print(pd.DataFrame.from_dict(results, orient="index").round(2).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"study": "runs/day_ahead_shape_spreads", "output": "runs/day_ahead_horizon_november",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv", "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, path in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    parser.add_argument("--cost-config", type=Path, help="JSON overrides for the saved study's operating cost assumptions")
    parser.add_argument("--cash-guard-eur-per-mwh", type=float, help="First-day cash risk budget per usable MWh")
    experiment = parser.add_mutually_exclusive_group()
    experiment.add_argument("--replan-tomorrow", action="store_true", help="Compare fixed and adaptive plans for the next day")
    experiment.add_argument("--trade-timing", action="store_true", help="Test prices trained on feasible battery trades")
    experiment.add_argument("--reserve-forecast", type=Path, help="Day-ahead aFRR capacity price forecasts for joint planning")
    parser.add_argument("--reserve-seconds", type=float, default=8., help="Time limit for each day-ahead reserve plan")
    parser.add_argument("--reserve-recovery-quarters", type=int, default=8, help="Reserve-free quarters at the end of delivery")
    parser.add_argument("--activation-history", type=Path, help="Guard planned reserve against repeated calls")
    parser.add_argument("--repeat-call-quantile", type=float, default=REPEAT_CALL_QUANTILE,
                        help="Quantile of earlier activation fractions for each quarter and direction")
    parser.add_argument("--combined-call-guard", action="store_true", help="Hold charge for repeated calls and one full call together")
    parser.add_argument("--recourse-seconds", type=float, default=6., help="Solver time per two-day scenario plan")
    args = parser.parse_args()
    if not 0 < args.repeat_call_quantile <= 1 or (args.repeat_call_quantile != REPEAT_CALL_QUANTILE and args.activation_history is None):
        parser.error("Changing the repeated-call quantile requires activation history and a quantile between zero and one")
    if args.combined_call_guard and args.activation_history is None:
        parser.error("Combined call protection needs --activation-history")
    if args.activation_history is not None and args.reserve_forecast is None:
        parser.error("An activation history must be used with a reserve forecast")
    if args.study.resolve() == args.output.resolve():
        parser.error("Use a separate output directory")
    if args.cash_guard_eur_per_mwh is not None and (not np.isfinite(args.cash_guard_eur_per_mwh) or args.cash_guard_eur_per_mwh < 0):
        parser.error("Use a finite nonnegative cash risk budget")
    if args.reserve_forecast is not None and (args.cash_guard_eur_per_mwh is None or not np.isfinite(args.reserve_seconds)
                                             or args.reserve_seconds <= 0 or args.reserve_recovery_quarters < 1):
        parser.error("Reserve planning needs the cash risk budget, a positive solver time and a recovery window")
    if (args.replan_tomorrow or args.trade_timing) and args.cash_guard_eur_per_mwh is None:
        parser.error("The comparison needs the first-day cash risk budget")
    if not 0 < args.recourse_seconds < np.inf:
        parser.error("Use a finite positive solver time")
    run(args)


if __name__ == "__main__":
    main()
