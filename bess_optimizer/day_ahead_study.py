"""Compare day-ahead price shapes with the existing battery trading policy."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_history import confirmed_issues, gate_times
from .auction_calibration import MINIMUM_DAYS, MINIMUM_WIDTH_EUR_MWH, RECENT_WEIGHT, WINDOW_DAYS
from .auction_stack import bid_at_gate, fit_auction, settle
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import FEATURES, FUNDAMENTALS, QUANTILES, Forecast, calibrate_paths, feature_frame, fit_forecast, quantile_offsets
from .ida1 import AuctionAssumptions
from .market import Market
from .omie import atomic_write
from .price_timing import RANK_TAIL_PERIODS, SCORE_PERIODS, TIMING_WEIGHT, apply_timing, rank_timing, timing_scores
from .settlement import metered_charges

BASELINE = "Current forecast"
REFERENCE = "Perfect foresight"
BLEND = "50% daily shape"
SHAPE = "Daily shape"
CANDIDATES = (BLEND, SHAPE)
WINDOWS = ("Development", "November check", "New dates")
FIXED_RISK = "Fixed quantiles with CVaR"
MONTHLY_RISK = "Monthly refits with CVaR"
PUBLISHED_SHAPE = "Verified-history daily shape"
SHAPE_RISK = "Daily-shape scenarios with CVaR"
SHAPE_RELATIVE_RISK = "Daily-shape scenarios with relative CVaR"
RECENT_SHAPE = "Daily shape with recent calibration"
RECENT_SHAPE_RISK = "Recently calibrated scenarios with CVaR"
SCALED_SHAPE = "Recently calibrated price spreads"
TAIL_TIMING = "Learned timing of cheap and expensive periods"
SPREAD_SCALE_LIMITS = (0.75, 2.5)
DAY_AHEAD_RISK = 0.10
SCENARIOS = 32


def shape_features(frame):
    """Describe each interval relative to the other known inputs for that day."""
    grouped = frame.groupby("date", sort=False)
    columns = [*FUNDAMENTALS, "net_demand", "lag_1d", "lag_7d"]
    centered = {f"{name}_relative": frame[name] - grouped[name].transform("median") for name in columns}
    ranks = {f"{name}_rank": grouped[name].rank(pct=True) for name in ("net_demand", "lag_1d", "lag_7d")}
    ramps = {f"net_demand_change_{minutes}m": grouped["net_demand"].diff(minutes // 15) for minutes in (60, 180)}
    return frame.assign(**centered, **ranks, **ramps), FEATURES + list(centered) + list(ranks) + list(ramps)


def daily_center(values, dates):
    series = pd.Series(np.asarray(values))
    return (series - series.groupby(np.asarray(dates)).transform("median")).to_numpy()


def predict_shapes(train, test, base, features, *, weights=None):
    target = daily_center(train["price_eur_mwh"], train["date"])
    model = lgb.train({"objective": "quantile", "alpha": 0.50, "verbosity": -1, "learning_rate": 0.045,
                       "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                       "deterministic": True, "force_col_wise": True},
                      lgb.Dataset(train[features], label=target, weight=weights), num_boost_round=220)
    dates = test["date"]
    current_shape = daily_center(base, dates)
    relative = daily_center(model.predict(test[features], num_threads=2), dates)
    return base - current_shape + relative


def confirmed_prices(frame):
    gates = gate_times(frame["date"], Market.DAY_AHEAD)
    issued = confirmed_issues(frame["volume_report_issued_at"], gates)
    valid = issued.notna() & frame["status"].eq("cleared") & np.isfinite(frame["price_eur_mwh"])
    complete = [day for day, rows in frame.groupby("date", sort=False)
                if valid.loc[rows.index].all() and pd.DatetimeIndex(rows["delivery_utc"]).equals(
                    pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))]
    return issued.groupby(frame["date"]).transform("max").where(frame["date"].isin(complete))


def published_history(history, calibration_start, evaluation_start):
    dates, known = history["date"], history["known_at"]
    train_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(calibration_start.date()))
    evaluation_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(evaluation_start.date()))
    train = history.loc[dates.lt(calibration_start) & known.lt(train_gate)]
    calibration = history.loc[dates.ge(calibration_start) & dates.lt(evaluation_start) & known.lt(evaluation_gate)]
    audit = {"train_cutoff_utc": train_gate.tz_convert("UTC").isoformat(),
             "calibration_cutoff_utc": evaluation_gate.tz_convert("UTC").isoformat(),
             "calibration_start": calibration_start.date().isoformat(),
             "training_days": train["date"].nunique(), "calibration_days": calibration["date"].nunique(),
             "latest_training_issue_utc": train["known_at"].max().isoformat(),
             "latest_calibration_issue_utc": calibration["known_at"].max().isoformat()}
    return train, calibration, audit


def fit_published_forecast(history, calibration_start, evaluation_start):
    train, calibration, audit = published_history(history, calibration_start, evaluation_start)
    forecast = fit_forecast(train, calibration, use_gas=False, rolling=False)
    return forecast, calibration, audit


def recently_calibrated_prices(raw, history, fixed_offsets, evaluation_start, *, scale_spreads=False):
    """Update an unchanged model using complete price results published before each gate."""
    evaluation = history.iloc[evaluation_start:]
    error = history["price_eur_mwh"].to_numpy()[:, None] - raw
    dates, issues = history["date"], history["known_at"]
    result = {RECENT_SHAPE: np.empty((len(evaluation), len(QUANTILES)))}
    if scale_spreads:
        result[SCALED_SHAPE] = np.empty_like(result[RECENT_SHAPE])
        median = np.sort(raw + fixed_offsets, axis=1)[:, 4]
        daily = history[["date", "price_eur_mwh"]].assign(forecast=median).groupby("date")[["price_eur_mwh", "forecast"]]
        widths = daily.quantile(0.90) - daily.quantile(0.10)
        ratios = widths["price_eur_mwh"] / widths["forecast"].clip(lower=MINIMUM_WIDTH_EUR_MWH)
    records = []
    for day, indices in evaluation.groupby("date", sort=True).indices.items():
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        first = day - pd.Timedelta(days=WINDOW_DAYS)
        known = dates.ge(first) & dates.lt(day) & issues.lt(gate)
        count = int(dates[known].nunique())
        offsets = fixed_offsets
        if count >= MINIMUM_DAYS:
            offsets = (1 - RECENT_WEIGHT) * fixed_offsets + RECENT_WEIGHT * quantile_offsets(error[known])
        estimates = np.sort(raw[evaluation_start + indices] + offsets, axis=1)
        result[RECENT_SHAPE][indices] = estimates
        record = {"date": day.date().isoformat(), "gate_utc": gate.tz_convert("UTC").isoformat(),
                  "available_days": count, "updated": count >= MINIMUM_DAYS,
                  "latest_issue_utc": issues[known].max().isoformat() if count else None,
                  "median_offset_eur_mwh": float(offsets[4])}
        if scale_spreads:
            multiplier = 1.
            if count >= MINIMUM_DAYS:
                ratio = np.clip(ratios.loc[dates[known].unique()].median(), *SPREAD_SCALE_LIMITS)
                multiplier += RECENT_WEIGHT * (ratio - 1)
            median = estimates[:, 4]
            result[SCALED_SHAPE][indices] = estimates + ((multiplier - 1) * (median - np.median(median)))[:, None]
            record["spread_multiplier"] = float(multiplier)
        records.append(record)
    return result, records


@dataclass(frozen=True)
class ShapeFit:
    train: pd.DataFrame
    calibration: pd.DataFrame
    evaluation: pd.DataFrame
    combined: pd.DataFrame
    shifted: np.ndarray
    forecast: Forecast
    features: list[str]
    audit: dict


def fitted_shape(inputs, test, train_end, calibration_end):
    history, features = shape_features(feature_frame(*inputs, as_of=Market.DAY_AHEAD))
    history["known_at"] = confirmed_prices(history)
    one_day = pd.Timedelta(days=1)
    train, calibration, audit = published_history(history, train_end + one_day, calibration_end + one_day)
    forecast = fit_forecast(train, calibration, use_gas=False, rolling=False, min_complete_days=0)
    evaluation = history.set_index("delivery_utc").loc[test["delivery_utc"]].reset_index()
    combined = pd.concat([calibration, evaluation], ignore_index=True)
    raw = forecast.raw_quantiles(combined)
    median = np.sort(raw + forecast.offsets, axis=1)[:, 4]
    shape = predict_shapes(train, combined, median, features)
    shifted = raw + (0.5 * (shape - median))[:, None]
    offsets, ranks, dates = calibrate_paths(shifted[:len(calibration)], calibration)
    calibrated = replace(forecast, offsets=offsets, residual_paths=ranks, residual_dates=dates)
    return ShapeFit(train, calibration, evaluation, combined, shifted, calibrated, features, audit)


def compare_shape_risk(inputs, test, train_end, calibration_end, *, recent=False, scale_spreads=False, timing=False):
    fitted = fitted_shape(inputs, test, train_end, calibration_end)
    return shape_risk_comparison(fitted, recent=recent, scale_spreads=scale_spreads, timing=timing)


def shape_risk_comparison(fitted, *, recent=False, scale_spreads=False, timing=False):
    calibration, evaluation, combined = fitted.calibration, fitted.evaluation, fitted.combined
    shifted, calibrated = fitted.shifted, fitted.forecast
    offsets, dates = calibrated.offsets, calibrated.residual_dates
    estimates = {PUBLISHED_SHAPE: np.sort(shifted[len(calibration):] + offsets, axis=1)}
    recent_audit = []
    if recent:
        updated, recent_audit = recently_calibrated_prices(shifted, combined, offsets, len(calibration), scale_spreads=scale_spreads)
        estimates.update(updated)
    if timing:
        calibrated_spreads = estimates[SCALED_SHAPE]
        interval_ranks = rank_timing(fitted.train, evaluation, fitted.features)
        ranked_median = apply_timing(calibrated_spreads[:, 4], evaluation["date"], interval_ranks)
        estimates[TAIL_TIMING] = calibrated_spreads + (ranked_median - calibrated_spreads[:, 4])[:, None]
    paths = {name: {day: calibrated.scenarios(values[rows.index], rows["quarter"].to_numpy(),
                                            SCENARIOS, int(day.strftime("%Y%m%d")))
                    for day, rows in evaluation.groupby("date", sort=True)}
             for name, values in estimates.items() if name in (PUBLISHED_SHAPE, RECENT_SHAPE)}
    return estimates, paths, {**fitted.audit, "complete_rank_paths": len(dates), "daily_shape_weight": 0.5}, recent_audit


def compare_refits(inputs, test, train_end, calibration_end):
    history = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    history = history.assign(known_at=confirmed_prices(history))
    replay = history.set_index("delivery_utc").loc[test["delivery_utc"]].reset_index()
    calibration_start = train_end + pd.Timedelta(days=1)
    fixed_end = calibration_end + pd.Timedelta(days=1)
    lookback = fixed_end - calibration_start
    plans = {FIXED_RISK: [(calibration_start, fixed_end, replay)],
             MONTHLY_RISK: [(month["date"].iloc[0] - lookback, month["date"].iloc[0], month)
                            for _, month in replay.groupby(replay["date"].dt.to_period("M"))]}
    forecasts, paths, folds = {}, {}, []
    fitted = {}
    for strategy, blocks in plans.items():
        quantiles = np.empty((len(test), len(QUANTILES)))
        scenarios = {}
        for first, end, block in blocks:
            key = first, end
            if key not in fitted:
                fitted[key] = fit_published_forecast(history, first, end)
                audit = fitted[key][2]
                print(f"Fitted day-ahead quantiles before {end:%Y-%m-%d} using {audit['training_days']} training days "
                      f"and {audit['calibration_days']} calibration days", flush=True)
            forecast, calibration, audit = fitted[key]
            quantiles[block.index] = forecast.predict(block, calibration)
            for day, rows in block.groupby("date", sort=True):
                scenarios[day] = forecast.scenarios(quantiles[rows.index], rows["quarter"].to_numpy(),
                                                    SCENARIOS, int(day.strftime("%Y%m%d")))
            folds.append({"strategy": strategy, "first": block["date"].min().date().isoformat(),
                          "last": block["date"].max().date().isoformat(), **audit})
        forecasts[strategy], paths[strategy] = quantiles, scenarios
    return forecasts, paths, folds


def score_quantiles(test, forecasts, settings):
    window = test["date"].map(lambda day: prices_for_window(day, settings["development_end"], settings["comparison_end"]))
    scores = {}
    for name, dates in test.groupby(window, sort=False):
        observed = dates["price_eur_mwh"].to_numpy()[:, None]
        scores[name] = {}
        for strategy, quantiles in forecasts.items():
            error = observed - quantiles[dates.index]
            scores[name][strategy] = {"pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
                                      "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean())}
    return scores


def prices_for_window(day, development_end, comparison_end):
    if day <= development_end:
        return WINDOWS[0]
    return WINDOWS[1] if day <= comparison_end else WINDOWS[2]


def replay(test, forecasts, settings, battery, costs, solver, *, final_import_fee_eur_mwh, scenario_paths=None):
    all_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + final_import_fee_eur_mwh)
    scenario_paths = scenario_paths or {}
    ledger = []
    attribution = []
    for day, rows in test.groupby("date", sort=True):
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
            raise ValueError(f"{day:%Y-%m-%d}: missing or duplicate day-ahead intervals")
        actual = rows["price_eur_mwh"].to_numpy()
        hours = rows["duration_minutes"].to_numpy() / 60
        window = prices_for_window(day, settings["development_end"], settings["comparison_end"])
        profits = {}
        shape_prices = forecasts.get(PUBLISHED_SHAPE)
        shape_reference = (solve_dispatch(shape_prices[rows.index], hours, battery, all_costs, solver)
                           if shape_prices is not None else None)
        for strategy, prices in forecasts.items():
            predicted = prices[rows.index]
            paths, risk = ((scenario_paths[strategy][day], DAY_AHEAD_RISK) if strategy in scenario_paths else (predicted, 0))
            dispatch = shape_reference if strategy == PUBLISHED_SHAPE else solve_dispatch(
                paths, hours, battery, all_costs, solver, risk_weight=risk,
                risk_reference=shape_reference if strategy == SHAPE_RELATIVE_RISK else None,
            )
            net = dispatch.settle(actual, all_costs, hours=hours)
            profits[strategy] = float(net.sum())
            if strategy == BASELINE:
                limit = float(dispatch.exported_mwh.sum())
                matched = solve_dispatch(actual, hours, battery, all_costs, solver, max_discharge_mwh=limit)
                matched_profit = float(matched.settle(actual, all_costs, hours=hours).sum())
            intervals = rows[["date", "delivery_utc", "duration_minutes", "price_eur_mwh"]].copy()
            ledger.append(intervals.assign(
                window=window, strategy=strategy, forecast_eur_mwh=predicted, net_eur=net,
                imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh, soc_mwh=dispatch.soc_mwh,
                final_import_fee_eur=dispatch.imported_mwh * final_import_fee_eur_mwh,
                **metered_charges(dispatch.imported_mwh, dispatch.exported_mwh, costs),
            ))
        attribution.append({"date": day, "window": window, "current_eur": profits[BASELINE],
                            "perfect_eur": profits[REFERENCE], "same_volume_eur": matched_profit,
                            "timing_gap_eur": matched_profit - profits[BASELINE],
                            "extra_volume_gap_eur": profits[REFERENCE] - matched_profit})
    return pd.concat(ledger, ignore_index=True), pd.DataFrame(attribution)


def daily_metrics(data, battery):
    data = data.assign(import_eur=data["price_eur_mwh"] * data["imported_mwh"],
                       export_eur=data["price_eur_mwh"] * data["exported_mwh"],
                       price_error=(data["price_eur_mwh"] - data["forecast_eur_mwh"]).abs())
    grouped = data.groupby(["date", "window", "strategy"], sort=False)
    values = grouped[["net_eur", "imported_mwh", "exported_mwh", "import_eur", "export_eur"]].sum()
    values["price_error"] = grouped["price_error"].mean()
    values["buy_eur_mwh"] = values["import_eur"].div(values["imported_mwh"].where(values["imported_mwh"].gt(1e-8)))
    values["sell_eur_mwh"] = values["export_eur"].div(values["exported_mwh"].where(values["exported_mwh"].gt(1e-8)))
    values["cycles"] = values["exported_mwh"] / (battery.discharge_efficiency * battery.usable_mwh)
    return values.reset_index()


def diagnose_price_shape(data, battery, costs, solver, *, final_import_fee_eur_mwh):
    """Give the optimizer the realized price level or within-day curve in isolation."""
    all_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + final_import_fee_eur_mwh)
    records = []
    selected = data.loc[data["strategy"].eq(BLEND)]
    for day, rows in selected.groupby("date", sort=True):
        actual, predicted = rows[["price_eur_mwh", "forecast_eur_mwh"]].to_numpy().T
        hours = rows["duration_minutes"].to_numpy() / 60
        level_error = np.median(actual) - np.median(predicted)
        record = {"date": day, "window": rows["window"].iat[0], "baseline_eur": float(rows["net_eur"].sum())}
        for name, prices in (("perfect_level_eur", predicted + level_error),
                             ("perfect_relative_spreads_eur", actual - level_error), ("perfect_fully_eur", actual)):
            schedule = solve_dispatch(prices, hours, battery, all_costs, solver)
            record[name] = float(schedule.settle(actual, all_costs, hours=hours).sum())
        records.append(record)
    return pd.DataFrame(records)


def summarize(daily, *, control=BASELINE):
    summaries = {}
    for window, block in daily.groupby("window", sort=False):
        policies = {}
        reference = block.loc[block["strategy"].eq(REFERENCE), "net_eur"].sum()
        base = block.loc[block["strategy"].eq(control), "net_eur"].sum()
        for strategy, rows in block.groupby("strategy", sort=False):
            income = rows["net_eur"].sort_values().to_numpy()
            mass = len(income) * 0.10
            full = int(mass)
            tail = (income[:full].sum() + income[full] * (mass - full)) / mass
            profit = float(income.sum())
            policies[strategy] = {"profit_eur": profit, "gain_eur": profit - float(base),
                                  "worst_10pct_eur": float(tail), "capture": profit / float(reference) if reference > 0 else None,
                                  "days": len(income)}
            if "price_error" in rows:
                policies[strategy]["price_error_eur_mwh"] = float(rows["price_error"].mean())
            if "imbalance_mwh" in rows:
                policies[strategy]["imbalance_mwh"] = float(rows["imbalance_mwh"].sum())
        summaries[window] = policies
    return summaries


def assess(summary, candidates=CANDIDATES):
    development = summary[WINDOWS[0]]
    base = development[BASELINE]
    eligible = [name for name in candidates if development[name]["gain_eur"] > 0
                and development[name]["worst_10pct_eur"] >= base["worst_10pct_eur"]]
    return max(eligible, key=lambda name: development[name]["profit_eur"]) if eligible else BASELINE


def check_ida1(inputs, dispatch, settings, chosen, battery, costs, assumptions, solver):
    auctions, esios, gas = inputs
    auctions = auctions.assign(delivery_utc=pd.to_datetime(auctions["delivery_utc"], utc=True, format="mixed"))
    esios = esios.assign(delivery_utc=pd.to_datetime(esios["delivery_utc"], utc=True, format="mixed"))
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    ida_settings = {key: settings[key] for key in ("train_end", "calibration_end")}
    ida_settings.update(test_start=settings["development_end"] + pd.Timedelta(days=1),
                        test_end=settings["comparison_end"], scenarios=32)
    stages, _ = fit_auction(auctions, esios, gas, Market.IDA1, archive, ida_settings)
    mask = dispatch["window"].eq(WINDOWS[1]) & dispatch["strategy"].isin({BASELINE, chosen})
    ledger = []
    for (strategy, day), original in dispatch.loc[mask].groupby(["strategy", "date"], sort=False):
        rows = original.join(archive, on="delivery_utc", validate="one_to_one")
        if not np.isfinite(rows[["imbalance_up", "imbalance_down"]].to_numpy()).all():
            raise ValueError("The IDA1 check needs complete imbalance prices for the comparison period")
        da = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
        fills, cash, _, _ = bid_at_gate(Market.IDA1, stages[day], pd.DatetimeIndex(rows["delivery_utc"]), da,
                                       battery, costs, assumptions, solver, 0.10, None, 2.0)
        result = settle(rows, da, da + fills, cash, battery, costs, assumptions, solver, 0)
        ledger.append(rows.assign(**result))
    return summarize(daily_metrics(pd.concat(ledger, ignore_index=True), battery))[WINDOWS[1]]


def run(args, *, asset=None):
    keys = ("train_end", "calibration_end", "test_start", "development_end", "comparison_end", "test_end")
    settings = {key: pd.Timestamp(getattr(args, key)) for key in keys}
    train_end, calibration_end, test_start, dev_end, comparison_end, end = settings.values()
    if not train_end < calibration_end < test_start <= dev_end < comparison_end < end:
        raise ValueError("Use ordered training, calibration, development, comparison and new-date windows")
    inputs = [pd.read_csv(path) for path in (args.auctions, args.esios, args.gas)]
    raw, features = shape_features(feature_frame(*inputs))
    train = raw.loc[raw["date"].le(train_end)].copy()
    calibration = raw.loc[raw["date"].gt(train_end) & raw["date"].le(calibration_end)]
    test = raw.loc[raw["date"].between(test_start, end)].reset_index(drop=True)
    if test["date"].nunique() != (end - test_start).days + 1:
        raise ValueError("The archive does not cover all test days")
    for partition in (train, calibration, test):
        if (partition.empty or not partition["duration_minutes"].eq(15).all()
                or not np.isfinite(partition[[*FUNDAMENTALS, "price_eur_mwh"]].to_numpy()).all()):
            raise ValueError("Complete quarter-hour prices and operator forecasts are required")
    baseline = fit_forecast(train, calibration, use_gas=False, rolling=False).predict(test, calibration)[:, 4]
    shape = predict_shapes(train, test, baseline, features)
    candidates = {BASELINE: baseline, BLEND: (baseline + shape) / 2, SHAPE: shape,
                  REFERENCE: test["price_eur_mwh"].to_numpy()}
    quantiles, paths, folds = {}, {}, []
    if getattr(args, "compare_refits", False):
        quantiles, paths, folds = compare_refits(inputs, test, train_end, calibration_end)
        candidates.update({strategy: estimates[:, 4] for strategy, estimates in quantiles.items()})
    shape_candidates = ()
    timing = getattr(args, "compare_timing", False)
    spread_scale = getattr(args, "compare_spread_scale", False) or timing
    recent_shape = getattr(args, "compare_recent_shape", False) or spread_scale
    if getattr(args, "compare_shape_risk", False) or recent_shape:
        shape_estimates, shape_paths, audit, recent_audit = compare_shape_risk(inputs, test, train_end, calibration_end,
                                                                              recent=recent_shape, scale_spreads=spread_scale,
                                                                              timing=timing)
        shape_candidates = (PUBLISHED_SHAPE, SHAPE_RISK, SHAPE_RELATIVE_RISK)
        candidates.update({name: shape_estimates[PUBLISHED_SHAPE][:, 4] for name in shape_candidates})
        paths.update({name: shape_paths[PUBLISHED_SHAPE] for name in (SHAPE_RISK, SHAPE_RELATIVE_RISK)})
        if recent_shape:
            shape_candidates += (RECENT_SHAPE, RECENT_SHAPE_RISK)
            candidates.update({name: shape_estimates[RECENT_SHAPE][:, 4] for name in (RECENT_SHAPE, RECENT_SHAPE_RISK)})
            paths[RECENT_SHAPE_RISK] = shape_paths[RECENT_SHAPE]
        if spread_scale:
            shape_candidates += (SCALED_SHAPE,)
            candidates[SCALED_SHAPE] = shape_estimates[SCALED_SHAPE][:, 4]
        if timing:
            shape_candidates += (TAIL_TIMING,)
            candidates[TAIL_TIMING] = shape_estimates[TAIL_TIMING][:, 4]
    asset = {} if asset is None else asset
    battery = Battery(**asset.get("battery", {}))
    costs = TradingCosts(**asset.get("costs", {
        "wear_eur_mwh_discharged": asset.get("wear_eur_mwh", TradingCosts.wear_eur_mwh_discharged),
    }))
    assumptions = AuctionAssumptions(**asset.get("auction_assumptions", {
        "final_import_fee_eur_mwh": asset.get("import_fee_eur_mwh", AuctionAssumptions.final_import_fee_eur_mwh),
    }))
    solver = make_solver(args.solver)
    print(f"Replaying {test['date'].nunique()} days with {len(candidates)} schedules", flush=True)
    data, attribution = replay(test, candidates, settings, battery, costs, solver,
                               final_import_fee_eur_mwh=assumptions.final_import_fee_eur_mwh, scenario_paths=paths)
    daily = daily_metrics(data, battery)
    summary = summarize(daily)
    chosen = assess(summary, (*CANDIDATES, *quantiles, *shape_candidates))
    report = {**{key: value.date().isoformat() for key, value in settings.items()},
              "selection": chosen, "summary": summary, "import_fee_eur_mwh": assumptions.final_import_fee_eur_mwh,
              "battery": asdict(battery), "costs": asdict(costs), "auction_assumptions": asdict(assumptions),
              "wear_eur_mwh": costs.wear_eur_mwh_discharged, "solver": solver[0]}
    if folds:
        report["refits"] = {"scenarios": SCENARIOS, "risk_weight": DAY_AHEAD_RISK, "folds": folds,
                            "forecast_scores": score_quantiles(test, quantiles, settings)}
    if shape_candidates:
        report["shape_risk"] = {"scenarios": SCENARIOS, "risk_weight": DAY_AHEAD_RISK, "verified_history": audit,
                                "forecast_scores": score_quantiles(test, shape_estimates, settings)}
        if recent_shape:
            report["shape_risk"]["recent_calibration"] = {"window_days": WINDOW_DAYS, "minimum_days": MINIMUM_DAYS,
                                                          "recent_weight": RECENT_WEIGHT, "decisions": recent_audit}
            if spread_scale:
                report["shape_risk"]["recent_calibration"]["spread_ratio_limits"] = SPREAD_SCALE_LIMITS
    if timing:
        report["timing"] = {"training_tail_periods": RANK_TAIL_PERIODS, "rank_weight": TIMING_WEIGHT,
                            "score_periods_per_side": SCORE_PERIODS,
                            "scores": timing_scores(data, (BLEND, SCALED_SHAPE, TAIL_TIMING, REFERENCE))}
    if args.check_ida1:
        print("Checking the selected day-ahead forecast with the existing IDA1 policy", flush=True)
        report["ida1_check"] = check_ida1(inputs, data, settings, chosen, battery, costs, assumptions, solver)
        print(pd.DataFrame.from_dict(report["ida1_check"], orient="index").round(3).to_string())
    tables = {"dispatch.csv": data, "daily.csv": daily, "attribution.csv": attribution}
    if spread_scale:
        tables["day_ahead_price_gap_diagnostic.csv"] = diagnose_price_shape(
            data, battery, costs, solver, final_import_fee_eur_mwh=assumptions.final_import_fee_eur_mwh,
        )
    for name, table in tables.items():
        atomic_write(args.output / name, table.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "study.json", json.dumps(report, indent=2).encode("utf-8"))
    for window, summary_rows in summary.items():
        print(window, pd.DataFrame.from_dict(summary_rows, orient="index").round(3).to_string(), sep="\n")
    print("Development choice:", report["selection"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in {"auctions": "data/fresh/day_ahead_study/omie_combined.csv",
                         "esios": "data/fresh/day_ahead_study/esios_combined.csv",
                         "gas": "data/fresh/day_ahead_study/mibgas_combined.csv",
                         "output": "runs/day_ahead_study"}.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(default))
    for key, default in {"train-end": "2026-05-31", "calibration-end": "2026-07-31", "test-start": "2026-08-01",
                         "development-end": "2026-10-31", "comparison-end": "2026-11-12", "test-end": "2026-11-15"}.items():
        parser.add_argument(f"--{key}", default=default)
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--asset-config", type=Path, help="JSON with battery, costs and auction_assumptions settings")
    parser.add_argument("--check-ida1", action="store_true", help="Compare both schedules using the unchanged IDA1 policy")
    parser.add_argument("--compare-refits", action="store_true", help="Compare fixed and monthly quantile models with verified auction history")
    parser.add_argument("--compare-shape-risk", action="store_true",
                        help="Compare verified-history shape schedules and two downside objectives")
    parser.add_argument("--compare-recent-shape", action="store_true",
                        help="Also test updating day-ahead quantiles using recently published results")
    parser.add_argument("--compare-spread-scale", action="store_true",
                        help="Test correcting the size of the within-day price spread after recent recalibration")
    parser.add_argument("--compare-timing", action="store_true",
                        help="Test rankers for the cheapest and most expensive quarter-hours")
    args = parser.parse_args()
    asset = json.loads(args.asset_config.read_text(encoding="utf-8")) if args.asset_config else None
    if args.asset_config and (not isinstance(asset, dict) or set(asset) - {"battery", "costs", "auction_assumptions"}):
        parser.error("Asset config must be a JSON object with battery, costs or auction_assumptions fields")
    run(args, asset=asset)


if __name__ == "__main__":
    main()
