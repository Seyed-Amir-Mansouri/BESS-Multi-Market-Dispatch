"""Recompute an owner-specific cash-screened backtest and its hindsight reference."""

import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_stack import STACK_LABELS, fit_auction, replay_auction_day
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.dispatch import battery_for_delivery, make_solver, solve_dispatch
from bess_optimizer.five_market_benchmark import TradingBatch, auction_opportunities, replay_market_cash, solve_benchmark
from bess_optimizer.forecast import fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.settlement import metered_charges, wear_charges

from .backtest_inputs import BacktestRequest, ONE_DAY, calendar_window, downloaded_inputs, eligible_windows, inspect_request, load_inputs

POLICY = "Cash-screened two-day dispatch"
CASH_BUDGET_EUR_MWH = 12.50
SCENARIOS = 32
RECOVERY_PERIODS = 8
REFERENCE_SECONDS_PER_DAY = 15
RISK_WEIGHT = 0.10


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, allow_nan=False).encode())


def tail_mean(values):
    values = np.sort(values)
    weights = np.clip(max(len(values) * .1, 1.) - np.arange(len(values)), 0., 1.)
    return float(weights @ values / weights.sum())


def settle_day_ahead(rows, plan, costs, fee):
    hours = rows.duration_minutes.to_numpy() / 60
    prices = rows.price_eur_mwh.to_numpy()
    position = plan.exported_mwh - plan.imported_mwh
    return rows.assign(
        imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh, scheduled_mwh=position, soc_mwh=plan.soc_mwh,
        net_eur=plan.settle(prices, replace(costs, import_eur_mwh=costs.import_eur_mwh + fee), hours=hours),
        da_trade_eur=position * prices, da_revenue_tax_eur=plan.exported_mwh * costs.sale_tax(prices, "DA"),
        wear_eur=wear_charges(plan.exported_mwh, hours, costs),
        final_import_fee_eur=plan.imported_mwh * fee, imbalance_eur=0., deviation_mwh=0.,
        **metered_charges(plan.imported_mwh, plan.exported_mwh, costs),
    )


def cash_screened_dispatch(planning, first_day, second_day, model, asset, costs, fee, solver, end):
    objective = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    budget = asset.usable_mwh * CASH_BUDGET_EUR_MWH
    groups = dict(tuple(planning.groupby("date", sort=True)))
    charge = asset.initial_soc_mwh
    for day, rows in groups.items():
        if day > end:
            break
        following = groups[day + ONE_DAY]
        n = len(rows)
        hours = rows.duration_minutes.to_numpy() / 60
        horizon = np.r_[hours, following.duration_minutes.to_numpy() / 60]
        quantiles = first_day[rows.index]
        shift = float(np.median(quantiles[:, 4]) - np.median(second_day[rows.index]))
        battery = replace(asset, initial_soc_mwh=charge, terminal_soc_mwh=asset.target_soc_mwh)
        boundary = (n - 1, asset.target_soc_mwh, asset.target_soc_mwh) if day == end else None
        later = second_day[following.index]
        candidates = [
            solve_dispatch(np.r_[quantiles[:, 4], forward], horizon, battery, objective, solver, interim_soc_bounds=boundary)
            for forward in (later, later + shift)
        ]
        fallback, aligned = (replace(plan, imported_mwh=plan.imported_mwh[:n], exported_mwh=plan.exported_mwh[:n],
                                     soc_mwh=plan.soc_mwh[:n]) for plan in candidates)
        scenarios = model.scenarios(quantiles, rows.quarter.to_numpy(), SCENARIOS, int(day.strftime("%Y%m%d")))
        difference = (aligned.settle(scenarios, objective, hours=hours)
                      - fallback.settle(scenarios, objective, hours=hours)).sum(axis=1)
        tail = tail_mean(difference)
        use_fallback = tail < -budget - 1e-7
        chosen = fallback if use_fallback else aligned
        close = float(np.clip(chosen.soc_mwh[-1], 0., asset.usable_mwh))
        clean = rows[["date", "delivery_utc", "duration_minutes", "price_eur_mwh"]].assign(
            opening_soc_mwh=charge, target_soc_mwh=close, da_forecast_eur_mwh=quantiles[:, 4],
            cash_screen_tail_eur=tail, used_original_forward=use_fallback,
        )
        yield day, settle_day_ahead(clean, chosen, costs, fee)
        charge = close


def verify_delivery(rows, battery, recovery):
    buy, sell = rows.imported_mwh.to_numpy(), rows.exported_mwh.to_numpy()
    soc = battery.initial_soc_mwh + np.cumsum(buy * battery.charge_efficiency - sell / battery.discharge_efficiency)
    deviation = sell - buy - rows.scheduled_mwh.to_numpy()
    tol = 1e-6
    if (not np.isfinite(rows[["net_eur", "soc_mwh", "scheduled_mwh"]]).all().all()
            or not np.allclose(soc, rows.soc_mwh, atol=tol, rtol=0)
            or not np.allclose(deviation, rows.deviation_mwh, atol=tol, rtol=0)
            or np.abs(deviation[:recovery]).max(initial=0.) > tol
            or max(buy.max() - battery.import_mw / 4, sell.max() - battery.export_mw / 4) > tol
            or min(buy.min(), sell.min(), soc.min()) < -tol or soc.max() > battery.usable_mwh + tol
            or np.minimum(buy, sell).max() > tol or abs(soc[-1] - battery.target_soc_mwh) > tol):
        raise RuntimeError(f"Delivery failed the power, inventory or recovery check on {rows.date.iat[0]:%Y-%m-%d}")
    charges = rows[["grid_charge_eur", "energy_tax_eur", "wear_eur", "final_import_fee_eur"]].sum().sum()
    if abs(replay_market_cash(rows)["Battery costs"] + charges) > .005:
        raise RuntimeError(f"Market cash does not reconcile with metered battery costs on {rows.date.iat[0]:%Y-%m-%d}")


def market_report(rows, reference, markets):
    actual = replay_market_cash(rows)
    volume = {"DA": ((rows.da_scheduled_mwh if "da_scheduled_mwh" in rows else rows.scheduled_mwh).abs().sum())}
    for market in markets[1:]:
        volume[market] = rows[f"{market.lower()}_filled_mwh"].abs().sum()
    return [{"market": market, "strategy_eur": actual[market], "reference_eur": reference[market],
             "reference_minus_strategy_eur": reference[market] - actual[market],
             "traded_mwh": float(volume[market]) if market in volume else None,
             "capture_pct": 100 * actual[market] / reference[market] if reference[market] > .005 and market in volume else None}
            for market in (*markets, "Imbalance", "Battery costs")]


def portfolio_metrics(rows):
    actual, reference, upper = (float(rows[name].sum()) for name in ("strategy_eur", "reference_eur", "reference_upper_eur"))
    capture = [100 * actual / value for value in (reference, upper) if value > .005]
    return {"days": len(rows), "strategy_eur": actual, "reference_eur": reference, "reference_upper_eur": upper,
            "gap_eur": reference - actual, "gap_upper_eur": upper - actual,
            "capture_pct": min(capture) if len(capture) == 2 else None,
            "capture_upper_pct": max(capture) if len(capture) == 2 else None,
            "worst_day_eur": float(rows.strategy_eur.min()), "worst_10pct_daily_mean_eur": tail_mean(rows.strategy_eur),
            "loss_days": int(rows.strategy_eur.lt(-.005).sum())}


def run(request_path, output, cache=None, *, prepare_only=False, refresh_data=False):
    request = BacktestRequest.parse(json.loads(request_path.read_text(encoding="utf-8-sig")), request_path.parent)
    output.mkdir(parents=True, exist_ok=False)
    try:
        write_json(output / "status.json", {"phase": "preparing"})
        started = perf_counter()
        write_json(output / "request.json", request.payload())
        paths = request.inputs if request.inputs is not None else downloaded_inputs(
            request, cache or output / "market_data", refresh=refresh_data,
        )
        frames, fingerprints = load_inputs(paths, request)
        calendar = calendar_window(*frames[:2], request.scope)
        coverage = eligible_windows(calendar)
        atomic_write(output / "coverage.csv", coverage.to_csv(index=False).encode())
        if prepare_only:
            write_json(output / "inputs.json", {"paths": {key: str(path) for key, path in paths.items()}, "sha256": fingerprints})
            inspect_request(frames, request, calendar)
            write_json(output / "status.json", {"phase": "data_ready"})
            return None
        history, train, calibration, audit = inspect_request(frames, request, calendar)
        write_json(output / "status.json", {"phase": "running"})
        report = replay(request, frames, history, train, calibration, audit, output)
        report.update(input_paths={key: str(path) for key, path in paths.items()}, input_sha256=fingerprints,
                      runtime_seconds=round(perf_counter() - started, 2))
        write_json(output / "report.json", report)
        write_json(output / "status.json", {"phase": "complete"})
        return report
    except Exception as error:
        write_json(output / "status.json", {"phase": "failed", "error": str(error)})
        raise


def replay(request, inputs, history, train, calibration, audit, output):
    battery, costs, assumption = request.battery, request.costs, request.auction
    fee = assumption.final_import_fee_eur_mwh
    live = make_solver(request.solver)
    start, end = pd.Timestamp(request.start), pd.Timestamp(request.end)
    planning = history.loc[history.date.between(start, pd.Timestamp(request.planning_end))].reset_index(drop=True)
    test = planning.loc[planning.date.le(end)].copy()
    settings = {"train_end": request.train_end.isoformat(), "calibration_end": request.calibration_end.isoformat(),
                "test_start": request.start.isoformat(), "test_end": request.end.isoformat(),
                "scenarios": SCENARIOS, "auction_calibration": "recent"}
    print(f"Fitting day-ahead forecasts for {request.asset_name}.", flush=True)
    forecast = fit_forecast(train, calibration, use_gas=False, rolling=False)
    estimates = forecast.predict(planning, calibration)
    forward, _, forward_audit = forward_forecast(inputs, settings, pd.DatetimeIndex(planning.delivery_utc))
    if not np.isfinite(estimates).all() or not np.isfinite(forward).all():
        raise ValueError("The forecast models did not produce finite prices for every planning interval")
    plans = cash_screened_dispatch(planning, estimates, forward, forecast, battery, costs, fee, live, end)
    output_cash, daily, dispatch = [], [], []
    auction_mode = request.scope == "four_auctions"
    markets = [market.value for market in Market] if auction_mode else ["DA"]
    tolerance = min(2., .05 * battery.usable_mwh)
    forecast_scores = {"DA": {"observations": len(test),
                              "median_mae_eur_mwh": float((test.price_eur_mwh - estimates[test.index, 4]).abs().mean())}}
    if auction_mode:
        auctions, esios, gas = inputs
        archive = esios.set_index(pd.to_datetime(esios.delivery_utc, utc=True, format="mixed"))[["imbalance_up", "imbalance_down"]]
        stages = {}
        for market in (Market.IDA1, Market.IDA2, Market.IDA3):
            print(f"Fitting {market.value} spreads and fill scenarios.", flush=True)
            stages[market], forecast_scores[market.value] = fit_auction(auctions, esios, gas, market, archive, settings)
        reference_solver = make_solver(live[0])
        reference_solver[1].options["TimeLimit" if live[0] == "gurobi" else "time_limit"] = REFERENCE_SECONDS_PER_DAY
    else:
        hours = test.duration_minutes.to_numpy() / 60.
        oracle = solve_dispatch(test.price_eur_mwh.to_numpy(), hours, battery,
                                replace(costs, import_eur_mwh=costs.import_eur_mwh + fee), live)
        hindsight = settle_day_ahead(test, oracle, costs, fee).groupby("date", sort=True)
    for day, plan in plans:
        if day == start or day.day == 1:
            print(f"Replaying {day:%Y-%m-%d} with {live[0]}.", flush=True)
        asset = battery_for_delivery(battery, plan)
        recovery = len(plan)
        if auction_mode:
            recovery -= RECOVERY_PERIODS
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            rows = plan.join(archive, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
            prices, up, down = (rows[column].to_numpy() for column in ("price_eur_mwh", "imbalance_up", "imbalance_down"))
            settled = list(replay_auction_day(rows, stages, day, asset, costs, assumption, live, RISK_WEIGHT,
                                             tolerance, recovery_start=recovery))[-1]
            if settled.strategy.iat[0] != STACK_LABELS[-1]:
                raise RuntimeError("The auction replay stopped before IDA3")
            planned = settled.assign(da_scheduled_mwh=plan.scheduled_mwh.to_numpy())
            batches = []
            for market, days in stages.items():
                stage = days[day]
                opportunities = auction_opportunities(stage, timeline, asset, assumption)
                if opportunities:
                    publication = stage[0].ida_published_at
                    result_time = publication.max() if publication.notna().all() else pd.NaT
                    batches.append(TradingBatch(stage[0].gate.iat[0], opportunities, market.value, result_time))
            reference = solve_benchmark(prices, up, down, batches, recovery, tolerance, asset, costs, fee,
                                        reference_solver, fallback_solver=live)
            benchmark_cash, upper = reference.market_cash, reference.upper_eur
            if benchmark_cash is None:
                raise RuntimeError(f"No feasible hindsight comparison for {day:%Y-%m-%d}")
        else:
            planned = plan
            benchmark_cash = replay_market_cash(hindsight.get_group(day))
            upper = sum(benchmark_cash.values())
        verify_delivery(planned, asset, recovery)
        label = day.date().isoformat()
        output_cash.extend({"date": label, **entry} for entry in market_report(planned, benchmark_cash, markets))
        actual = float(planned.net_eur.sum())
        if auction_mode and actual > upper + .02:
            raise RuntimeError(f"The strategy exceeds the hindsight bound on {label}. Check execution assumptions.")
        daily.append({"date": label, "strategy_eur": actual, "reference_eur": sum(benchmark_cash.values()),
                      "reference_upper_eur": upper, "opening_soc_mwh": asset.initial_soc_mwh,
                      "closing_soc_mwh": asset.target_soc_mwh, "discharged_mwh": float(planned.exported_mwh.sum()),
                      "used_original_forward": bool(planned.used_original_forward.iat[0])})
        dispatch.append(planned)

    daily = pd.DataFrame(daily)
    if abs(daily.closing_soc_mwh.iat[-1] - battery.target_soc_mwh) > 1e-6:
        raise RuntimeError("The backtest did not reach the requested final charge")
    market_daily = pd.DataFrame(output_cash)
    metrics = portfolio_metrics(daily)
    if metrics["strategy_eur"] > metrics["reference_upper_eur"] + .02:
        raise RuntimeError("The strategy exceeds the full reference bound")
    market = market_daily.groupby("market", sort=False)[["strategy_eur", "reference_eur", "traded_mwh"]].sum(min_count=1)
    market["reference_minus_strategy_eur"] = market.reference_eur - market.strategy_eur
    market["capture_pct"] = (100 * market.strategy_eur / market.reference_eur).where(
        market.reference_eur.gt(.005) & market.index.isin(markets))
    monthly = pd.DataFrame([{"month": month, **portfolio_metrics(rows)}
                            for month, rows in daily.groupby(daily.date.str[:7], sort=True)])
    for file, frame in (("schedule", pd.concat(dispatch, ignore_index=True)), ("daily", daily), ("monthly", monthly),
                        ("market", market.reset_index()), ("market_daily", market_daily)):
        atomic_write(output / f"{file}.csv", frame.to_csv(index=False).encode())
    return {**metrics, "policy": POLICY, "asset": request.asset_name, "scope": request.scope, "markets": markets,
            "start": request.start.isoformat(), "end": request.end.isoformat(), "planning_end": request.planning_end.isoformat(),
            "history_start": request.history_start.isoformat(), "train_end": settings["train_end"],
            "calibration_end": settings["calibration_end"], "solver": live[0], "lookahead_days": 2,
            "cash_screen_budget_eur_per_usable_mwh": CASH_BUDGET_EUR_MWH, "scenarios": SCENARIOS,
            "auction_risk_weight": RISK_WEIGHT if auction_mode else None,
            "reference": "Daily hindsight with the strategy’s overnight charge handoffs" if auction_mode
            else "Full-window day-ahead perfect foresight",
            "reference_time_limit_seconds_per_day": REFERENCE_SECONDS_PER_DAY if auction_mode else None,
            "recovery_periods": RECOVERY_PERIODS if auction_mode else 0,
            "auction_terminal_tolerance_mwh": tolerance if auction_mode else None,
            "publication_audit": audit, "second_day_publication_audit": forward_audit, "forecast_scores": forecast_scores}
