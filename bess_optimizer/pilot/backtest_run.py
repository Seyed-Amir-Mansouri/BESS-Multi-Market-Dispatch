"""Recompute an owner-specific cash-screened backtest and its hindsight reference."""

import json
from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.dispatch import battery_for_delivery, make_solver, solve_dispatch
from bess_optimizer.five_market_benchmark import check_continuous_fills, replay_market_cash, solve_benchmark
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import recovery_history, recovery_premiums
from bess_optimizer.settlement import metered_charges, wear_charges

from .backtest_errors import BacktestError, describe_error
from .backtest_inputs import BacktestRequest, MARKET_SCOPES, ONE_DAY, RESERVE_SCOPES, calendar_window, downloaded_inputs, eligible_windows, inspect_request, load_inputs
from .backtest_markets import capacity_forecasts, capacity_history, energy_replay, market_coverage, reserve_replay, trade_reference
from .forecast_models import ModelBundle, auction_model, forward_prices, quantile_fit

POLICY = "Cash-screened two-day dispatch"
CASH_BUDGET_EUR_MWH = 12.50
SCENARIOS = 32
RECOVERY_PERIODS = 8
REFERENCE_SECONDS_PER_DAY = 15
RISK_WEIGHT = 0.10
CASH_TOLERANCE_EUR = .02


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
    activation = "delivered_up_mwh" in rows
    if activation:
        # Capacity activation can charge and discharge at different moments in the same quarter.
        deviation -= (rows.delivered_up_mwh - rows.delivered_down_mwh).to_numpy()
    tol = 1e-6
    if (not np.isfinite(rows[["net_eur", "soc_mwh", "scheduled_mwh"]]).all().all()
            or not np.allclose(soc, rows.soc_mwh, atol=tol, rtol=0)
            or not np.allclose(deviation, rows.deviation_mwh, atol=tol, rtol=0)
            or np.abs(deviation[:recovery]).max(initial=0.) > tol
            or max(buy.max() - battery.import_mw / 4, sell.max() - battery.export_mw / 4) > tol
            or min(buy.min(), sell.min(), soc.min()) < -tol or soc.max() > battery.usable_mwh + tol
            or (not activation and np.minimum(buy, sell).max() > tol)
            or abs(soc[-1] - battery.target_soc_mwh) > tol):
        raise RuntimeError(f"Delivery failed the power, inventory or recovery check on {rows.date.iat[0]:%Y-%m-%d}")
    charges = rows[["grid_charge_eur", "energy_tax_eur", "wear_eur", "final_import_fee_eur"]].sum().sum()
    if abs(settled_cash(rows)["Battery costs"] + charges) > .005:
        raise RuntimeError(f"Market cash does not reconcile with metered battery costs on {rows.date.iat[0]:%Y-%m-%d}")


def settled_cash(rows):
    return replay_market_cash(rows, capacity_eur=rows["capacity_eur"].sum() if "capacity_eur" in rows else 0.,
                              activation_eur=rows["activation_eur"].sum() if "activation_eur" in rows else 0.)


def hindsight_cash(primary, verified_strategy_cash, day, restricted=None):
    """Keep the strongest audited feasible schedule and the full market upper bound."""
    candidates = []
    if primary.market_cash is not None:
        source = "Day-ahead fallback" if primary.used_day_ahead_fallback else "Full-scope hindsight"
        candidates.append((source, primary.market_cash))
    if restricted is not None and restricted.market_cash is not None:
        candidates.append(("Hindsight with continuous orders switched off", restricted.market_cash))
    candidates.append(("Audited strategy schedule", verified_strategy_cash))
    source, cash = max(candidates, key=lambda candidate: sum(candidate[1].values()))
    feasible = sum(cash.values())
    if feasible > primary.upper_eur + CASH_TOLERANCE_EUR:
        raise RuntimeError(f"The hindsight upper bound excludes a verified schedule on {day:%Y-%m-%d}. Check execution assumptions.")
    return cash, max(feasible, primary.upper_eur), source


def market_report(rows, reference, markets):
    actual = settled_cash(rows)
    da = rows.da_scheduled_mwh if "da_scheduled_mwh" in rows else rows.scheduled_mwh
    volume = {"DA": da.abs().sum()}
    for market in ("IDA1", "IDA2", "IDA3", "Continuous"):
        field = f"{market.lower()}_filled_mwh"
        if field in rows:
            volume[market] = rows[field].abs().sum()
    if "aFRR energy" in markets:
        volume["aFRR energy"] = rows.reindex(columns=["delivered_up_mwh", "delivered_down_mwh"]).sum().sum()
    reserve = rows.reindex(columns=["reserve_up_mw", "reserve_down_mw"]).sum().sum() / 4
    return [{"market": market, "strategy_eur": actual[market], "reference_eur": reference[market],
             "reference_minus_strategy_eur": reference[market] - actual[market],
             "traded_mwh": float(volume[market]) if market in volume else None,
             "reserved_mw_hours": float(reserve) if market == "aFRR capacity" else None,
             "capture_pct": 100 * actual[market] / reference[market] if reference[market] > .005 and market in markets else None}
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
    phase = "preparing"
    try:
        write_json(output / "status.json", {"phase": "preparing"})
        started = perf_counter()
        write_json(output / "request.json", request.payload())
        paths = request.inputs if request.inputs is not None else downloaded_inputs(
            request, cache or output / "market_data", refresh=refresh_data,
        )
        frames, fingerprints = load_inputs(paths, request)
        calendar = calendar_window(*frames[:2], request.scope)
        dates = pd.date_range(request.start, request.end)
        calendar, evidence, trades, reserve = market_coverage(
            calendar, request.scope, dates, trades_path=request.trades, reserve_prices=request.reserve_prices,
            reserve_curves=request.reserve_curves, reserve_activation=request.reserve_activation,
        )
        coverage = eligible_windows(calendar)
        atomic_write(output / "coverage.csv", coverage.to_csv(index=False).encode())
        if len(evidence.columns):
            atomic_write(output / "market_coverage.csv", evidence.reindex(dates).rename_axis("date").to_csv().encode())
        history, train, calibration, audit = inspect_request(frames, request, calendar)
        bundle = ModelBundle(request.forecast_version) if request.forecast_version else None
        if bundle:
            required = {"Second day", *MARKET_SCOPES[request.scope]}
            if request.scope in RESERVE_SCOPES:
                required.update(CAPACITY_PRICES)
            if missing := sorted(required.difference(bundle.files)):
                raise BacktestError(f"The forecast version is missing {', '.join(missing)}.",
                                    "Select a version that includes the required forecasters or fit for these backtest dates.")
        if reserve is not None and not reserve.curves:
            raise BacktestError("None of the selected dates has verified aFRR coverage.",
                                "Review the market coverage table. Choose dates with complete ESIOS records and matched offer curves, or choose a scope without aFRR.")
        if trades is not None:
            fingerprints.update(trades.fingerprints(dates))
        if reserve is not None:
            fingerprints.update(reserve.fingerprints)
        if prepare_only:
            if reserve is not None:
                capacity_history(history, request, reserve.market)
            write_json(output / "inputs.json", {"paths": {key: str(path) for key, path in paths.items()}, "sha256": fingerprints})
            write_json(output / "status.json", {"phase": "data_ready"})
            return None
        phase = "running"
        write_json(output / "status.json", {"phase": phase})
        report = replay(request, frames, history, train, calibration, audit, output, trades=trades, reserve=reserve, bundle=bundle)
        report.update(input_paths={key: str(path) for key, path in paths.items()}, input_sha256=fingerprints,
                      runtime_seconds=round(perf_counter() - started, 2))
        write_json(output / "report.json", report)
        write_json(output / "status.json", {"phase": "complete"})
        return report
    except Exception as error:
        message, action = describe_error(error, phase=phase)
        write_json(output / "status.json", {"phase": "failed", "error": message, "action": action})
        raise


def replay(request, inputs, history, train, calibration, audit, output, *, trades=None, reserve=None, bundle=None):
    battery, costs, assumption = request.battery, request.costs, request.auction
    fee = assumption.final_import_fee_eur_mwh
    live = make_solver(request.solver)
    start, end = pd.Timestamp(request.start), pd.Timestamp(request.end)
    planning = history.loc[history.date.between(start, pd.Timestamp(request.planning_end))].reset_index(drop=True)
    test = planning.loc[planning.date.le(end)].copy()
    print(f"{'Loading' if bundle else 'Fitting'} day-ahead forecasts for {request.asset_name}.", flush=True)
    forecast = quantile_fit("DA", train, calibration, bundle=bundle)
    estimates = forecast.predict(planning, calibration)
    forward, forward_audit = forward_prices(history, request.train_end, request.calibration_end,
                                            timeline=pd.DatetimeIndex(planning.delivery_utc), bundle=bundle)
    if not np.isfinite(estimates).all() or not np.isfinite(forward).all():
        raise ValueError("The forecast models did not produce finite prices for every planning interval")
    plans = cash_screened_dispatch(planning, estimates, forward, forecast, battery, costs, fee, live, end)
    output_cash, daily, dispatch = [], [], []
    markets = [market.value for market in MARKET_SCOPES[request.scope]]
    auction_mode = len(markets) > 1
    if trades is not None:
        markets.append("Continuous")
    if reserve is not None:
        markets.extend(("aFRR capacity", "aFRR energy"))
    continuous = replace(assumption, quote_buffer_eur_mwh=3.)
    tolerance = min(2., .05 * battery.usable_mwh)
    forecast_scores = {"DA": {"observations": len(test),
                              "median_mae_eur_mwh": float((test.price_eur_mwh - estimates[test.index, 4]).abs().mean())}}
    if auction_mode:
        auctions, esios, gas = inputs
        archive = esios.set_index(pd.to_datetime(esios.delivery_utc, utc=True, format="mixed"))[["imbalance_up", "imbalance_down"]]
        recovery_inputs = recovery_history(archive, auctions) if trades is not None or reserve is not None else None
        reserve_forecast = (capacity_forecasts(inputs, history, request, reserve.market, bundle=bundle, delivery_days=reserve.curves)
                            if reserve is not None else None)
        stages = {}
        for market in (Market.IDA1, Market.IDA2, Market.IDA3):
            print(f"{'Loading' if bundle else 'Fitting'} {market.value} spreads and fill scenarios.", flush=True)
            stages[market], forecast_scores[market.value] = auction_model(
                inputs, archive, market, request.train_end, request.calibration_end,
                bundle=bundle, window=(request.start, request.end, SCENARIOS),
            )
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
        reserve_status = None
        alternate_eur = None
        excluded_prints = 0
        reference_source = "Full-window day-ahead hindsight"
        if auction_mode:
            recovery -= RECOVERY_PERIODS
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            rows = plan.join(archive, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
            prices, up, down = (rows[column].to_numpy() for column in ("price_eur_mwh", "imbalance_up", "imbalance_down"))
            tape, joint = {}, None
            if trades is not None:
                tape, excluded_prints = trades.read(day, timeline)
            premiums = recovery_premiums(recovery_inputs, day) if tape else np.zeros(2)
            settled, orders = energy_replay(rows, day, stages, tape, premiums, asset, request, live, recovery, tolerance, continuous)
            if reserve is not None:
                if day in reserve.curves:
                    settled, orders, joint, reserve_status, alternate_eur = reserve_replay(
                        day, rows, stages, tape, premiums, asset, request, live, recovery, tolerance, continuous,
                        settled, orders, recovery_inputs, reserve, reserve_forecast,
                    )
                else:
                    reserve_status = reserve.available.at[day]
            planned = settled.assign(da_scheduled_mwh=plan.scheduled_mwh.to_numpy())
            batches, order_frame = trade_reference(day, timeline, rows, stages, tape, asset, request, continuous, orders)
            if order_frame is not None:
                check_continuous_fills(day, timeline, rows, planned, batches, order_frame, continuous.fee_eur_mwh)
            verify_delivery(planned, asset, recovery)
            actual_cash = settled_cash(planned)
            reference = solve_benchmark(prices, up, down, batches, recovery, tolerance, asset, costs, fee,
                                        reference_solver, fallback_solver=live, joint_reserve=joint)
            restricted = None
            auctions_only = tuple(batch for batch in batches if batch.market != "Continuous")
            if (len(auctions_only) < len(batches)
                    and (reference.feasible_eur is None or reference.feasible_eur < sum(actual_cash.values()))):
                # Zero continuous orders are also feasible in the full model. The extra solve
                # improves the feasible schedule without weakening the full-scope bound.
                restricted = solve_benchmark(prices, up, down, auctions_only, recovery, tolerance, asset, costs, fee,
                                             reference_solver, fallback_solver=live, joint_reserve=joint)
            benchmark_cash, upper, reference_source = hindsight_cash(reference, actual_cash, day, restricted)
        else:
            planned = plan
            verify_delivery(planned, asset, recovery)
            benchmark_cash = replay_market_cash(hindsight.get_group(day))
            upper = sum(benchmark_cash.values())
        label = day.date().isoformat()
        output_cash.extend({"date": label, **entry} for entry in market_report(planned, benchmark_cash, markets))
        actual = float(planned.net_eur.sum())
        daily.append({"date": label, "strategy_eur": actual, "reference_eur": sum(benchmark_cash.values()),
                      "reference_upper_eur": upper, "opening_soc_mwh": asset.initial_soc_mwh,
                      "closing_soc_mwh": asset.target_soc_mwh, "discharged_mwh": float(planned.exported_mwh.sum()),
                      "reference_schedule": reference_source,
                      "continuous_excluded_prints": excluded_prints, "afrr_status": reserve_status,
                      "export_first_strategy_eur": alternate_eur if alternate_eur is not None else actual,
                      "used_original_forward": bool(planned.used_original_forward.iat[0])})
        dispatch.append(planned)

    daily = pd.DataFrame(daily)
    if abs(daily.closing_soc_mwh.iat[-1] - battery.target_soc_mwh) > 1e-6:
        raise RuntimeError("The backtest did not reach the requested final charge")
    market_daily = pd.DataFrame(output_cash)
    metrics = portfolio_metrics(daily)
    if metrics["strategy_eur"] > metrics["reference_upper_eur"] + .02:
        raise RuntimeError("The strategy exceeds the full reference bound")
    market = market_daily.groupby("market", sort=False)[["strategy_eur", "reference_eur", "traded_mwh", "reserved_mw_hours"]].sum(min_count=1)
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
            "history_start": request.history_start.isoformat(), "train_end": request.train_end.isoformat(),
            "calibration_end": request.calibration_end.isoformat(), "solver": live[0], "lookahead_days": 2,
            "forecast_version": bundle.manifest["version"] if bundle else None,
            "cash_screen_budget_eur_per_usable_mwh": CASH_BUDGET_EUR_MWH, "scenarios": SCENARIOS,
            "auction_risk_weight": RISK_WEIGHT if auction_mode else None,
            "reference": "Daily hindsight with the strategy’s overnight charge handoffs" if auction_mode
            else "Full-window day-ahead perfect foresight",
            "reference_time_limit_seconds_per_day": REFERENCE_SECONDS_PER_DAY if auction_mode else None,
            "reference_schedule_counts": daily.reference_schedule.value_counts().to_dict(),
            "recovery_periods": RECOVERY_PERIODS if auction_mode else 0,
            "auction_terminal_tolerance_mwh": tolerance if auction_mode else None,
            "afrr_eligible_days": len(reserve.curves) if reserve is not None else None,
            "afrr_awarded_days": int(daily.afrr_status.eq("Capacity awarded").sum()) if reserve is not None else None,
            "continuous_days": len(daily) if trades is not None else None,
            "publication_audit": audit, "second_day_publication_audit": forward_audit, "forecast_scores": forecast_scores}
