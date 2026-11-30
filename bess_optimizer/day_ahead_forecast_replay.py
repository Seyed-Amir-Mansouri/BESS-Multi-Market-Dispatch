"""Test refreshed day-ahead forecasts through the same four-auction policy."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .auction_execution_audit import verify_auction_execution
from .auction_history import confirmed_prices, published_history
from .auction_learning_study import load_study, market_opportunities
from .auction_stack import AUCTIONS
from .day_ahead_adaptation import adapt_paths, published_error_history
from .day_ahead_study import predict_shapes, shape_features
from .dispatch import solve_dispatch
from .forecast import feature_frame, fit_forecast
from .fundamental_history import saved_archive
from .ida1 import scheduled_dispatch
from .market import MADRID, Market
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import auction_paths
from .weighted_price_timing import dispatch_weights

POLICIES = ("current", "da_current_risk", "da_recent_fit", "da_recent_shape", "da_recent_risk", "da_blended_risk")
TIMING_POLICIES = ("current", "da_recent_risk", "da_plain_timing_risk", "da_trade_timing_median", "da_trade_timing_risk")
ADAPTIVE_POLICIES = ("current", "da_recent_risk", "da_recent_error_risk", "da_context_error_risk", "da_forecast_agreement")
TRAINING_DAYS = 210
CALIBRATION_DAYS = 35
TIMING_CHARGE_WEIGHT = 1.
TIMING_DISCHARGE_WEIGHT = 3.


def recent_quarters(history, first):
    """Limit fitting to published native quarter-hour days before each monthly decision."""
    frame = history.loc[history["duration_minutes"].eq(15) & history["date"].ge(first - pd.Timedelta(days=TRAINING_DAYS))]
    train, calibration, audit = published_history(frame, first - pd.Timedelta(days=CALIBRATION_DAYS), first)
    if audit["training_days"] < 45 or audit["calibration_days"] < 10:
        raise ValueError(f"{first:%Y-%m}: need 45 published training days and ten published calibration days")
    return train, calibration, audit


def forecast_months(study, *, trade_timing=False, adaptive_errors=False):
    history = feature_frame(*study.market_inputs, as_of=Market.DAY_AHEAD, fundamental_archive=saved_archive(study.settings))
    history["known_at"] = confirmed_prices(history)
    if trade_timing:
        history, timing_features = shape_features(history)
    if study.settings["forecast_mode"] != "fixed":
        raise ValueError("The paired scenario control needs the original fixed day-ahead forecaster")
    train_end, calibration_end = map(pd.Timestamp, (study.settings["train_end"], study.settings["calibration_end"]))
    shift = pd.Timedelta(days=1)
    old_train, old_calibration, original = published_history(history, train_end + shift, calibration_end + shift)
    incumbent = fit_forecast(old_train, old_calibration, use_gas=False, rolling=False)
    forecasts, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        train, calibration, audit = recent_quarters(history, first)
        model = fit_forecast(train, calibration, use_gas=False, rolling=False)
        days = study.dates[study.dates.to_period("M") == first.to_period("M")]
        evaluation = history.loc[history["date"].isin(days)].reset_index(drop=True)
        estimates = model.predict(evaluation, calibration, update_offsets=False)
        originals = incumbent.predict(evaluation, old_calibration, update_offsets=False)
        errors = None
        if adaptive_errors:
            # Include earlier decisions in this month even if the replay slice starts later.
            recent_days = history.loc[history["date"].between(first, days[-1])]
            error_frame = pd.concat([calibration, recent_days], ignore_index=True)
            error_median = model.predict(error_frame, calibration, update_offsets=False)[:, 4]
            errors = published_error_history(error_frame, error_median)
            audit["adaptive_decisions"] = []
        timing = {}
        if trade_timing:
            costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
            weights, active = dispatch_weights(train, study.battery, costs, study.solver, charge_weight=TIMING_CHARGE_WEIGHT,
                                               discharge_weight=TIMING_DISCHARGE_WEIGHT)
            timing["plain"] = predict_shapes(train, evaluation, estimates[:, 4], timing_features)
            timing["weighted"] = predict_shapes(train, evaluation, estimates[:, 4], timing_features, weights=weights)
            audit["timing_train_periods"] = len(weights)
            audit["timing_trade_periods"] = active
        for date, indices in evaluation.groupby("date", sort=True).indices.items():
            rows = evaluation.iloc[indices]
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(date.date()))):
                raise ValueError(f"{date:%Y-%m-%d}: a forecast is missing delivery intervals")
            quarters = rows["quarter"].to_numpy()
            quantiles = estimates[indices]
            old_quantiles = originals[indices]
            np.testing.assert_allclose(old_quantiles[:, [2, 4, 6]], study.sessions[date][["q10", "q50", "q90"]], atol=1e-8, rtol=0.)
            count, seed = study.settings["scenarios"], int(date.strftime("%Y%m%d"))
            paths = model.scenarios(quantiles, quarters, count, seed)
            old_paths = incumbent.scenarios(old_quantiles, quarters, count, seed)
            corrected = ()
            if errors is not None:
                rolling, context, correction_audit = adapt_paths(date, quarters, quantiles[:, 4], paths, errors)
                corrected = rolling, context
                audit["adaptive_decisions"].append(correction_audit)
            forecasts[date] = timeline, quantiles[:, 4], paths, old_paths, {name: shape[indices] for name, shape in timing.items()}, corrected
        audits.append({"month": first.strftime("%Y-%m"), "forecast_dates": days.strftime("%Y-%m-%d").tolist(), **audit})
        print(f"{first:%Y-%m}: fitted on {audit['training_days']} quarter-hour delivery days", flush=True)
    if set(forecasts) != set(study.dates):
        raise ValueError("Need an aligned forecast for every replay day")
    return forecasts, {"original": original, "monthly_refits": audits}


def day_ahead_plans(study, schedule, battery, forecasts):
    yield "current", schedule
    timeline, median, paths, old_paths, timing, corrected = forecasts
    if not timeline.equals(pd.DatetimeIndex(schedule["delivery_utc"])) or timeline.tz_convert(MADRID)[0].hour != 0:
        raise ValueError("The refreshed forecast must start at the first matched delivery interval")
    hours = schedule["duration_minutes"].to_numpy() / 60.
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    reference = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    position = scheduled_dispatch(reference, hours, battery, study.solver)
    old_median = schedule["q50"].to_numpy()
    prices = {"da_current_risk": old_paths, "da_recent_fit": median,
              "da_recent_shape": median + np.median(old_median) - np.median(median),
              "da_recent_risk": paths, "da_blended_risk": paths + .5 * (old_median - median)}
    if timing:
        prices = {"da_recent_risk": paths, "da_plain_timing_risk": paths + (timing["plain"] - median),
                  "da_trade_timing_median": timing["weighted"], "da_trade_timing_risk": paths + (timing["weighted"] - median)}
    if corrected:
        rolling, context = corrected
        prices = {"da_recent_risk": paths, "da_recent_error_risk": rolling, "da_context_error_risk": context,
                  "da_forecast_agreement": np.vstack([old_paths, context])}
    for name, price in prices.items():
        risk = study.settings["risk_weight"] if price.ndim == 2 else 0.
        agreement = None
        if name == "da_forecast_agreement":
            risk = .35
            agreement = (len(old_paths), len(context))
        dispatch = solve_dispatch(price, hours, battery, costs, study.solver, risk_weight=risk,
                                  risk_reference=position if risk else None, forecast_group_sizes=agreement)
        if agreement is not None:
            delta = (dispatch.settle(price, costs, hours=hours) - position.settle(price, costs, hours=hours)).sum(axis=1)
            if min(group.mean() for group in np.split(delta, np.cumsum(agreement)[:-1])) < -1e-5:
                raise ValueError("The forecast agreement failed the independent settlement check")
        yield name, schedule.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)


def run(args):
    study = load_study(args)
    if pd.Timestamp(args.design_end) >= study.dates[0]:
        raise ValueError("Freeze the forecast method before the first replay date")
    forecasts, audits = forecast_months(study, trade_timing=args.trade_timing, adaptive_errors=args.adaptive_errors)
    records = []
    for day in study.dates:
        schedule, battery = study.plan(day)
        opportunities = market_opportunities(study, day, schedule, battery)
        typical = study.control.loc[day]
        started = perf_counter()
        for name, planned in day_ahead_plans(study, schedule, battery, forecasts[day]):
            result = study.replay(day, planned, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, planned, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            if name == "current" and abs(net - typical["net_eur"]) >= .02:
                raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the four-auction control")
            records.append({"date": day.date().isoformat(), "policy": name, "net_eur": net,
                            "net_with_inventory_eur": net + typical["inventory_value_change_eur"],
                            "recovery_mwh": float(result["deviation_mwh"].abs().sum()), "runtime_seconds": runtime,
                            **execution, **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum())
                                            for market in AUCTIONS}})
            started = perf_counter()
        print(f"{day:%Y-%m-%d}: replayed current and refreshed forecasts", flush=True)
    policies = TIMING_POLICIES if args.trade_timing else POLICIES
    if args.adaptive_errors:
        policies = ADAPTIVE_POLICIES
    metadata = {**study.contract, "dates": study.dates.strftime("%Y-%m-%d").tolist(), "policies": list(policies),
                "development_dates": ["2025-11-01", args.design_end], "solver": study.solver[0],
                "submission_audit": "partial_fill_extrema", "monthly_refits": True}
    if args.trade_timing:
        metadata["trade_timing"] = {"charge_extra_weight": TIMING_CHARGE_WEIGHT, "discharge_extra_weight": TIMING_DISCHARGE_WEIGHT}
    if args.adaptive_errors:
        metadata["adaptive_errors"] = True
    atomic_write(args.output / "forecast_audit.json", json.dumps(audits, indent=2, allow_nan=False).encode())
    atomic_write(args.output / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
    atomic_write(args.output / "replay.json", json.dumps(metadata, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--design-end", default="2026-04-27", help="Latest date used to choose the forecast method")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trade-timing", action="store_true", help="Compare ordinary and dispatch-weighted price shapes")
    mode.add_argument("--adaptive-errors", action="store_true", help="Compare updates using published price forecast errors")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
