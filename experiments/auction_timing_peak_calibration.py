"""Replay a rolling correction for day-ahead price peaks and ramps."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.auction_timing_feedback import center, feedback_paths, make_observation, shift_shape
from experiments.auction_timing_market_lag import code_fingerprint as market_fingerprint, lag_market_profiles, use_market_shape


POLICY = "peak_residual"
QUARTERS = np.arange(96)
ERROR_FIELDS = ("date", "issued", "curve", "error")


def code_fingerprint():
    source = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(source + market_fingerprint().encode()).hexdigest()


def error_fingerprint(path):
    rows = [{field: row[field] for field in ERROR_FIELDS} for row in read_json(path)]
    return sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()


def predictors(price, quarter, day):
    centered = center(price)
    span = max(15., np.quantile(centered, .9) - np.quantile(centered, .1))
    level = np.clip(centered / span, -1.5, 1.5)
    smooth_ramp = np.convolve(np.pad(centered, 2, mode="edge"), [.125, .25, .25, .25, .125], mode="valid")
    ramp = np.clip(4. * np.gradient(smooth_ramp) / span, -1., 1.)
    smooth_level = np.convolve(np.pad(centered, 4, mode="edge"), np.full(9, 1 / 9), mode="valid")
    spike = np.clip(5. * (centered - smooth_level) / span, -1., 1.)
    clock = 2. * np.pi * quarter / 96.
    calendar = np.column_stack((np.sin(clock), np.cos(clock), np.sin(2. * clock), np.cos(2. * clock)))
    weekend = float(day.day_of_week >= 5)
    wide = np.clip((span - 75.) / 100., -.75, 1.5)
    features = np.column_stack((level, level ** 2, level ** 3, ramp, spike, np.abs(spike),
                                calendar, calendar * level[:, None], calendar * spike[:, None],
                                level * weekend, level * wide, spike * wide))
    return features - features.mean(axis=0)


def peak_record(day, quarter, issued, paths, actual):
    if pd.isna(issued) or not np.array_equal(quarter, QUARTERS):
        return None
    expected = center(paths.mean(axis=0))
    return {"date": day, "issued": issued, "curve": expected.tolist(),
            "error": np.clip(center(actual) - expected, -100., 100.).tolist()}


def corrected_paths(day, quarter, paths, observations):
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
    history = [row for row in observations if day - pd.Timedelta(days=65) <= row["date"] < day and row["issued"] < gate]
    latest = max((row["issued"] for row in history), default=None)
    audit = {"date": day.strftime("%Y-%m-%d"), "previous_dates": len(history),
             "latest_issue_utc": latest.isoformat() if latest is not None else None}
    if len(history) < 15:
        return paths, audit
    features = predictors(paths.mean(axis=0), quarter, day)
    samples = np.stack([predictors(np.asarray(row["curve"]), QUARTERS, row["date"]) for row in history])
    target = np.stack([row["error"] for row in history])
    age = np.array([(day - row["date"]).days for row in history])
    weights = np.exp(-age / 22.)
    scale = np.maximum(.09, np.sqrt(np.average(np.mean(samples ** 2, axis=1), weights=weights, axis=0)))
    fit = samples / scale
    x = (fit * np.sqrt(weights[:, None, None] / 96.)).reshape(-1, features.shape[1])
    y = (target * np.sqrt(weights[:, None] / 96.)).ravel()
    coefficients = np.linalg.solve(x.T @ x + 7. * np.eye(x.shape[1]), x.T @ y)
    correction = np.clip(features @ (coefficients / scale), -26., 26.)
    return shift_shape(paths, .6 * correction), audit


def load_warmup(paths, date_field, first):
    rows = [{**row, date_field: pd.Timestamp(row[date_field]), "issued": pd.Timestamp(row["issued"])}
            for path in paths for row in read_json(path)]
    days = [row[date_field] for row in rows]
    if any(day >= first for day in days) or len(set(days)) != len(days):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    if any(pd.isna(row["issued"]) or row["issued"].tzinfo is None for row in rows):
        raise ValueError("Warm-up rows require verified publication timestamps")
    return rows


def run(args):
    if not args.start <= args.end <= HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep development and historical evaluation separate and end in November")
    if args.warmup_begin and (args.warmup_begin >= args.start or args.start > DESIGN_END or args.warmup or args.error_warmup):
        raise ValueError("Earlier reconstructed data is for development only")
    selection = None
    warmup_hashes = [fingerprint(path) for path in args.warmup]
    error_hashes = [error_fingerprint(path) for path in args.error_warmup]
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policy") != POLICY or not args.benchmark
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END):
            raise ValueError("Use the development selection and matched benchmark")
        if (args.start, args.end) == PRIMARY_DATES and (selection.get("evaluation_warmup_sha256") != warmup_hashes
                or selection.get("evaluation_error_warmup_sha256") != error_hashes):
            raise ValueError("Use the frozen warm-up forecasts and price errors")
    first = args.warmup_begin or args.start
    all_dates = load_study(argparse.Namespace(**{**vars(args), "start": first}))
    dates = all_dates.dates[all_dates.dates >= pd.Timestamp(args.start)]
    study = replace(all_dates, dates=dates)
    known = read_control(study, args.control_replay)
    observations = load_warmup(args.warmup, "day", dates[0])
    errors = load_warmup(args.error_warmup, "date", dates[0])
    first_observation, first_error = len(observations), len(errors)
    history = price_analogs(study)
    features = lag_market_profiles(study.market_inputs[0])
    forecasts, audits = forecast_months(all_dates, adaptive_errors=True)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, decisions = [], []
    for day in all_dates.dates:
        raw = study.sessions[day]
        local = pd.DatetimeIndex(raw["delivery_utc"]).tz_convert(MADRID)
        quarter = np.asarray(local.hour * 4 + local.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarter, context, history)
        corrected, feedback_audit = feedback_paths(day, quarter, context, fixed, observations)
        shape, market_audit = use_market_shape(day, quarter, context, fixed, corrected["shape_feedback"],
                                               history, features, ("lagged_da_match",))
        base = shape["lagged_da_match"]
        prices, audit = corrected_paths(day, quarter, base, errors)
        issued = history[1].get(day)
        actual = raw["price_eur_mwh"].to_numpy()
        observation = make_observation(day, issued, quarter, context, fixed, actual)
        error = peak_record(day, quarter, issued, base, actual)
        if observation is not None:
            observations.append(observation)
        if error is not None:
            errors.append(error)
        if day < dates[0]:
            continue
        decisions.append({**audit, "price_feedback": feedback_audit, "market_match": market_audit["lagged_da_match"]})
        schedule, battery = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        reference = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
        opportunities = market_opportunities(study, day, schedule, battery)
        started = perf_counter()
        plan = day_dispatch(study, schedule, battery, costs, hours, prices, reference)
        submitted = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
        result = study.replay(day, submitted, battery, auction_scenario_policy=auction_paths)
        runtime = perf_counter() - started
        executed = verify_auction_execution(study, day, submitted, result, battery, opportunities)
        net = float(result["net_eur"].sum())
        records.append({"date": day.strftime("%Y-%m-%d"), "policy": POLICY, "net_eur": net,
                        "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                        "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                        "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()), **executed,
                        **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum()) for market in AUCTIONS}})
        if (day - dates[0]).days % 7 == 0 or day == dates[-1]:
            print(f"Replayed the four auctions through {day:%Y-%m-%d}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    results = score(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "peak_decisions": decisions})
    for file, field, rows in (("published_feedback.json", "day", observations[first_observation:]),
                              ("published_peak_errors.json", "date", errors[first_error:])):
        write_json(args.output / file, [{**row, field: row[field].isoformat(), "issued": row["issued"].isoformat()} for row in rows])
    write_json(args.output / "timing_peak_calibration_comparison.json",
               {**study.contract, "dates": [args.start, args.end], "days": len(dates), "code_sha256": code_fingerprint(),
                "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"), "selection": selection,
                "warmup_begin": args.warmup_begin or None, "warmup_sha256": warmup_hashes, "error_warmup_sha256": error_hashes,
                "solver": study.solver[0], "submission_audit": "partial_fill_extrema",
                "perfect_foresight_eur": bounds, "results": results,
                "targets": target_checks(results[POLICY]) if (args.start, args.end) == PRIMARY_DATES else {}})
    result = results[POLICY]
    print(f"{POLICY}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--warmup-begin", default="", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d") if value else "")
    parser.add_argument("--warmup", nargs="*", type=Path, default=[])
    parser.add_argument("--error-warmup", nargs="*", type=Path, default=[])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--solver", default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
