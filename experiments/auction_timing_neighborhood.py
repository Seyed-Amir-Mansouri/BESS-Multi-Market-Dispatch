"""Test similar-day price curves matched by shape and by delivery period."""

import argparse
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
from bess_optimizer.day_ahead_adaptation import MINIMUM_DAYS, available_error_days
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import read_control, score, source_fingerprint, target_checks


POLICIES = ("shape_neighbors", "local_neighbors", "nearest_neighbors")


def neighbor_distances(profiles, target):
    """Use robust denominators so unusual forecasts retain a meaningful distance."""
    valid = np.isfinite(profiles).all(axis=0) & np.isfinite(target)
    previous, current = profiles[:, valid], target[valid]
    if not valid.any():
        return valid, np.empty((len(profiles), 0))
    scale = np.maximum(np.quantile(previous, .85, axis=0) - np.quantile(previous, .15, axis=0), 250.)
    return valid, np.square((previous - current) / scale)


def expected_profile(history, squared_distance, age):
    centered = -.5 * squared_distance - age / 14.
    weights = np.exp(centered - np.max(centered, axis=0))
    weights /= weights.sum(axis=0)
    if weights.ndim == 1:
        return weights @ history, float(1. / np.square(weights).sum())
    return np.sum(weights * history, axis=0), float(np.min(1. / np.square(weights).sum(axis=0)))


def neighbor_paths(day, quarters, context, fixed, history, policies):
    shapes, issued, profiles = history
    available = available_error_days(day, shapes, issued)
    same = available[(available.day_of_week >= 5) == (day.day_of_week >= 5)]
    if len(same) >= MINIMUM_DAYS:
        available = same
    audit = {"date": day.strftime("%Y-%m-%d"), "previous_dates": len(available),
             "latest_issue_utc": issued.loc[available].max().isoformat() if len(available) else None, "effective_days": {}}
    if len(available) < MINIMUM_DAYS:
        return dict.fromkeys(policies, fixed), audit
    previous = profiles.loc[available]
    target = profiles.loc[day]
    valid, raw = neighbor_distances(previous.to_numpy(), target.to_numpy())
    if not valid.any():
        return dict.fromkeys(policies, fixed), audit
    # Demean each feature across the six four-hour blocks to match the weather profile's shape.
    centered = [previous[group].sub(previous[group].mean(axis=1), axis=0) for group in previous.columns.get_level_values(0).unique()]
    target_centered = [target[group] - target[group].mean() for group in target.index.get_level_values(0).unique()]
    _, relative = neighbor_distances(pd.concat(centered, axis=1).to_numpy(), pd.concat(target_centered).to_numpy())
    global_distance = raw.mean(axis=1)
    profile_distance = .4 * global_distance + .6 * relative.mean(axis=1) if relative.shape[1] else global_distance
    age = (day - available).days.to_numpy()
    calendar = previous.columns.get_level_values(1).to_numpy()[valid]
    center = (quarters / 16.) - .5
    locality = np.exp(-.5 * np.square((calendar[:, None] - center[None, :]) / .8))
    locality /= locality.sum(axis=0)
    local_distance = .25 * global_distance[:, None] + .75 * (raw @ locality)
    distances = {"shape_neighbors": (profile_distance, age), "local_neighbors": (local_distance, age[:, None]),
                 "nearest_neighbors": (4. * profile_distance, age)}
    actual_shapes = shapes.loc[available].to_numpy()[:, quarters]
    curve = context.mean(axis=0)
    output = {}
    for policy in policies:
        shape, effective = expected_profile(actual_shapes, *distances[policy])
        audit["effective_days"][policy] = effective
        if effective < 4.:
            output[policy] = fixed
        else:
            adjustment = shape - np.median(shape) - (curve - np.median(curve))
            output[policy] = context + .40 * adjustment
    return output, audit


def code_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode() + source_fingerprint().encode()).hexdigest()


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != list(args.policies)
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark):
            raise ValueError("Use a frozen development selection and the matched benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, neighbors = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, asset = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        timeline = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        quarters = np.asarray(timeline.hour * 4 + timeline.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarters, context, history)
        forecasts_by_policy, audit = neighbor_paths(day, quarters, context, fixed, history, args.policies)
        neighbors.append(audit)
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, asset, study.solver)
        markets = market_opportunities(study, day, schedule, asset)
        for policy, paths in forecasts_by_policy.items():
            started = perf_counter()
            plan = day_dispatch(study, schedule, asset, costs, hours, paths, stock)
            planned = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, planned, asset, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, planned, result, asset, markets)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": asset.initial_soc_mwh, "closing_soc_mwh": asset.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()),
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum())
                                            for m in AUCTIONS}})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "matched_days": neighbors})
    write_json(args.output / "timing_neighborhood_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "selection": selection, "solver": study.solver[0], "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": bounds,
               "results": metrics, "targets": targets})
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
