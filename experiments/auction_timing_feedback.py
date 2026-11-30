"""Learn when to trust similar-day prices from verified out-of-sample forecast errors."""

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
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, match_quality, read_control, score, source_fingerprint, target_checks
from experiments.auction_timing_neighborhood import code_fingerprint as neighbor_fingerprint, neighbor_paths


POLICIES = ("band_feedback", "shape_feedback")
NEAREST_POLICIES = ("nearest_60", "nearest_reliable", "nearest_with_feedback")
SLOTS = np.arange(96)
MINIMUM_DAYS = 12


def eligible_rows(day, observations):
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
    since = day - pd.Timedelta(days=45)
    return [row for row in observations if since <= row["day"] < day and row["issued"] < gate]


def center(values):
    return values - np.median(values)


def shift_shape(paths, interval_change):
    curve = paths.mean(axis=0)
    level_change = np.median(curve + interval_change) - np.median(curve)
    return paths + interval_change - level_change


def feedback_paths(day, quarters, context, fixed, observations):
    previous = eligible_rows(day, observations)
    audit = {"date": day.strftime("%Y-%m-%d"), "previous_dates": len(previous),
             "latest_issue_utc": max((item["issued"] for item in previous), default=None)}
    if audit["latest_issue_utc"] is not None:
        audit["latest_issue_utc"] = audit["latest_issue_utc"].isoformat()
    if len(previous) < MINIMUM_DAYS:
        return dict.fromkeys(POLICIES, fixed), audit
    elapsed = np.array([(day - row["day"]).days for row in previous])
    recency = np.exp(-elapsed / 14.)
    shifts = np.array([row["shift"] for row in previous])
    error = np.array([row["fixed_error"] for row in previous])
    bands = (np.arange(0, 32), np.arange(32, 68), np.arange(68, 96))
    coefficients = []
    for band in bands:
        forecast_energy = np.mean(np.square(shifts[:, band]), axis=1)
        numerator = recency @ np.mean(shifts[:, band] * error[:, band], axis=1)
        penalty = 10. * np.median(forecast_energy) + 1.
        coefficient = np.clip(numerator / (recency @ forecast_energy + penalty), -.25, .40)
        coefficients.append(coefficient)
    quarter_correction = np.interp(quarters, [15.5, 49.5, 81.5], coefficients)
    forecast_shift = (fixed[0] - context[0]) / .25
    revised_band = center(quarter_correction * forecast_shift)

    known_profiles = np.array([row["profile"] for row in previous])
    shape = center(fixed.mean(axis=0))
    profile = np.array([shape[quarters // 16 == band].mean() for band in range(6)])
    scale = np.maximum(10., np.quantile(known_profiles, .85, axis=0) - np.quantile(known_profiles, .15, axis=0))
    similarity = np.mean(np.square((known_profiles - profile) / scale), axis=1)
    weights = recency * np.exp(-.5 * (similarity - similarity.min()))
    shape_bias = np.average(error, axis=0, weights=weights)
    smoothed = np.convolve(np.pad(shape_bias, 2, mode="edge"), [.125, .25, .25, .25, .125], mode="valid")
    # Keep the adjustment below the original price dispersion and leave the daily median unchanged.
    revised_shape = center(np.clip(.4 * smoothed[quarters], -18., 18.))
    audit["band_adjustments"] = [float(value) for value in coefficients]
    return {"band_feedback": shift_shape(fixed, revised_band), "shape_feedback": shift_shape(fixed, revised_shape)}, audit


def make_observation(day, issued, quarters, context, fixed, actual):
    if pd.isna(issued) or not np.array_equal(quarters, SLOTS):
        return None
    curve = center(fixed.mean(axis=0))
    return {"day": day, "issued": issued,
            "shift": ((fixed[0] - context[0]) / .25).tolist(),
            "fixed_error": np.clip(center(actual) - curve, -100., 100.).tolist(),
            "profile": [float(curve[i:i+16].mean()) for i in range(0, 96, 16)]}


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + source_fingerprint().encode() + neighbor_fingerprint().encode()).hexdigest()


def amplify_nearest(context, closest, fixed, shape_feedback, effective, quality):
    if closest is fixed or quality is None:
        return dict.fromkeys(NEAREST_POLICIES, fixed), .25
    correction = (closest[0] - context[0]) / .40
    evidence = min(1., effective / 9.)
    weight = .25 + .45 * evidence * np.exp(-quality.distance / .55)
    return {"nearest_60": context + .60 * correction, "nearest_reliable": context + weight * correction,
            "nearest_with_feedback": shift_shape(closest, shape_feedback[0] - fixed[0])}, float(weight)


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = None
    warmup_hashes = [fingerprint(path) for path in args.warmup]
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != list(args.policies)
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark):
            raise ValueError("Use a frozen development selection and the matched benchmark")
        if (args.start, args.end) == PRIMARY_DATES and selection.get("evaluation_warmup_sha256") != warmup_hashes:
            raise ValueError("Use the warm-up forecast errors frozen for the six-month replay")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    observations = []
    for path in args.warmup:
        observations.extend({**row, "day": pd.Timestamp(row["day"]), "issued": pd.Timestamp(row["issued"])} for row in read_json(path))
    if any(row["day"] >= study.dates[0] for row in observations) or len({row["day"] for row in observations}) != len(observations):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    initial = len(observations)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    shapes = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    fixed_rows = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    needs_nearest = bool(set(NEAREST_POLICIES).intersection(args.policies))
    records, feedback_audit = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        timeline = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        quarters = np.asarray(timeline.hour * 4 + timeline.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarters, context, shapes)
        prices, audit = feedback_paths(day, quarters, context, fixed, observations)
        if needs_nearest:
            closest, nearby = neighbor_paths(day, quarters, context, fixed, shapes, ("nearest_neighbors",))
            quality = match_quality(day, quarters, shapes)
            nearby_weights, weight = amplify_nearest(context, closest["nearest_neighbors"], fixed, prices["shape_feedback"],
                                                      nearby["effective_days"].get("nearest_neighbors", 0.), quality)
            prices.update(nearby_weights)
            audit["nearest_weight"] = weight
            audit["nearest_latest_issue_utc"] = nearby["latest_issue_utc"]
        feedback_audit.append(audit)
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
        opportunities = market_opportunities(study, day, schedule, battery)
        for policy in args.policies:
            started = perf_counter()
            if prices[policy] is fixed:
                records.append({**fixed_rows.loc[label].to_dict(), "date": label, "policy": policy})
                continue
            plan = day_dispatch(study, schedule, battery, costs, hours, prices[policy], stock)
            proposed = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, proposed, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, proposed, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()),
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum())
                                            for m in AUCTIONS}})
        note = make_observation(day, shapes[1].get(day), quarters, context, fixed, schedule["price_eur_mwh"].to_numpy())
        if note is not None:
            observations.append(note)
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "published_feedback": feedback_audit})
    write_json(args.output / "published_feedback.json", [{**row, "day": row["day"].isoformat(), "issued": row["issued"].isoformat()}
               for row in observations[initial:]])
    write_json(args.output / "timing_feedback_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "warmup_sha256": warmup_hashes, "selection": selection, "solver": study.solver[0],
               "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": bounds, "results": metrics, "targets": targets})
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
    parser.add_argument("--policies", nargs="+", choices=POLICIES + NEAREST_POLICIES, default=POLICIES)
    parser.add_argument("--warmup", nargs="+", type=Path, default=())
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
