"""Increase the day-ahead downside penalty when similar-day support is weak."""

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
from bess_optimizer.dispatch import solve_dispatch
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import match_quality, read_control, score, target_checks
from experiments.auction_timing_error_boost import amplify_nearest, code_fingerprint as feedback_fingerprint
from experiments.auction_timing_feedback import feedback_paths, make_observation
from experiments.auction_timing_neighborhood import neighbor_paths


POLICY = "low_confidence_risk"
FALLBACK = "reliable_error"


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + feedback_fingerprint().encode()).hexdigest()


def cautious_weight(weight):
    support = float(np.clip((weight - .25) / .45, 0., 1.))
    return .08 + .24 * (1. - support)**2


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = read_json(args.selection)
    cutoff = selection["match_weight_cutoff"]
    warmup_hashes = [fingerprint(path) for path in args.warmup]
    if (selection["code_sha256"] != code_fingerprint() or selection["policy"] != POLICY
            or selection["development_dates"][-1] != DESIGN_END or (args.start > DESIGN_END and not args.benchmark)):
        raise ValueError("Use the frozen decision rule and its linked benchmark")
    if (args.start, args.end) == PRIMARY_DATES and selection["evaluation_warmup_sha256"] != warmup_hashes:
        raise ValueError("Use the warm-up forecast errors frozen for the six-month replay")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    report_path = args.fallback_replay / "timing_error_boost_comparison.json"
    if args.end <= DESIGN_END and not report_path.is_file():
        report_path = args.fallback_replay / "timing_feedback_comparison.json"
    fallback_report = read_json(report_path)
    if (fallback_report["dates"] != [args.start, args.end] or fallback_report["submission_audit"] != "partial_fill_extrema"
            or fallback_report["control_daily_sha256"] != fingerprint(args.control_replay / "daily.csv")
            or any(fallback_report[key] != value for key, value in study.contract.items())):
        raise ValueError("The fallback rule must use the same auctions, data and battery as the current control")
    fallback = pd.read_csv(args.fallback_replay / "daily.csv")
    fallback = fallback.loc[fallback["policy"].eq(FALLBACK)].set_index("date").sort_index()
    if fallback.index.tolist() != study.dates.strftime("%Y-%m-%d").tolist():
        raise ValueError("The fallback rule must cover every delivery date")
    fields = ["opening_soc_mwh", "closing_soc_mwh"]
    np.testing.assert_allclose(fallback[fields], study.control.loc[study.dates, fields], atol=1e-6, rtol=0.)
    observations = []
    for path in args.warmup:
        observations.extend({**row, "day": pd.Timestamp(row["day"]), "issued": pd.Timestamp(row["issued"])} for row in read_json(path))
    if any(row["day"] >= study.dates[0] for row in observations) or len({row["day"] for row in observations}) != len(observations):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    initial = len(observations)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    shapes = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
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
        closest, nearby = neighbor_paths(day, quarters, context, fixed, shapes, ("nearest_neighbors",))
        quality = match_quality(day, quarters, shapes)
        prices, weight = amplify_nearest(context, closest["nearest_neighbors"], fixed, prices["shape_feedback"],
                                         nearby["effective_days"].get("nearest_neighbors", 0.), quality)
        audit["nearest_weight"] = weight
        audit["nearest_latest_issue_utc"] = nearby["latest_issue_utc"]
        needs_guard = weight < cutoff
        audit["uses_risk_guard"] = needs_guard
        audit["risk_weight"] = cautious_weight(weight) if needs_guard else study.settings["risk_weight"]
        feedback_audit.append(audit)
        if needs_guard:
            started = perf_counter()
            stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
            opportunities = market_opportunities(study, day, schedule, battery)
            plan = solve_dispatch(prices["reliable_error"], hours, battery, costs, study.solver,
                                  risk_weight=audit["risk_weight"], risk_reference=stock)
            proposed = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, proposed, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, proposed, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": POLICY, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()), **execution,
                            **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum()) for m in AUCTIONS}})
        else:
            records.append({**fallback.loc[label].to_dict(), "date": label, "policy": POLICY})
        note = make_observation(day, shapes[1].get(day), quarters, context, fixed, schedule["price_eur_mwh"].to_numpy())
        if note is not None:
            observations.append(note)
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {POLICY: target_checks(metrics[POLICY])} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "published_feedback": feedback_audit})
    write_json(args.output / "published_feedback.json", [{**row, "day": row["day"].isoformat(), "issued": row["issued"].isoformat()}
               for row in observations[initial:]])
    write_json(args.output / "timing_risk_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "fallback_daily_sha256": fingerprint(args.fallback_replay / "daily.csv"),
               "warmup_sha256": warmup_hashes, "selection": selection, "solver": study.solver[0],
               "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": bounds, "results": metrics, "targets": targets})
    row = metrics[POLICY]
    print(f"{POLICY}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "fallback-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--warmup", nargs="+", type=Path, default=())
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
