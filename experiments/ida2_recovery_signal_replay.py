"""Reprice IDA2 order alternatives with earlier observed late-settlement spreads."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_execution_calibration import calibration_history, price_and_depth
from experiments.ida2_fill_balance import PATH_COUNT, code_fingerprint as fill_fingerprint, select_order
from experiments.ida2_recovery_signal import SETTLEMENT, forecasts_for_day, published_context, signed_spreads


ROOT = Market.IDA2
POLICIES = ("longer_history", "earlier_auction_analogs")


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name("ida2_recovery_signal.py"))
    contents = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(contents + fill_fingerprint().encode()).hexdigest()


def market_recovery_stage(stage, medians):
    rows, estimates, (depth, premium, paths) = stage
    predicted = medians.unstack(level=0).reindex(rows["quarter"].to_numpy())
    up = predicted[SETTLEMENT[0]].to_numpy()
    down = predicted[SETTLEMENT[1]].to_numpy()
    # Apply signed spreads to the actual repair cash estimate. These costs
    # score orders that reduce expected charge error and leave settlement unchanged.
    adjusted = np.where(np.isfinite(down), down, premium[0]), np.where(np.isfinite(up), -up, premium[1])
    return rows, estimates, (depth, adjusted, paths)


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "forecast_paths": PATH_COUNT, "charge_recovery_price_estimate": "signed_median",
                "alternatives": "trim_skip_or_move_a_single_leg"}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("Frozen settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    context, panel = published_context(study.market_inputs[0], args.end)
    spread = signed_spreads(panel, study.market_inputs[1])
    estimates = {day: forecasts_for_day(day, spread, context) for day in study.dates}
    history, history_audit = calibration_history(study)
    scenarios = {}
    decisions = []

    def options_for_day(policy, day, _index, stage):
        forecasts = estimates[day]
        if stage[2] is None or forecasts is None or policy not in forecasts[0]:
            return {"auction_scenario_policy": auction_paths}
        predictions, latest, analog_count = forecasts
        rows, quantiles, (depth, _, _) = stage
        anchor, quarter = rows["da_price"].to_numpy(), rows["quarter"].to_numpy()
        if day not in scenarios:
            scenarios[day] = price_and_depth(day, rows["gate"].iat[0], anchor, quantiles, depth, quarter, history, PATH_COUNT)
        paths, release = scenarios[day]
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        revised = market_recovery_stage(stage, pd.Series(predictions[policy][:, 1], index=spread.columns))
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, delivery, position, offered, limits):
            order, audit = select_order(study, delivery, position, battery, revised, paths, offered, limits, True)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "latest_settlement_day": latest,
                              "eligible_analogs": analog_count, **release, **audit})
            return order

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "fill_history": history_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
