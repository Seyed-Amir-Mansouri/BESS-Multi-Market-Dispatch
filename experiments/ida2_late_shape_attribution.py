"""Use realized IDA2 prices to separate errors in late price levels and spreads."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END
from experiments.auction_timing_confidence import read_control, score
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_late_shape import centered, design_blocks


POLICIES = ("known_late_shape", "known_late_level", "known_late_prices")


def outcome_paths(stage):
    rows, estimates, _ = stage
    median = estimates[:, 4]
    paths = {policy: median.copy() for policy in POLICIES}
    covered = []
    for loc, _ in design_blocks(rows, estimates).values():
        reported = rows.iloc[loc]
        actual = reported["ida_price"].to_numpy()
        if (not reported["ida_status"].eq("cleared").all() or reported["ida_published_at"].isna().any()
                or not np.isfinite(actual).all()):
            continue
        error = actual - median[loc]
        paths[POLICIES[0]][loc] += centered(error)
        paths[POLICIES[1]][loc] += error.mean()
        paths[POLICIES[2]][loc] = actual
        covered.extend(loc)
    return paths, len(covered)


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    known = read_control(study, args.control_replay)
    cache, coverage = {}, []

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        if day not in cache:
            cache[day] = outcome_paths(stage)
            coverage.append({"date": day.strftime("%Y-%m-%d"), "quarters": cache[day][1]})
        paths, quarters = cache[day]
        if not quarters:
            return {"auction_scenario_policy": auction_paths}

        def scenarios(market, timeline, position, anchor, estimates, volume, original):
            if market == Market.IDA2:
                return paths[policy][None, :]
            return auction_paths(market, timeline, position, anchor, estimates, volume, original)

        return {"auction_scenario_policy": scenarios}

    daily, audit = replay_cases(study, known, POLICIES, options_for_day)
    metrics = score(daily, None)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END], "days": len(study.dates),
               "outcome_probe_uses_unavailable_prices": True, "covered_days": sum(item["quarters"] > 0 for item in coverage),
               "covered_quarters": sum(item["quarters"] for item in coverage), "results": metrics})
    write_json(args.output / "forecasts.json", audit)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "coverage.csv", pd.DataFrame(coverage).to_csv(index=False).encode())
    for policy in POLICIES:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
