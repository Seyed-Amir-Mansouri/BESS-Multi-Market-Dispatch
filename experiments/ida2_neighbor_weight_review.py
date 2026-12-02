"""Calibrate the one-hour trade-price adjustment used for IDA2 sizing."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_confidence import read_control, score
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_curve_replay import replay_cases
from experiments.ida2_market_prints import earlier_prints, price_change, print_hooks


REFERENCE, CALIBRATED, RESTORE, BOTH = POLICIES = "print_neighbors", "calibrated_print_levels", "restore_uncovered_paths", "both_changes"
MIN_TRAINING_DAYS = 8
LOOKBACK_DAYS = 45
LATE_QUARTER = 80
MAX_SCALE = 1.5


def stage_signal(stage, known):
    rows, quantiles, _ = stage
    timeline, prices, depths, seen = known
    positions = timeline.get_indexer(rows.index)
    if (positions < 0).any():
        raise ValueError("Every IDA2 forecast quarter must match the standalone signal")
    index = np.flatnonzero(np.isin(positions, seen))
    return price_change(quantiles[:, 4], prices[positions], depths[positions], index, smooth=True)


def training_material(study, prints):
    material = []
    for day, by_window in prints.items():
        if "short" not in by_window:
            continue
        stage = study.stages[Market.IDA2][day]
        if stage[2] is None:
            continue
        rows, estimates, _ = stage
        shift = stage_signal(stage, by_window["short"])
        target = rows["ida_price"].to_numpy() - estimates[:, 4]
        eligible = rows["ida_status"].eq("cleared").to_numpy() & np.isfinite(target) & (np.abs(shift) >= .05)
        label = rows["ida_published_at"].max() if rows["ida_published_at"].notna().all() else pd.NaT
        if pd.isna(label) or not eligible.any():
            continue
        material.append(pd.DataFrame({"day": day, "published": label, "late": rows["quarter"].to_numpy()[eligible] >= LATE_QUARTER,
                                      "shift": shift[eligible], "error": target[eligible]}))
    if not material:
        raise ValueError("The archived trade signal needs confirmed IDA2 labels")
    return pd.concat(material, ignore_index=True)


def learned_scale(rows, day, gate):
    usable = rows.loc[rows["day"].ge(day - pd.Timedelta(days=LOOKBACK_DAYS)) & rows["day"].lt(day) & rows["published"].lt(gate)]
    result = {}
    for block in (False, True):
        history = usable.loc[usable["late"].eq(block)]
        count = history["day"].nunique()
        if count < MIN_TRAINING_DAYS:
            result[block] = (1., int(count), None)
            continue
        unit = np.abs(history["shift"])
        weights = unit / history["day"].map(history.assign(weight=unit).groupby("day")["weight"].sum())
        ratio = (history["error"] / history["shift"]).clip(0., MAX_SCALE).sort_values(kind="stable")
        fraction = weights.loc[ratio.index].cumsum().to_numpy() / weights.sum()
        scale = np.interp(.5, fraction, ratio.to_numpy())
        result[block] = (float(scale), int(count), history["published"].max().isoformat())
    return result


def hooks(policy, study, day, stage, prints, scales):
    if policy == REFERENCE:
        return print_hooks(REFERENCE, study, day, prints)
    signal = prints.get(day, {}).get("short")
    if signal is None or stage[2] is None:
        return {"auction_scenario_policy": auction_paths}
    shift = stage_signal(stage, signal)
    covered = shift != 0.
    if policy in (CALIBRATED, BOTH):
        late = stage[0]["quarter"].to_numpy() >= LATE_QUARTER
        shift = shift * np.where(late, scales[True][0], scales[False][0])

    def paths(market, timeline, position, anchor, estimates, volume, issued):
        normal = auction_paths(market, timeline, position, anchor, estimates, volume, issued)
        if market != Market.IDA2:
            return normal
        median = estimates[:, 4]
        updated = median + shift + .25 * (issued - median) * (shift != 0.)
        return np.where(covered, updated, normal) if policy in (RESTORE, BOTH) else updated

    return {"auction_scenario_policy": paths}


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    known = read_control(study, args.control_replay)
    prints, print_audit = earlier_prints(study, args.print_archives)
    labels = training_material(study, prints)
    decisions = []

    def options(policy, day, _i, stage):
        gate = pd.Timestamp(Market.IDA2.auction_gate(day.date())).tz_convert("UTC")
        scales = learned_scale(labels, day, gate)
        row = {"date": day.date().isoformat(), "policy": policy, "has_prints": "short" in prints.get(day, {})}
        for block, name in ((False, "early"), (True, "late")):
            row[f"{name}_scale"], row[f"{name}_training_days"], row[f"{name}_last_publication"] = scales[block]
        decisions.append(row)
        return hooks(policy, study, day, stage, prints, scales)

    daily, audit = replay_cases(study, known, POLICIES, options)
    metrics = score(daily, None)
    write_json(args.output / "summary.json", {**study.contract, "dates": list(DEVELOPMENT), "policies": list(POLICIES),
               "print_archives_sha256": [fingerprint(path) for path in args.print_archives], "minimum_training_days": MIN_TRAINING_DAYS,
               "lookback_days": LOOKBACK_DAYS, "maximum_scale": MAX_SCALE, "late_quarter": LATE_QUARTER, "results": metrics,
               "forecast_audit": {**audit, "intraday_prints": print_audit}, "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv")})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in POLICIES:
        print(f"{policy}: {metrics[policy]['gain_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
