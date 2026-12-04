"""Freeze a verified forward-forecast challenger before the reserved delivery window."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from experiments.forecast_calibration_report import collect, summary
from experiments.forward_horizon_prepare import CALIBRATION_DIR, PLAN, ROOT, require_local_execution
from experiments.forward_horizon_report import collect_forward, historical_passes


WINDOW = ("2027-03-01", "2027-05-31")
SELECTION = Path("runs/forward_horizon_study/prospective_selection.json")


def choose(annual, combined):
    result = pd.concat([annual, combined], ignore_index=True)
    eligible = historical_passes(result)
    if not eligible:
        raise ValueError("Every challenger failed at least one historical net-profit or downside check")
    summer_gain = combined.loc[combined.variant.isin(eligible)].groupby("variant").gain_eur.min()
    label = summer_gain.sort_index().idxmax()
    return label, result.loc[result.variant.eq(label)]


def sources():
    fixed = [PLAN, Path("docs/pilot-validation-plan.md"),
             Path("experiments/forecast_calibration_prepare.py"), Path("experiments/forecast_coordination_study.py"),
             Path("experiments/linked_afrr_pilot.py"), Path("experiments/recovery_budget_study.py"),
             Path("experiments/forward_horizon_prepare.py"), Path("experiments/forward_horizon_replay.py"),
             Path("experiments/forward_horizon_report.py"), Path(__file__),
             CALIBRATION_DIR / "manifest.json", CALIBRATION_DIR / "audit.json", CALIBRATION_DIR / "settings.json",
             ROOT / "prepared/manifest.json"]
    fixed.extend(path for path in sorted(Path("bess_optimizer").glob("*.py")) if path.name != "reconcile_settlement.py")
    for mode in ("auctions", "all_markets"):
        for path in sorted((ROOT / mode).glob("*/daily.csv")):
            fixed.extend((path, path.with_name("manifest.json")))
    return {path.as_posix(): fingerprint(path) for path in fixed}


def verify(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    first_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(pd.Timestamp(WINDOW[0]).date()))
    recorded_at = pd.Timestamp(record["locked_at_utc"])
    if (record["kind"] != "forward_forecast_prospective_candidate" or record["window"] != list(WINDOW)
            or pd.Timestamp(record["first_gate_utc"]) != first_gate
            or recorded_at.tzinfo is None or recorded_at >= first_gate):
        raise ValueError("The candidate must be frozen before the first reserved decision gate")
    if record["sources"] != sources():
        raise ValueError("The prospective selection requires its original sources, model and historical results")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    if record["variant"] not in plan["variants"] or record["rule"] != plan["variants"][record["variant"]]:
        raise ValueError("The selected forward forecast differs from the registered rule")
    return record


def freeze(path):
    if path.exists():
        return verify(path)
    first_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(pd.Timestamp(WINDOW[0]).date()))
    now = pd.Timestamp.now(tz="UTC")
    if now >= first_gate:
        raise ValueError("The first reserved decision gate has passed. Reserve a fresh window before freezing a candidate")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    comparisons = []
    for mode, window in (("auctions", "annual_dates"), ("all_markets", "joint_validation_dates")):
        control = collect(mode, *plan[window])
        candidate = collect_forward(mode, control)
        comparisons.append(summary(pd.concat([control.loc[control.variant.eq("current")], candidate], ignore_index=True)))
    variant, measured = choose(*comparisons)
    columns = ["mode", "export_first", "days", "net_eur", "gain_eur", "worst_decile_gain_eur", "better_months", "worse_months"]
    record = {"kind": "forward_forecast_prospective_candidate", "variant": variant, "rule": plan["variants"][variant],
              "control": "current", "window": list(WINDOW), "first_gate_utc": first_gate.tz_convert("UTC").isoformat(),
              "locked_at_utc": now.isoformat(), "sources": sources(), "historical": measured[columns].to_dict("records"),
              "promotion_requires": "Prospective net return, consistency and downside checks plus owner approval"}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return verify(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    require_local_execution()
    record = verify(args.selection) if args.verify_only else freeze(args.selection)
    print(f"Verified {record['variant']} selection for {record['window'][0]} to {record['window'][1]}")


if __name__ == "__main__":
    main()
