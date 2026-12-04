"""Freeze a verified forward-forecast challenger before the reserved delivery window."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from experiments.forecast_calibration_report import collect, summary
from experiments.forward_cash_screen_prepare import PLAN as SCREEN_PLAN, ROOT as SCREEN_ROOT
from experiments.forward_cash_screen_report import collect_screen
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


def sources(include_screen):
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
    if include_screen:
        fixed.extend((SCREEN_PLAN, Path("experiments/forward_cash_screen_prepare.py"), Path("experiments/forward_cash_screen_replay.py"),
                      Path("experiments/forward_cash_screen_report.py"), SCREEN_ROOT / "prepared/manifest.json"))
        for mode in ("auctions", "all_markets"):
            for path in sorted((SCREEN_ROOT / mode).glob("*/daily.csv")):
                fixed.extend((path, path.with_name("manifest.json")))
    return {path.as_posix(): fingerprint(path) for path in fixed}


def registered_rules(include_screen):
    rules = dict(json.loads(PLAN.read_text(encoding="utf-8"))["variants"])
    if include_screen:
        spec = json.loads(SCREEN_PLAN.read_text(encoding="utf-8"))
        rules[spec["variant"]] = spec["rule"]
    return rules


def verify(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    first_gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(pd.Timestamp(WINDOW[0]).date()))
    recorded_at = pd.Timestamp(record["locked_at_utc"])
    if (record["kind"] != "forward_forecast_prospective_candidate" or record["window"] != list(WINDOW)
            or pd.Timestamp(record["first_gate_utc"]) != first_gate
            or recorded_at.tzinfo is None or recorded_at >= first_gate):
        raise ValueError("The candidate must be frozen before the first reserved decision gate")
    include_screen = record.get("include_cash_screen", False)
    if record["sources"] != sources(include_screen):
        raise ValueError("The prospective selection requires its original sources, model and historical results")
    rules = registered_rules(include_screen)
    if record["variant"] not in rules or record["rule"] != rules[record["variant"]]:
        raise ValueError("The selected forward forecast differs from the registered rule")
    return record


def freeze(path, include_screen):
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
        candidates = [control.loc[control.variant.eq("current")], collect_forward(mode, control)]
        if include_screen:
            candidates.append(collect_screen(mode, control))
        comparisons.append(summary(pd.concat(candidates, ignore_index=True)))
    variant, measured = choose(*comparisons)
    columns = ["mode", "export_first", "days", "net_eur", "gain_eur", "worst_decile_gain_eur", "better_months", "worse_months"]
    record = {"kind": "forward_forecast_prospective_candidate", "variant": variant, "rule": registered_rules(include_screen)[variant],
              "control": "current", "window": list(WINDOW), "first_gate_utc": first_gate.tz_convert("UTC").isoformat(),
              "locked_at_utc": now.isoformat(), "include_cash_screen": include_screen,
              "sources": sources(include_screen), "historical": measured[columns].to_dict("records"),
              "promotion_requires": "Prospective net return, consistency and downside checks plus owner approval"}
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, record)
    return verify(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=SELECTION)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--include-cash-screen", action="store_true", help="Review the complete cash-screen replay when choosing a candidate")
    args = parser.parse_args()
    require_local_execution()
    record = verify(args.selection) if args.verify_only else freeze(args.selection, args.include_cash_screen)
    print(f"Verified {record['variant']} selection for {record['window'][0]} to {record['window'][1]}")


if __name__ == "__main__":
    main()
