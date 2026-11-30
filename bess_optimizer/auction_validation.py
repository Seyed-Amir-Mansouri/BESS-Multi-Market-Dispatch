"""Run the preregistered, prospective comparison of the adaptive auction policy."""

import argparse
import json
import subprocess
from datetime import datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_history import report_times
from .auction_holdout import fingerprint, read_json, run as run_holdout, study_command
from .forecast import FUNDAMENTALS
from .market import MADRID, Market
from .market_inputs import read_market_inputs
from .omie import atomic_write


ARCHIVES = {"auctions": "omie", "esios": "esios", "gas": "mibgas"}
INPUT_KEYS = {"auctions": ["delivery_date", "market", "period"], "esios": ["delivery_utc"], "gas": ["gas_delivery_date"]}
ASSET_FIELDS = ("battery", "costs", "auction_assumptions")
TAIL = "worst_10pct_inventory_adjusted_eur"


def policy_fingerprint():
    """Pin the replay code without including this wrapper or settlement-statement tooling."""
    digest = sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        if path.name not in {Path(__file__).name, "reconcile_settlement.py"}:
            digest.update(path.name.encode() + b"\0" + path.read_text(encoding="utf-8").encode() + b"\0")
    return digest.hexdigest()


def validation_dates(plan, today, *, dry_run):
    first, last = map(pd.Timestamp, plan["dry_run_dates" if dry_run else "dates"])
    if not dry_run:
        months = pd.period_range(first, last, freq="M")
        first_unseen = pd.Timestamp(plan["earlier_evaluation_end"]) + pd.offsets.MonthBegin(1)
        if len(months) != 3 or first != first_unseen or last != months[-1].end_time.normalize():
            raise ValueError("The prospective study needs the first three full months after the earlier evaluations")
        if today <= last.date():
            raise ValueError(f"Wait for the delivery window through {last:%Y-%m-%d} and for all market files to be complete")
    return pd.date_range(first, last)


def write_json(path, document):
    atomic_write(path, (json.dumps(document, indent=2, allow_nan=False) + "\n").encode())


def append_archives(history, extension, output):
    paths = {}
    for key, older in history.items():
        left, right = pd.read_csv(older), pd.read_csv(extension[key])
        if set(left.columns) != set(right.columns) or right.empty:
            raise ValueError(f"Supply a nonempty {key} extension with the original columns")
        if key == "esios":
            for frame in (left, right):
                frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
        combined = pd.concat([left, right], ignore_index=True)
        if combined.duplicated(INPUT_KEYS[key]).any():
            raise ValueError(f"The {key} extension must not overlap or duplicate archived periods")
        path = output / older.name
        atomic_write(path, combined.sort_values(INPUT_KEYS[key]).to_csv(index=False).encode())
        paths[key] = path
    return paths


def check_coverage(paths, dates):
    (auctions, esios, _), _ = read_market_inputs(**paths)
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    results = auctions.groupby(["delivery_date", "market"])
    fundamentals = esios.set_index("delivery_utc")
    unverified_issues = {market.value: [] for market in Market}
    for day in dates:
        label = day.strftime("%Y-%m-%d")
        for market in Market:
            if (label, market.value) not in results.groups:
                raise ValueError(f"{label} {market}: missing auction archive")
            rows = results.get_group((label, market.value)).sort_values("delivery_utc")
            periods = pd.DatetimeIndex(market.eligible_periods(day.date()).values())
            allowed = ("cleared",) if market == Market.DAY_AHEAD else ("cleared", "cancelled")
            if (not pd.DatetimeIndex(rows["delivery_utc"]).equals(periods) or not rows["duration_minutes"].eq(15).all()
                    or not rows["status"].isin(allowed).all()):
                raise ValueError(f"{label} {market}: incomplete quarter-hour results")
            cleared = rows.loc[rows["status"].eq("cleared")]
            if not np.isfinite(cleared[["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]]).all().all():
                raise ValueError(f"{label} {market}: cleared products need prices and volumes")
            if not report_times(cleared["volume_report_issued_at"]).ge(market.auction_gate(day.date())).all():
                unverified_issues[market.value].append(label)
        day_periods = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        if (not np.isfinite(fundamentals[list(FUNDAMENTALS)].reindex(day_periods.floor("h").unique())).all().all()
                or not np.isfinite(fundamentals[["imbalance_up", "imbalance_down"]].reindex(day_periods)).all().all()):
            raise ValueError(f"{label}: incomplete ESIOS forecasts or imbalance settlement prices")
    return unverified_issues


def decision(report, plan, dates, *, dry_run):
    labels = dates.strftime("%Y-%m-%d")
    if (report["dates"] != [labels[0], labels[-1]] or report["days"] != len(labels)
            or report["markets"] != list(Market) or report["submission_audit"] != "partial_fill_extrema"):
        raise ValueError("The audited replay must cover the full specified window and four markets")
    control, candidate = (report["results"][name] for name in ("current", plan["candidate"]))
    monthly = candidate["monthly_gain_eur"]
    if sorted(monthly) != sorted(dates.strftime("%Y-%m").unique()):
        raise ValueError("The replay must report a gain for each specified month")
    reference = control["net_profit_eur"]
    gain = candidate["net_profit_eur"] - reference
    fraction = gain / reference if reference > 0 else None
    improved = sum(value > 0 for value in monthly.values())
    tail_change = candidate[TAIL] - control[TAIL]
    targets = plan["targets"]
    checks = {
        "net_profit": fraction is not None and fraction >= targets["min_profit_gain_fraction"],
        "monthly_consistency": improved >= targets["min_positive_months"],
        "worst_days": tail_change >= targets["min_worst_day_average_change_eur"],
    }
    return {"status": "dry_run" if dry_run else "passed" if all(checks.values()) else "failed", "checks": checks,
            "dates": report["dates"], "days": report["days"], "positive_months": improved, "net_gain_eur": gain,
            "gain_fraction": fraction, "worst_day_average_change_eur": tail_change,
            "perfect_foresight_eur": report["perfect_foresight_eur"], "current": control, "candidate": candidate,
            "limitations": plan["limitations"]}


def run(args):
    plan = read_json(args.plan)
    dates = validation_dates(plan, datetime.now(MADRID).date(), dry_run=args.dry_run)
    first, last = dates[0].strftime("%Y-%m-%d"), dates[-1].strftime("%Y-%m-%d")
    if policy_fingerprint() != plan["policy_sha256"]:
        raise ValueError("The replay code differs from the preregistered policy")
    history = {key: args.history / f"{name}_combined.csv" for key, name in ARCHIVES.items()}
    if {key: fingerprint(path) for key, path in history.items()} != plan["history_sha256"]:
        raise ValueError("Use the original late-November market archives")
    extension = {}
    if not args.dry_run:
        if args.extension is None:
            raise ValueError("Provide the downloaded market extension for the prospective run")
        extension = {key: args.extension / f"{name}_{plan['extension_start']}_{last}.csv" for key, name in ARCHIVES.items()}
    output = args.output.resolve()
    manifest = {"protocol": plan, "dates": [first, last], "dry_run": args.dry_run,
                "extension_sha256": {key: fingerprint(path) for key, path in extension.items()},
                "versions": {name: version(name) for name in ("pandas", "numpy", "lightgbm", "pyomo", "gurobipy")}}
    stamp = output / "validation_manifest.json"
    if stamp.exists() and read_json(stamp) != manifest:
        raise ValueError("Choose a separate output directory for different validation inputs or settings")
    paths = append_archives(history, extension, output / "inputs") if extension else history
    unverified_issues = check_coverage(paths, dates)
    write_json(stamp, manifest)

    baseline, control, benchmark = (output / key for key in ("day_ahead", "control", "benchmark"))
    settings = plan["control_settings"]
    asset = output / "asset.json"
    write_json(asset, {key: settings[key] for key in ASSET_FIELDS})
    shared = {**paths, "solver": plan["solver"]}
    forecast_args = {key.replace("_", "-"): settings[key] for key in
                     ("train_end", "calibration_end", "forecast_mode", "risk_weight", "scenarios")}
    if not (baseline / "run.json").is_file():
        subprocess.run(study_command(None, {**shared, **forecast_args, "test-start": first, "test-end": last,
                                             "asset-config": asset, "allow-hourly-training": [], "output": baseline},
                                     module="backtest"), check=True)
    shared = {**shared, "baseline": baseline, "include-ida1": []}
    if not (control / "replay.json").is_file():
        subprocess.run(study_command(None, {**shared, "replay-window": [first, last], "strategies": "fixed_target",
                                             "output": control}, module="overnight_target_study"), check=True)
    reference = read_json(control / "replay.json")
    if (reference["control_settings"] != settings or reference["overnight_bounds_mwh"] != plan["overnight_bounds_mwh"]
            or reference["dates"] != dates.strftime("%Y-%m-%d").tolist()):
        raise ValueError("The control differs from the preregistered settings or dates")
    if not (benchmark / "benchmark.json").is_file():
        options = {**shared, "replay-control": control, "benchmark": [first, last], "output": benchmark,
                   "block-days": plan["benchmark"]["block_days"], "time-limit": plan["benchmark"]["time_limit_seconds"]}
        subprocess.run(study_command(None, options, module="overnight_target_study"), check=True)
    bound_settings = read_json(benchmark / "benchmark.json")
    if any(bound_settings[key] != value for key, value in plan["benchmark"].items()):
        raise ValueError("The linked benchmark differs from the preregistered settings")

    holdout_plan = output / "holdout_plan.json"
    label = "historical-dry-run" if args.dry_run else "prospective-validation"
    write_json(holdout_plan, {"source": {key: str(path.resolve()) for key, path in {**paths, "baseline": baseline}.items()},
                             "solver": plan["solver"], "windows": {label: {"control": str(control), "benchmark": str(benchmark)}}})
    holdout = output / "holdout"
    run_holdout(holdout_plan, holdout, 1, day_ahead_refit=True, adaptive_errors=True, design_end=plan["design_end"])
    report = read_json(holdout / label / "auction_learning_comparison.json")
    result = decision(report, plan, dates, dry_run=args.dry_run)
    result["unverified_auction_issue_dates"] = unverified_issues
    write_json(output / "validation.json", result)
    print(f"Validation {result['status']} for {first} through {last}. See {output / 'validation.json'}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=Path("docs/four-auction-prospective-validation.json"))
    parser.add_argument("--history", type=Path, required=True, help="Folder with the frozen three combined archives through November 29")
    parser.add_argument("--extension", type=Path, help="Folder with downloads from November 30 through the end of the validation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verify the workflow on the earlier six dates without deciding acceptance")
    args = parser.parse_args()
    if args.dry_run and args.extension:
        parser.error("The historical dry run uses only the frozen archives")
    run(args)


if __name__ == "__main__":
    main()
