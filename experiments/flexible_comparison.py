"""Case F with matched earlier markets, positions and conditional hindsight."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import ROOT
from experiments.balancing_wholesale import load as read_plan, sources as plan_sources
from experiments.flexible_study import OUTPUT as DISPATCH, PLANS, day_sources, sources
from experiments.mfrr_positions import checked
from experiments.phase2_comparison import KEYS, OUTPUT as BASE, evaluate, inputs, ledgers, load, references, summaries


OUTPUT = ROOT / "flexible-comparison-v1"
BRANCHES = {"A": "revised DA", "C": "revised DA + mFRR", "D": "revised DA + Phase 2", "E": "F"}


def prior(root):
    audit = json.loads((root / "audit.json").read_bytes())
    for name, value in audit["inputs"].items():
        if fingerprint(Path(name)) != value:
            raise ValueError(f"{name} changed after the earlier comparison")
    frame = checked(root / "daily.csv", audit["outputs"])
    overlap = frame.loc[frame.common]
    if overlap.date.nunique() != 254:
        raise ValueError("Incomplete comparison calendar")
    return overlap


def paired(rows, baseline):
    """Match disjoint day-ahead choices before taking the best complete price policy."""
    frame = references(rows)
    columns = ["date", *KEYS]
    if not frame.set_index(columns).index.sort_values().equals(baseline.set_index(columns).index.sort_values()):
        raise ValueError("Revised wholesale and original branches must be paired")
    original = baseline[columns + ["net_eur", "conditional_eur"]].rename(
        columns=dict(net_eur="original_net_eur", conditional_eur="original_conditional_eur"))
    result = frame.merge(original, on=columns, validate="one_to_one")
    result["gain_vs_original_branch"] = result.net_eur - result.original_net_eur
    result["revised_only_hindsight"] = result.conditional_eur
    result["conditional_eur"] = np.maximum(result.original_conditional_eur, result.conditional_eur)
    result["conditional_gap_eur"] = result.conditional_eur - result.net_eur
    if (result.conditional_gap_eur < -1e-5).any():
        raise ValueError("Invalid flexible comparison")
    return result


def compare_day(folder, rows, label, plans, prior_rows, plan_refs, refs, ledger):
    wholesale, detail = read_plan(plans, label, plan_refs)
    if not rows.delivery_utc.equals(wholesale.delivery_utc):
        raise ValueError("Revised wholesale delivery calendar changed")
    changed = np.max(np.abs(rows.da_mwh - wholesale.da_mwh)) > 1e-7
    if changed:
        report = load(folder, day_sources(refs, plans, label))
        day = pd.DataFrame(evaluate(label, rows, *ledger, folder, report, wholesale=wholesale))
    else:
        if detail["changed_mwh"] > 1e-5:
            raise ValueError("Excessive aggregate schedule difference for reuse")
        day = prior_rows.copy()
    realized = (rows.da_mwh * rows.price_eur_mwh).sum() + detail["da_change_eur"]
    if (not np.allclose(day.cash_DA, realized, atol=1e-4, rtol=0.)
            or not np.allclose(day.opening_mwh, rows.opening_mwh.iat[0])
            or not np.allclose(day.target_mwh, rows.closing_mwh.iat[0])):
        raise ValueError(f"{label} day-ahead cash or charge mismatch")
    day["revised"] = changed
    day["revised_planning_seconds"] = detail["seconds"]
    day["movement_mwh"] = detail["changed_mwh"]
    return day


def run(output, dispatch_path, plans, earlier):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    started = perf_counter()
    ledger = ledgers()
    frame = inputs()
    baseline = prior(earlier)
    refs, plan_refs = sources(), plan_sources()
    records = []
    used = [Path(__file__), earlier / "audit.json"]
    for label, day in baseline.groupby("date"):
        rows = frame.loc[frame.date.eq(label)].reset_index(drop=True)
        folder = dispatch_path / label
        result = compare_day(folder, rows, label, plans, day, plan_refs, refs, ledger)
        used.append(plans / (label + ".json"))
        if result.revised.iat[0]:
            used.append(folder / "audit.json")
        records.append(result)
    daily = paired(pd.concat(records, ignore_index=True), baseline)
    summary = summaries(daily)
    summary = summary.loc[summary.cohort.eq("overlap")].copy()
    for table in (daily, summary):
        table["case"] = table.case.map(BRANCHES)
    audit = dict(inputs={str(p): fingerprint(p) for p in used}, outputs={})
    output.mkdir(parents=True)
    for name, frame in (("daily", daily), ("comparison", summary)):
        path = output / f"{name}.csv"
        frame.to_csv(path, index=False)
        audit["outputs"][path.name] = fingerprint(path)
    audit["seconds"] = perf_counter() - started
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(daily)} cases over {len(records)} renewed or reused days in {audit['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--plans", type=Path, default=PLANS)
    parser.add_argument("--dispatch", type=Path, default=DISPATCH)
    parser.add_argument("--earlier", type=Path, default=BASE)
    args = parser.parse_args()
    run(args.output, args.dispatch, args.plans, args.earlier)
