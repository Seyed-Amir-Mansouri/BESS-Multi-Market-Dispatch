"""Verify the comparison and separate conservative access from hypothetical print fills."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments import multistage_archive as evidence
from experiments import multistage_event_bounds as bounds
from experiments import multistage_event_replay as runner
from experiments import multistage_events as events

PHYSICAL = ["da_mwh", "ida1_mwh", "ida2_mwh", "ida3_mwh", "continuous_mwh", "cap_up_mw_quarters",
            "cap_down_mw_quarters", "activated_mwh", "manual_mwh", "recovery_mwh"]
FIELDS = runner.CASH+PHYSICAL+["net_eur"]
LOCK = Path("docs/multistage-event-receipts.json")


def sources():
    return {str(p.as_posix()): fingerprint(p) for p in (events.MANIFEST,
            Path("docs/multistage-event-design.md"), events.DIR/"audit.json",
            bounds.OUT/"audit.json", runner.OUT/"audit.json")}


def check(root, replicate):
    if not replicate and json.loads(LOCK.read_bytes()) != sources():
        raise ValueError("Unrecognised study receipt")
    _, _, ref, _, rolling, _, labels = bounds.checked(root)
    notes = json.loads((runner.OUT/"audit.json").read_bytes())
    proof = json.loads((bounds.OUT/"audit.json").read_bytes())
    if (notes["script"] != fingerprint(Path(runner.__file__))
            or notes["orders"] != fingerprint(Path(runner.flow.__file__))
            or proof["script"] != fingerprint(Path(bounds.__file__))
            or not notes["data"] == proof["data"] == fingerprint(events.DIR/"audit.json")):
        raise ValueError("Source or input change")
    if set(notes["outputs"]) != {"daily.csv", *(d+".npz" for d in labels)}:
        raise ValueError("Missing daily schedules")
    for name, digest in notes["outputs"].items():
        evidence.verified(runner.OUT/name, digest)
    rows = pd.read_csv(runner.OUT/"daily.csv")
    df = pd.read_csv(evidence.verified(bounds.OUT/"bounds.csv", proof["bounds"]))
    if (list(zip(rows.date, rows.branch, rows.scenario, rows.case))
            != list(product(labels, runner.POLICIES, runner.TESTS, bounds.CASES))
            or list(zip(df.date, df.case)) != list(product(labels, bounds.CASES))):
        raise ValueError("Unmatched cases")
    if (not np.isfinite(rows[FIELDS]).all().all() or rows.terminal_error.isna().any()
            or rows.terminal_error.abs().max() > 1e-6 or rows.post_da_seconds.min() <= 0):
        raise ValueError("Unverified meter")
    evidence.close(rows[runner.CASH].sum(axis=1), rows.net_eur, .01)
    control = rolling[(rolling.scenario == "base") & rolling.date.isin(labels)]
    feasible = pd.concat([ref.loc[labels].net_eur, control.groupby("date").net_eur.max()], axis=1).max(axis=1)
    evidence.close(df.core_lower_eur, df.date.map(feasible), .01)
    return rows, df, notes


def match(rows, df):
    """Expand daily lower witnesses by nested permissions, never combine separate markets."""
    base = rows[rows.scenario.eq("base")]
    table = []
    for case, flags in bounds.CASES.items():
        subset = [k for k, pair in bounds.CASES.items() if all(not x or y for x, y in zip(pair, flags))]
        superset = [k for k, pair in bounds.CASES.items() if all(not y or x for x, y in zip(pair, flags))]
        core = df[df.case.eq(case)].set_index("date").core_lower_eur
        accepted = base[base.case.isin(subset)].groupby("date").net_eur.max()
        lower = pd.concat([core, accepted], axis=1).max(axis=1)
        upper = df[df.case.isin(superset)].groupby("date").outer_eur.min()
        if (not lower.index.equals(upper.index) or not np.isfinite(upper).all()
                or (lower > upper+.01).any()):
            raise ValueError("Reference different from feasible domain")
        table.append(pd.DataFrame(dict(case=case, lower_eur=lower, upper_eur=np.maximum(lower, upper))))
    return pd.concat(table).reset_index()


def summarize(rows, matched):
    monthly, scores = [], []
    for (branch, scenario), group in rows.groupby(["branch", "scenario"]):
        control = group[group.case.eq("core")].set_index("date").net_eur
        common = rows[rows.branch.eq("protected-C") & rows.scenario.eq(scenario)]
        for panel in ("auction", "prints"):
            for name, (first, active) in bounds.CASES.items():
                actual = name if panel == "prints" or not active else ("IDA1" if first else "core")
                x = group[group.case.eq(actual)].set_index("date")
                other = common[common.case.eq(actual)].set_index("date").net_eur
                key = dict(panel=panel, branch=branch, scenario=scenario, case=name)
                change = x.net_eur-control
                delta = x.net_eur-other
                net = x.net_eur.sum()
                tail = int(np.ceil(len(x)/10))
                delay = x.post_da_seconds+x.archived_da_seconds
                outages = x[["ida1_status", "ida2_status", "ida3_status"]].isin(["invalid, held", "expired"])
                row = dict(**key, days=len(x), first=x.index.min(), last=x.index.max(), **x[FIELDS].sum().to_dict(),
                           change_eur=change.sum(), change_pct=100.*change.sum()/control.sum(),
                           vs_projected_c_eur=delta.sum(), vs_projected_c_pct=100.*delta.sum()/other.sum(),
                           worst_date=x.net_eur.idxmin(), worst_eur=x.net_eur.min(), tail_eur=x.net_eur.nsmallest(tail).mean(),
                           positive_days=int(change.gt(.005).sum()), loss_days=int(change.lt(-.005).sum()),
                           best_delta=change.max(), worst_delta=change.min(), capacity_eligible=x.eligible.sum(),
                           ida1_sent=x.ida1_order_mwh.gt(0.).sum(), ida1_filled=x.ida1_mwh.gt(0.).sum(),
                           continuous_sent=x.continuous_order_mwh.gt(0.).sum(),
                           continuous_filled=x.continuous_mwh.gt(0.).sum(),
                           submitted_mwh=x.continuous_order_mwh.sum(), max_terminal_error=x.terminal_error.max(),
                           holds=x.batch_holds.sum()+outages.sum().sum()+x.repair_fallbacks.sum()
                           +x.capacity_choice.isin(["invalid, held", "deadline"]).sum(),
                           p95_seconds=delay.quantile(.95), post_da_seconds=x.post_da_seconds.sum(),
                           archived_da_seconds=x.archived_da_seconds.sum(), max_batch_seconds=x.batch_seconds.max())
                if scenario == "base":
                    lower, upper = matched.loc[matched.case.eq(actual), ["lower_eur", "upper_eur"]].sum()
                    row.update(lower_eur=lower, upper_eur=upper, gap_low_eur=lower-net, gap_high_eur=upper-net,
                               capture_low_pct=100.*net/upper, capture_high_pct=100.*net/lower)
                scores.append(row)
                for month, m in x.groupby(x.index.str[:7]):
                    monthly.append(dict(**key, month=month, days=len(m), net_eur=m.net_eur.sum(),
                                        change_eur=change.loc[m.index].sum(), vs_projected_c_eur=delta.loc[m.index].sum()))
    return pd.DataFrame(scores), pd.DataFrame(monthly)


def report(root, target=None, replicate=False):
    data, proof, audit = check(root, replicate)
    matched = match(data, proof)
    summary, months = summarize(data, matched)
    coverage = pd.read_csv(events.DIR/"coverage.csv")
    daily = data[["date", "branch", "scenario", "case", *FIELDS, "eligible", "ida1_status", "continuous_order_mwh"]]
    result = dict(coverage=coverage, bounds=matched, daily=daily, totals=summary, monthly=months)
    for name, table in result.items():
        file = f"multistage-event-{name}.csv"
        if target:
            table.to_csv(target/file, index=False, float_format="%.12g", mode="x")
        else:
            pinned = pd.read_csv(Path("docs")/file)
            omit = [c for c in table if replicate and (c.endswith("seconds") or c in
                    {"upper_eur", "gap_high_eur", "capture_low_pct"})]
            pd.testing.assert_frame_equal(pinned.drop(columns=omit), table.drop(columns=omit),
                                          check_dtype=False, atol=1e-5, rtol=1e-9)
    print(len(data), "verified rows,", round(audit["elapsed"], 2), "seconds")
    print(summary.query("scenario == 'base' and panel == 'prints'")[
        ["branch", "case", "net_eur", "change_eur", "tail_eur", "capacity_eligible",
         "ida1_mwh", "continuous_mwh", "continuous_cash", "holds"]].round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", type=Path)
    parser.add_argument("--replicate", action="store_true")
    args = parser.parse_args()
    report(args.archive.resolve(), args.target, args.replicate)
