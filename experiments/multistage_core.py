"""Consolidate exact core comparisons without selecting on earlier or later outcomes."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments import multistage_archive as evidence
from experiments import multistage_results as report
from experiments import multistage_rolling as rolling

MONEY = [*evidence.CASH, "net_eur"]
FIELDS = [*MONEY, *report.PHYSICAL]
CORE = {"coord-original", *rolling.CASES}


def checked_frame(folder, audit, dates):
    if audit["days"] != dates or set(audit["outputs"]) != {"daily.csv", *(d+".npz" for d in dates)}:
        raise ValueError("Incomplete witness set")
    for item, digest in audit["outputs"].items():
        evidence.verified(folder/item, digest)
    frame = pd.read_csv(folder/"daily.csv")
    if frame.duplicated(["branch", "scenario", "date"]).any():
        raise ValueError("Duplicate daily decisions")
    if (frame.terminal_error.gt(1.e-6).any() or frame.terminal_error.isna().any()
            or frame.tail_eur.lt(-500.01).any() or frame.tail_eur.isna().any()):
        raise ValueError("Endpoint or wholesale risk violation")
    for row in frame[["latest_history", "date"]].drop_duplicates().itertuples():
        if date.fromisoformat(row.latest_history) > date.fromisoformat(row.date)-timedelta(days=7):
            raise ValueError("Historical publication assumption violated")
    return frame


def joined(study, days, registration, *, replicate=False):
    """Bind the independently verified design receipts to the frozen rolling replay."""
    if not replicate:
        for name, digest in registration["design_sha256"].items():
            evidence.verified(study/name, digest)
    initial = [d for d in days if days[d] == "design"]
    later = [d for d in days if days[d] == "rolling"]
    original = pd.read_csv(study/"selector-design-controls.csv").assign(branch="selector")
    original["replay_seconds"] = original.end_to_end_seconds
    frames = [original]
    for name in ("linked-design-v1", "refined-design-v1", "rolling-v1"):
        directory = study/name
        audit = json.loads((directory/"audit.json").read_bytes())
        if audit["study"] != registration["study"]:
            raise ValueError("Mismatched study")
        if name == "rolling-v1":
            if audit["split"] != "rolling" or audit["lock"] != registration:
                raise ValueError("Unregistered later data")
            frames.append(checked_frame(directory, audit, later))
            continue
        if audit["split"] != "design":
            raise ValueError("Unregistered design dates")
        if replicate:
            is_refined = name == "refined-design-v1"
            expected = rolling.refinement.source_lock() if is_refined else rolling.runner.source_lock()
            if bool(audit.get("refinement")) != is_refined or audit["sources"] != expected:
                raise ValueError("Fresh replay must use the frozen trial code")
        df = checked_frame(directory, audit, initial)
        if name == "refined-design-v1":
            # A common comparator is re-run under both versions.
            def projection(x):
                return x[x.branch == "protected-C"].sort_values(["date", "scenario"])[FIELDS].to_numpy()
            evidence.close(projection(frames[-1]), projection(df), 1.e-5)
            df = df[df.branch != "protected-C"].copy()
            df.branch = df.branch.replace({"linked": "refined", "fixed-DA": "refined-fixed-DA"})
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    expected = {(k, case) for k, cases in rolling.CASES.items() for case in cases}
    groups = combined.groupby(["branch", "scenario"])
    if set(groups.groups) != expected or not np.isfinite(combined[FIELDS].to_numpy()).all():
        raise ValueError("Incomplete comparison matrix")
    for _, group in groups:
        evidence.check_daily(group, days)
    return combined


def common_bound(base, reference):
    """Pool whole verified schedules by date, never mix the markets of different schedules."""
    fields = reference.loc[:, FIELDS].copy()
    fields["witness"] = "previous"
    for name in sorted(CORE):
        daily = base.loc[name]
        if not daily.index.equals(fields.index):
            raise ValueError("Inconsistent witness dates")
        improve = daily.net_eur > fields.net_eur
        fields.loc[improve, FIELDS] = daily.loc[improve, FIELDS]
        fields.loc[improve, "witness"] = name
    fields["lower_eur"] = fields.net_eur
    fields["upper_eur"] = reference.upper_eur
    if (fields.lower_eur > fields.upper_eur+.01).any() or not np.isfinite(fields[FIELDS].to_numpy()).all():
        raise ValueError("Invalid hindsight bounds")
    fields["upper_eur"] = np.maximum(fields.upper_eur, fields.lower_eur)
    evidence.close(fields[evidence.CASH].sum(axis=1), fields.net_eur)
    return fields


def timing(df):
    result = []
    fields = ["da_seconds", "capacity_seconds", "backup_seconds", "ida2_seconds", "ida3_seconds",
              "manual_start_seconds", "max_update_seconds", "max_repair_seconds"]
    for name, daily in df[df.scenario == "base"].groupby("branch"):
        scored = daily[daily.eligible & daily.expected_capacity_eur.notna()]
        elapsed = daily.replay_seconds+daily.feature_seconds.fillna(0.)
        extra = {}
        if len(scored):
            extra = dict(confirmed_dates=len(scored), expected_capacity=scored.expected_capacity_eur.sum(),
                         actual_capacity=scored.capacity.sum(),
                         daily_mae=(scored.expected_capacity_eur-scored.capacity).abs().mean(),
                         expected_awards=scored.expected_award_mw_quarters.sum(),
                         actual_awards=(scored.cap_up_mw_quarters+scored.cap_down_mw_quarters).sum())
        result.append(dict(branch=name, days=len(daily), seconds=elapsed.sum(), median=elapsed.median(),
                           p95=elapsed.quantile(.95), maximum=elapsed.max(),
                           da_fallback=daily.da_status.str.contains("fallback|deadline").sum(),
                           capacity_fallback=daily.capacity_choice.isin(["invalid, held", "deadline"]).sum(),
                           ida_fallback=sum(daily[k].isin(["invalid, held", "expired"]).sum()
                                            for k in ("ida2_status", "ida3_status")),
                           repair_fallback=daily.repair_fallbacks.sum(),
                           max_error_mwh=daily.terminal_error.max(),
                           **{k+"_p95": daily[k].quantile(.95) for k in fields}, **extra))
    return pd.DataFrame(result)


def comparisons(new, old, refs, days):
    data = pd.concat([old, new], ignore_index=True)
    base = data[data.scenario == "base"].set_index(["branch", "date"]).sort_index()
    all_labels = list(days)
    bound = common_bound(base, refs.loc["coord-original"].loc[all_labels])
    narrow = refs.loc["coord-revised"].rename(columns={"net_eur": "lower_eur"})
    periods = {"design": [d for d in days if days[d] == "design"],
               "rolling": [d for d in days if days[d] == "rolling"], "all": all_labels}
    periods.update({k: [d for d in days if d.startswith(k)] for k in sorted({d[:7] for d in days})})
    results, monthly, stresses = [], [], []
    for period, labels in periods.items():
        control = base.loc["C"].loc[labels]
        for branch in sorted(set(base.index.get_level_values("branch"))):
            values = base.loc[branch].loc[labels]
            limits = bound.loc[labels] if branch in CORE else None
            if branch == "coord-revised":
                limits = narrow.loc[labels]
            if period in ("design", "rolling", "all"):
                results.append(dict(period=period, branch=branch, **report.summary(values, control, limits)))
            else:
                gain = values.net_eur-control.net_eur
                monthly.append(dict(month=period, branch=branch, days=len(labels), first=labels[0], last=labels[-1],
                                    delta_eur=gain.sum(), **values[MONEY].sum().to_dict()))
        if period not in ("design", "rolling", "all"):
            continue
        for scenario in rolling.runner.decisions.TESTS:
            test = data[data.scenario == scenario].set_index(["branch", "date"]).sort_index()
            for branch in ("linked", "refined"):
                values = test.loc[branch].loc[labels]
                for comparator in ("coord-original", "protected-C"):
                    match = test.loc[comparator].loc[labels]
                    stats = report.summary(values, match)
                    stresses.append(dict(period=period, branch=branch, scenario=scenario, against=comparator,
                                         **{k: stats[k] for k in ("days", "net_eur", "delta_eur", "delta_pct",
                                                                 "adverse_eur", "tail_eur", "control_tail_eur")}))
    return {"core": pd.DataFrame(results), "months": pd.DataFrame(monthly),
            "stress": pd.DataFrame(stresses), "timing": timing(new),
            "reference": bound.groupby(bound.index.str[:7])[FIELDS+["upper_eur"]].sum()
            .rename_axis("month").reset_index()}


def verify_replication(tables):
    """Run times may change. Require the registered economic evidence to reproduce."""
    for key, computed in tables.items():
        published = pd.read_csv(evidence.DOCS/f"multistage-{key}.csv")
        if key == "timing":
            timing = ["seconds", "median", "maximum", "p95"]
            timing += [k for k in published if k.endswith("_p95")]
            published, computed = published.drop(columns=timing), computed.drop(columns=timing)
        pd.testing.assert_frame_equal(published, computed, check_dtype=False, check_exact=False,
                                      rtol=0., atol=1.e-5)


def run(root, study, destination, *, replicate=False):
    lock = rolling.check_lock()
    rules, days, _ = evidence.checked_study(root)
    _, refs = evidence.controls(root, rules, days)
    new = joined(study, days, lock, replicate=replicate)
    old = pd.read_csv(root/"runs/recovery-study/results-v2/daily.csv")
    tables = comparisons(new, old, refs, days)
    if replicate:
        verify_replication(tables)
    if destination:
        files = {k: destination/("multistage-"+k+".csv") for k in tables}
        if any(f.exists() for f in files.values()):
            raise ValueError("Use an unused report destination")
        destination.mkdir(exist_ok=True, parents=True)
        for k, df in tables.items():
            df.to_csv(files[k], index=False, mode="x", float_format="%.14g", lineterminator="\n")
    result = tables["core"]
    print(result.loc[result.branch.isin(["C", "coord-original", "selector", "linked", "refined"]),
                     ["period", "branch", "net_eur", "delta_eur", "tail_eur", "positive_months",
                      "capture_min_pct", "capture_max_pct"]].round(2).to_string(index=False))
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--replicate", action="store_true",
                        help="Verify fresh replay artifacts against all published economic results")
    args = parser.parse_args()
    run(args.archive.resolve(), args.study, args.destination, replicate=args.replicate)
