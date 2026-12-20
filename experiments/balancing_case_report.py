"""Matched daily and monthly development comparison, including the exploratory buyback rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import ROOT
from experiments.flexible_comparison import BASE, OUTPUT as FLEX, prior
from experiments.mfrr_positions import checked
from experiments.phase2_buyback import OUTPUT as BUYBACK
from experiments.phase2_comparison import MONEY


OUTPUT = ROOT / "case-comparison-v1"


def prepare():
    data = prior(BASE)
    revised = prior(FLEX)
    receipt = json.loads((BUYBACK / "audit.json").read_bytes())
    for name, value in receipt["inputs"].items():
        if fingerprint(Path(name)) != value:
            raise ValueError(f"{name} changed after the sensitivity")
    buys = checked(BUYBACK / "daily.csv", receipt["outputs"])
    if (len(data), len(revised), len(buys)) != (14732, 14732, 9144):
        raise ValueError("Incomplete price or execution sensitivity")
    for frame in (data, revised, buys):
        if (not np.isfinite(frame[MONEY].to_numpy()).all()
                or not np.allclose(frame[MONEY].sum(axis=1), frame.net_eur, rtol=0., atol=1e-5)
                or not np.allclose(frame.net_eur - frame.baseline_eur, frame.gain_eur, rtol=0., atol=1e-5)
                or not frame.terminal_error_mwh.le(1e-6).all()):
            raise ValueError("Daily profit or charge inconsistency")

    control = data.loc[data.case.eq("A")].set_index("date").sort_index()
    planning = revised.loc[revised.case.eq("revised DA")].set_index("date").sort_index()
    items = {"A": control, "C": data.loc[data.case.eq("C") & data.execution.eq("depth")],
             "Reserve weighting": planning, "Reserve weighting + mFRR": revised.loc[
                 revised.case.eq("revised DA + mFRR") & revised.execution.eq("depth")]}
    for access in ("public", "private"):
        for code, tested, changed in (("D", "D", False), ("E", "E", False), ("F", "E", True)):
            mask = (buys.case.eq(tested) & buys.access.eq(access) & buys.revised.eq(changed)
                    & buys.model.eq("verified") & buys.execution.isin(["depth", "off"]))
            items[f"{code} {access}"] = buys.loc[mask]

    columns = ["net_eur", "baseline_eur", "gain_eur", "conditional_eur", "conditional_gap_eur",
               "phase2_mwh", "mfrr_mwh", "pre_recovery_mwh", "emergency", "late", "terminal_error_mwh",
               "access", "submitted", "decision_seconds", "rerun_seconds", "mfrr_seconds", *MONEY]
    tables = []
    for case, rows in items.items():
        revised_plan = case.startswith(("F ", "Reserve weighting"))
        frame = rows.set_index("date").sort_index() if "date" in rows else rows
        if (not frame.index.is_unique or not frame.index.equals(control.index) or len(frame) != 254
                or not np.allclose(control.net_eur, frame.baseline_eur, atol=1e-5, rtol=0.)):
            raise ValueError("A matched comparison requires identical delivery dates")
        if frame.emergency.any() or frame.pre_recovery_mwh.gt(1e-6).any():
            raise ValueError("Main sensitivity contains an unplanned correction")
        selected = frame[columns].copy()
        selected["strategy"] = case
        selected["planning_seconds"] = planning.revised_planning_seconds if revised_plan else control.planning_seconds
        # The original run timed an entire strategy path. Replace its
        # downstream component only where a new replay was needed.
        selected["reused_seconds"] = np.where(frame.rerun_seconds.eq(0.),
                                               control.baseline_seconds - control.planning_seconds, 0.)
        selected["component_seconds"] = selected[["planning_seconds", "reused_seconds", "rerun_seconds",
                                                  "decision_seconds", "mfrr_seconds"]].sum(axis=1)
        selected["gain_after_10_eur_per_mwh"] = frame.gain_eur - 10. * (frame.phase2_mwh + frame.mfrr_mwh)
        tables.append(selected.reset_index())
    return pd.concat(tables, ignore_index=True)


def summarize(daily):
    report = []
    draws = np.random.default_rng(20261220).integers(0, 11, (10000, 11))
    for name, rows in daily.groupby("strategy", sort=False):
        months = rows.groupby(rows.date.str[:7])
        gains = months.gain_eur.sum()
        if len(gains) != 11:
            raise ValueError("Expected eleven development months")
        for period, group in [("all", rows), *months]:
            count = len(group)
            worst = max(1, int(np.ceil(.10 * count)))
            entry = dict(strategy=name, period=period, first=group.date.min(), last=group.date.max(), days=count)
            for column in ("submitted", "late", "emergency", "pre_recovery_mwh", "baseline_eur", "net_eur", "gain_eur",
                           "conditional_eur", "conditional_gap_eur", "phase2_mwh", "mfrr_mwh",
                           "gain_after_10_eur_per_mwh", "component_seconds", "rerun_seconds", "mfrr_seconds", *MONEY):
                entry[column] = group[column].sum()
            opportunity = entry["conditional_eur"] - entry["baseline_eur"]
            entry.update(gain_pct=100. * entry["gain_eur"] / entry["baseline_eur"],
                         worst_date=group.loc[group.net_eur.idxmin(), "date"], worst_eur=group.net_eur.min(),
                         mean_worst_decile_eur=group.net_eur.nsmallest(worst).mean(),
                         worst_increment_eur=group.gain_eur.min(),
                         mean_worst_decile_change_eur=group.gain_eur.nsmallest(worst).mean(),
                         worst_increment_date=group.loc[group.gain_eur.idxmin(), "date"],
                         conditional_opportunity_eur=opportunity,
                         incremental_capture_pct=(100. * entry["gain_eur"] / opportunity
                                                  if opportunity > .01 and entry["gain_eur"] >= 0 else None))
            if period == "all":
                low, high = np.quantile(gains.to_numpy()[draws].sum(axis=1), [.025, .975])
                entry.update(positive_months=gains.gt(1e-5).sum(), negative_months=gains.lt(-1e-5).sum(),
                             excluding_best_month_eur=gains.sum() - gains.max(),
                             bootstrap_low_eur=low, bootstrap_high_eur=high)
            report.append(entry)
    return pd.DataFrame(report)


def run(output):
    if output.exists():
        raise FileExistsError("Use a new report directory")
    daily = prepare()
    summary = summarize(daily)
    output.mkdir(exist_ok=False, parents=True)
    records = dict(inputs={str(p): fingerprint(p) for p in (Path(__file__), BASE / "audit.json",
                                                             FLEX / "audit.json", BUYBACK / "audit.json")}, outputs={})
    for name, rows in (("daily", daily), ("summary", summary.loc[summary.period.eq("all")]),
                       ("monthly", summary.loc[~summary.period.eq("all")])):
        file = output / f"{name}.csv"
        rows.to_csv(file, index=False, float_format="%.8f")
        records["outputs"][file.name] = fingerprint(file)
    (output / "audit.json").write_text(json.dumps(records, indent=2) + "\n", encoding="utf-8")
    print(f"{daily.strategy.nunique()} strategies or scenarios on {daily.date.nunique()} identical dates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
