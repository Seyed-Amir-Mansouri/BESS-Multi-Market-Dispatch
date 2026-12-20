"""Verify the frozen development cohort and archived controls before replay."""

from datetime import date
import json
from pathlib import Path, PureWindowsPath

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments import recovery_cohort, recovery_rolling

DOCS = Path("docs")
PROTOCOL = DOCS / "multistage-protocol.json"
CASH = ["da_cash", "ida2_cash", "ida3_cash", "capacity", "energy_cash",
        "scheduled_cash", "imbalance_cash", "costs"]


def calendar(rules, previous, rows):
    """Only permit the exact development set. Check before opening any archive."""
    dev = rules["development"]
    first, last = map(date.fromisoformat, rules["prospective"]["dates"])
    if (rules["study"] != "mainland-spain-multistage-1"
            or dev["previous_reservations_excluded"] != ["2026-11-01", "2028-02-29"]
            or previous["prospective"]["dates"][-1] != dev["previous_reservations_excluded"][-1]
            or (first, last) != (date(2028, 3, 1), date(2028, 5, 31))
            or rules["prospective"]["reserved_days"] != (last-first).days+1
            or rules["prospective"]["candidate_limit"] != 1):
        raise ValueError("Unexpected study or protected dates")
    control = previous["development"]
    days = recovery_cohort.verify_development(rows.date, control)
    if (dev["dates_sha256"] != control["sorted_dates_sha256_lf_without_trailing_lf"]
            or dev["days"] != [145, 109]
            or dev["design"] != [days[0], days[144]] or dev["rolling"] != [days[145], days[-1]]
            or list(rows.period) != ["design"]*145 + ["rolling"]*109):
        raise ValueError("Development split changed")
    return dict(zip(days, rows.period, strict=True))


def verified(path, digest):
    if fingerprint(path) != digest:
        raise ValueError(f"Digest mismatch for {path.name}")
    return path


def local_path(root, key):
    """Relocate Windows receipts without following embedded absolute paths."""
    p = PureWindowsPath(key)
    parts = p.parts
    if p.is_absolute() and p.parent.name == "experiments":
        parts = parts[-2:]
    if (not parts or parts[0] not in {"experiments", "docs", "runs"} or ".." in parts
            or any(":" in s for s in parts)):
        raise ValueError("Unexpected source path")
    path = root.joinpath(*parts).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Untrusted archive path")
    return path


def receipt_set(root, rules, days):
    receipts = {}
    folder = root / "runs/recovery-study"
    for name, digest in rules["receipts_sha256"].items():
        file = verified(folder / name, digest)
        receipt = json.loads(file.read_bytes())
        receipts[file.parent.name] = receipt
    # Match both calendars before reading any per-day files.
    for part in ("design", "rolling"):
        expected = sorted(day for day, period in days.items() if period == part)
        if sorted(receipts[part]["outputs"]) != expected:
            raise ValueError(f"{part} dates differ from the frozen cohort")
    if receipts["design"]["sources"] != receipts["rolling"]["sources"]:
        raise ValueError("Different input archives across segments")
    for key, digest in receipts["design"]["sources"].items():
        verified(local_path(root, key), digest)
    for name, audit in receipts.items():
        parent = folder / ("decision-inputs-v1" if name in ("design", "rolling") else "") / name
        for key, digest in audit["outputs"].items():
            file = key+".npz" if name in ("design", "rolling") else key
            verified(parent / file, digest)
    return receipts


def checked_study(root):
    recovery_rolling.check_lock()
    rules = json.loads(PROTOCOL.read_bytes())
    days = calendar(rules, recovery_cohort.protocol(), pd.read_csv(DOCS / rules["date_manifest"]))
    return rules, days, receipt_set(root, rules, days)


def tape(root, receipts, period, day):
    expected = receipts[period]["outputs"].get(day)
    if expected is None:
        raise ValueError("Date outside registered development segment")
    path = root / "runs/recovery-study/decision-inputs-v1" / period / (day+".npz")
    with np.load(verified(path, expected), allow_pickle=False) as archive:
        data = {k: v.item() if v.ndim == 0 else v for k, v in archive.items()}
    if data["date"] != day or data["lookahead"] != 2:
        raise ValueError("Delivery date or planning horizon changed")
    return data


def close(actual, expected, tolerance=.02):
    if not np.allclose(actual, expected, atol=tolerance, rtol=0., equal_nan=False):
        raise ValueError("Frozen cash, volumes or bounds differ")


def check_daily(frame, days):
    if sorted(frame.date) != list(days):
        raise ValueError("Unmatched control dates")
    cash = frame[CASH+["net_eur"]]
    if not np.isfinite(cash.to_numpy()).all():
        raise ValueError("Invalid daily cash")
    close(frame[CASH].sum(axis=1), frame.net_eur)


def control_trace(root, base, days):
    """C includes a pre-auction reserve adjustment after the signed wholesale plan."""
    digest = recovery_cohort.protocol()["development"]["receipts"]["flexibility-v3"]
    path = root / "runs/balancing-opportunity/flexibility-v3"
    outputs = json.loads(verified(path / "audit.json", digest).read_bytes())["outputs"]
    cols = ["date", "delivery_utc", "da_mwh", "price_eur_mwh", "cash_DA", "bid_up_mw", "bid_down_mw",
            "award_up_mw", "award_down_mw", "capacity_up_eur", "capacity_down_eur"]
    frame = pd.read_csv(verified(path / "quarters.csv", outputs["quarters.csv"]), usecols=cols)
    frame = frame[frame.date.isin(days)]
    index = pd.to_datetime(frame.delivery_utc, utc=True)
    expected = pd.DatetimeIndex([stamp for d in days for stamp in recovery_cohort.local_day(date.fromisoformat(d))])
    if not expected.equals(pd.DatetimeIndex(index)) or not frame.date.tolist() == [d for d in days for _ in range(96)]:
        raise ValueError("Invalid control timeline")
    close(frame.da_mwh * frame.price_eur_mwh, frame.cash_DA, 1.e-6)
    groups = frame.groupby("date")
    control = base.loc["C"].loc[list(days)]
    close(groups.cash_DA.sum(), control.da_cash, 1.e-5)
    close(frame.da_mwh.abs().groupby(frame.date).sum(), control.da_mwh, 1.e-5)
    close(groups.capacity_up_eur.sum()+groups.capacity_down_eur.sum(), control.capacity, 1.e-5)
    for side in ("up", "down"):
        offered = frame[f"bid_{side}_mw"]
        won = frame[f"award_{side}_mw"]
        if not (offered.between(0, 20) & offered.eq(offered.round()) & won.between(0, offered)).all():
            raise ValueError("Invalid control service quantity")
        close(groups[f"award_{side}_mw"].sum(), control[f"cap_{side}_mw_quarters"], 1.e-5)
    return {day: rows.reset_index(drop=True) for day, rows in groups}


def control_programs(root, base, days):
    return {day: rows.da_mwh.to_numpy() for day, rows in control_trace(root, base, days).items()}


def controls(root, rules, days):
    """Rebuild published totals from daily data including signed costs."""
    folder = root / "runs/recovery-study"
    raw = pd.read_csv(folder / "results-v2/daily.csv")
    published = pd.read_csv(DOCS / "recovery-portfolio-results.csv")
    totals = published[published.period == "all"].set_index(["branch", "scenario"])
    per_group = raw.groupby(["branch", "scenario"])
    if (set(per_group.groups) != set(totals.index)
            or set(raw.branch) != set(rules["controls"]) or not totals.index.is_unique):
        raise ValueError("Missing or unexpected control comparison")
    fields = CASH + ["net_eur", "da_mwh", "ida2_mwh", "ida3_mwh", "cap_up_mw_quarters",
                     "cap_down_mw_quarters", "activated_mwh", "manual_mwh", "recovery_mwh"]
    for key, group in per_group:
        check_daily(group, days)
        close(group[fields].sum(), totals.loc[key, fields].astype(float), 1.e-4)
    base = raw[raw.scenario == "base"].set_index(["branch", "date"]).sort_index()
    witness = pd.read_csv(folder / "reference-coord-report-v1/daily.csv")
    references = pd.read_csv(DOCS / "recovery-reference-results.csv")
    bounds = references[references.period == "all"].set_index("branch")
    if set(witness.branch) != set(bounds.index) or not bounds.index.is_unique:
        raise ValueError("Missing hindsight branch")
    for name, group in witness.groupby("branch"):
        check_daily(group, days)
        paired = base.loc[name].loc[group.date]
        close(group.policy_eur, paired.net_eur, 1.e-5)
        if (not np.isfinite(group.upper_eur).all() or (group.upper_eur < group.net_eur-.02).any()
                or (group.net_eur < group.policy_eur-.02).any()):
            raise ValueError("Invalid hindsight bounds")
        close(group[["net_eur", "upper_eur", "policy_eur"]].sum(),
              bounds.loc[name, ["lower_eur", "upper_eur", "policy_eur"]].astype(float), 1.e-4)
        close(group[CASH].sum(), bounds.loc[name, CASH].astype(float), 1.e-4)
    return base, witness.set_index(["branch", "date"]).sort_index()
