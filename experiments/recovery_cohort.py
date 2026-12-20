"""Pin the development population and check the previous portfolio comparison offline."""

import argparse
from datetime import date
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import CASH, PARENT, ROOT, local_day, require_local_execution
from experiments.mfrr_positions import checked


PROTOCOL = Path("docs/recovery-study-protocol.json")
REPORT = ROOT / "portfolio-report-v1"
OUT = Path("runs/recovery-study")
MARKET_SHA256 = "46e9032edc3e7eb4fcdf511f12245525f8f2d7a0c0897ad3b3e1e3017db28d8c"


def protocol():
    rules = json.loads(PROTOCOL.read_bytes())
    registered = rules["development"]
    first, last = registered["dates"]
    if (rules["study"] != "mainland-spain-recovery-1"
            or rules["protected_earlier_studies"] != ["2026-11-01", "2027-11-30"]
            or rules["prospective"]["dates"] != ["2027-12-01", "2028-02-29"]
            or (first, last) != ("2025-11-01", "2026-09-21")
            or rules["control"]["lookahead_days"] != 2):
        raise ValueError("Unexpected recovery study or reserved-date configuration")
    return rules


def verify_development(dates, config):
    """Check every date before any per-day trace is opened."""
    labels = list(dates)
    start, end = config["dates"]
    if not labels or labels != sorted(set(labels)) or not all(start <= day <= end for day in labels):
        raise ValueError("Duplicate, disordered or non-development delivery date")
    digest = hashlib.sha256("\n".join(labels).encode("ascii")).hexdigest()
    if len(labels) != config["days"] or digest != config["sorted_dates_sha256_lf_without_trailing_lf"]:
        raise ValueError("Recovery study date membership changed")
    return labels


def receipts():
    saved = {}
    for folder, digest in protocol()["development"]["receipts"].items():
        path = ROOT / folder / "audit.json"
        if fingerprint(path) != digest:
            raise ValueError(f"{folder} was modified after registration")
        saved[folder] = json.loads(path.read_bytes())
    return saved


def inputs():
    source = receipts()
    record = source[REPORT.name]
    config = protocol()["development"]
    labels = verify_development(record["dates"], config)
    old = checked(REPORT / "daily.csv", record["outputs"])
    base = old.loc[old.strategy.eq("A")].set_index("date").loc[labels]
    quarters = checked(ROOT / "flexibility-v3/quarters.csv", source["flexibility-v3"]["outputs"])
    series = quarters.loc[quarters.date.isin(labels)].reset_index(drop=True)
    series["delivery_utc"] = pd.to_datetime(series.delivery_utc, utc=True)
    expected = pd.DatetimeIndex([stamp for label in labels for stamp in local_day(date.fromisoformat(label))])
    if (len(series) != config["quarters"] or not expected.equals(pd.DatetimeIndex(series.delivery_utc))
            or not base.index.is_unique or series.export_first.any()
            or not np.isfinite(series[[*CASH, "net_eur"]].to_numpy()).all()):
        raise ValueError("Invalid quarterly grid or activation order")
    grouped = series.groupby("date")
    report = grouped[[*CASH, "net_eur"]].sum()
    if (not np.allclose(report, base[report.columns], rtol=0., atol=1e-5)
            or not np.allclose(series[CASH].sum(axis=1), series.net_eur, rtol=0., atol=1e-5)
            or not np.allclose(grouped.soc_mwh.last(), grouped.closing_mwh.first(), rtol=0., atol=1e-6)
            or not np.allclose(series["cash_aFRR capacity"], series.capacity_up_eur + series.capacity_down_eur,
                               rtol=0., atol=1e-6)):
        raise ValueError("Frozen charge or profit mismatch")
    return series, old


def check_replay(folder):
    """A fresh aggregation rechecks branch receipts, physical traces and cash."""
    rules = protocol()["development"]
    record = receipts()[REPORT.name]
    if folder.resolve() == REPORT.resolve():
        raise ValueError("Use a separate recheck directory")
    trial = json.loads((folder / "audit.json").read_bytes())
    if not trial["dates"] == record["dates"] or not trial["inputs"] == record["inputs"]:
        raise ValueError("Portfolio rerun differs in date, dispatch or code")
    verify_development(trial["dates"], rules)
    if set(trial["outputs"]) != set(record["outputs"]):
        raise ValueError("Missing or unexpected comparison reports")
    for name in trial["outputs"]:
        archived = checked(REPORT / name, record["outputs"])
        rebuilt = checked(folder / name, trial["outputs"])
        pd.testing.assert_frame_equal(archived, rebuilt, atol=1e-7, rtol=0.)
    return len(trial["dates"])


def independent_meter(rows):
    """Reconstruct the physical and cash ledger from directional volumes."""
    soc = rows.groupby("date").opening_mwh.transform("first")
    step = .95 * rows.imported_mwh - rows.exported_mwh / .95
    energy = soc + step.groupby(rows.date).cumsum()
    deviations = (rows.exported_mwh - rows.imported_mwh - rows.da_mwh - rows.ida2_filled_mwh
                  - rows.ida3_filled_mwh - rows.delivered_up_mwh + rows.delivered_down_mwh)
    energy_cash = rows.delivered_up_mwh * rows.rate_up - rows.delivered_down_mwh * rows.rate_down
    fees = .0407 * np.maximum(0., -rows.scheduled_mwh)
    imbalance = deviations * np.where(deviations > 0., rows.imbalance_up, rows.imbalance_down)
    tests = [(rows.soc_mwh, energy), (rows.deviation_mwh, deviations), (rows["cash_aFRR energy"], energy_cash),
             (rows["cash_DA"], rows.da_mwh * rows.price_eur_mwh), (rows.cash_Imbalance, imbalance),
             (rows["cash_Battery costs"], -5. * rows.exported_mwh - fees)]
    if (any(not np.allclose(actual, expected, rtol=0., atol=1e-6) for actual, expected in tests)
            or not energy.between(-1e-6, 40.000001).all()
            or not deviations[~rows.recovery_period].abs().le(1e-6).all()
            or (4 * rows.scheduled_mwh + rows.award_up_mw > 20.000001).any()
            or (4 * rows.scheduled_mwh - rows.award_down_mw < -20.000001).any()):
        raise ValueError("Physical meter or signed settlement did not reproduce")


def market_marks(rows):
    """A comparison to unchanged clearing prices, excluding any unassigned MW."""
    path = PARENT / "audited-capacity-market.csv"
    if fingerprint(path) != MARKET_SHA256:
        raise ValueError("Capacity market input changed")
    market = pd.read_csv(path, parse_dates=["delivery_utc"]).set_index("delivery_utc")
    selected = market.loc[rows.delivery_utc]
    results = {}
    for side in ("up", "down"):
        prices = selected[f"afrr_reserve_{side}_price"].to_numpy()
        bids, awards = rows[f"bid_{side}_mw"].to_numpy(), rows[f"award_{side}_mw"].to_numpy()
        paid = rows[f"capacity_{side}_eur"].to_numpy()
        if (not np.isfinite([prices, bids, awards, paid]).all() or np.any(awards < 0.)
                or np.any(awards > bids + 1e-7) or np.any((awards == 0) & (np.abs(paid) > 1e-6))):
            raise ValueError("Inconsistent award or receipt")
        results[side] = dict(offered_mw_mean=float(bids.mean()), awarded_mw_mean=float(awards.mean()),
                             awarded_mw_max=float(awards.max()), capacity_eur=float(paid.sum()),
                             unchanged_price_mark_eur=float(awards @ prices))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", type=Path, required=True)
    require_local_execution()
    days = check_replay(parser.parse_args().recheck)
    data, original = inputs()
    independent_meter(data)
    print(json.dumps(dict(days=days, quarters=len(data), cases=original.strategy.nunique(),
                          net_eur=data.net_eur.sum(), markets=market_marks(data)), indent=2))
