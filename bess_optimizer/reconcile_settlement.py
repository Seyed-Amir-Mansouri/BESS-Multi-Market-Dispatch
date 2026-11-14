"""Recalculate interval charges on an operator's actual meter readings and schedule."""

import argparse
import json
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from .dispatch import TradingCosts
from .market import MADRID
from .omie import atomic_write
from .settlement import energy_settlement

METER_FIELDS = ["scheduled_mwh", "imported_mwh", "exported_mwh"]
STATEMENT_FIELDS = ["deviation_mwh", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
PRICE_FIELDS = ["imbalance_up", "imbalance_down"]


def interval_data(records, fields):
    missing = set(["delivery_utc", *fields]).difference(records.columns)
    if missing:
        raise ValueError(f"Missing interval fields: {', '.join(sorted(missing))}")
    stamps = records["delivery_utc"].astype("string")
    if not stamps.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", case=False, na=False).all():
        raise ValueError("Delivery timestamps must include UTC or an explicit offset")
    timeline = pd.DatetimeIndex(pd.to_datetime(stamps, utc=True, format="mixed"))
    if not timeline.is_unique or not (timeline == timeline.floor("15min")).all():
        raise ValueError("Provide at most one record for each UTC quarter-hour")
    data = records[fields].apply(pd.to_numeric, errors="raise").astype(float)
    return data.set_index(timeline).sort_index()


def reconcile(actual, prices, costs, final_import_fee_eur_mwh):
    if not isfinite(final_import_fee_eur_mwh) or final_import_fee_eur_mwh < 0:
        raise ValueError("The final scheduled import fee must be finite and nonnegative")
    data = interval_data(actual, METER_FIELDS + STATEMENT_FIELDS)
    if (data.empty or not np.isfinite(data.to_numpy()).all()
            or data[["imported_mwh", "exported_mwh"]].lt(0).any().any()):
        raise ValueError("Provide finite statement values and nonnegative imported and exported energy")
    prices = interval_data(prices, PRICE_FIELDS).reindex(data.index)
    imported, exported, scheduled = (data[field].to_numpy() for field in ("imported_mwh", "exported_mwh", "scheduled_mwh"))
    estimated = energy_settlement(imported, exported, scheduled, prices["imbalance_up"], prices["imbalance_down"],
                                  costs, final_import_fee_eur_mwh)
    charges = ["grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
    estimated["net_adjustment_eur"] = estimated["imbalance_eur"] - sum(estimated[name] for name in charges)
    data["net_adjustment_eur"] = data["imbalance_eur"] - data[charges].sum(axis=1)
    comparison = data[METER_FIELDS].join(prices)
    fields = {}
    for name, modeled in estimated.items():
        difference = data[name] - modeled
        comparison[f"{name}_statement"] = data[name]
        comparison[f"{name}_modeled"] = modeled
        comparison[f"{name}_difference"] = difference
        fields[name] = {"statement": float(data[name].sum()), "modeled": float(modeled.sum()),
                        "difference": float(difference.sum()), "total_absolute_error": float(difference.abs().sum())}
    first, last = data.index[[0, -1]]
    summary = {"intervals": len(data), "first_delivery_utc": first.isoformat(), "last_delivery_utc": last.isoformat(),
               "delivery_days": int(data.index.tz_convert(MADRID).normalize().nunique()),
               "missing_intervals_between_first_and_last": int((last - first) // pd.Timedelta(minutes=15)) + 1 - len(data),
               "totals": fields}
    return comparison, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statement", type=Path, required=True, help="Normalized single-asset meter and settlement CSV")
    parser.add_argument("--prices", type=Path, required=True, help="Delivery-indexed imbalance prices CSV")
    parser.add_argument("--settings", type=Path, required=True, help="Saved auction run settings or a local asset config")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ledger = args.output / "settlement_comparison.csv"
    report_path = args.output / "settlement_audit.json"
    if {ledger.resolve(), report_path.resolve()} & {file.resolve() for file in (args.statement, args.prices, args.settings)}:
        parser.error("Choose an output folder that does not overwrite an input file")
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    assumptions = (settings.get("auction_assumptions") or settings.get("auction_stack", {}).get("assumptions")
                   or settings.get("ida1_assumptions") or {})
    if "costs" not in settings or "final_import_fee_eur_mwh" not in assumptions:
        parser.error("Provide saved costs and the explicit final_import_fee_eur_mwh rate in --settings")
    costs = TradingCosts(**settings["costs"])
    intervals, summary = reconcile(pd.read_csv(args.statement), pd.read_csv(args.prices), costs,
                                   assumptions["final_import_fee_eur_mwh"])
    report = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(ledger, intervals.to_csv(index_label="delivery_utc").encode("utf-8"))
    atomic_write(report_path, report.encode("utf-8"))
    print(report)


if __name__ == "__main__":
    main()
