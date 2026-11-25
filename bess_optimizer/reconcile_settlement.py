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
from .settlement import energy_settlement, high_power_export

METER_FIELDS = ["scheduled_mwh", "imported_mwh", "exported_mwh"]
STATEMENT_FIELDS = ["deviation_mwh", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
PRICE_FIELDS = ["imbalance_up", "imbalance_down"]
AFRR_VOLUMES = ["settled_reserve_up_mw", "settled_reserve_down_mw", "settled_activation_up_mwh", "settled_activation_down_mwh"]
AFRR_STATEMENT = ["energy_market_eur", "imbalance_adjustment_mwh", "reserve_eur", "activation_eur", "afrr_penalties_eur"]
AFRR_PRICES = ["reserve_up_eur_mw", "reserve_down_eur_mw", "activation_up_eur_mwh", "activation_down_eur_mwh"]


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


def afrr_amount(volume, price, name):
    if not np.isfinite(price[volume != 0]).all():
        raise ValueError(f"Missing {name} price for nonzero aFRR settlement volume")
    return volume * price.where(volume != 0, 0.)


def compare_control(statement, counterfactual):
    control = interval_data(counterfactual, ["net_eur"])["net_eur"]
    local_days = statement.index.tz_convert(MADRID).tz_localize(None).normalize()
    matched, excluded = [], []
    for day, delivered in statement.groupby(local_days):
        start, end = (day.tz_localize(MADRID), (day + pd.Timedelta(days=1)).tz_localize(MADRID))
        expected = pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")
        baseline = control.reindex(expected)
        date = day.date().isoformat()
        if not delivered.index.equals(expected) or not np.isfinite(baseline).all():
            excluded.append(date)
            continue
        actual = float(delivered["net_profit_after_wear_eur"].sum())
        paid = float(delivered["net_afrr_eur"].sum())
        required = float(baseline.sum()) - (actual - paid)
        matched.append({"date": date, "actual_eur": actual, "energy_only_control_eur": float(baseline.sum()),
                        "net_afrr_paid_eur": paid, "net_afrr_required_eur": required, "difference_eur": paid - required})
    totals = ({field: sum(day[field] for day in matched) for field in matched[0] if field != "date"} if matched else None)
    return {"matched_days": len(matched), "excluded_days": excluded, "daily": matched, "totals": totals}


def reconcile(actual, prices, costs, final_import_fee_eur_mwh, *, afrr=False, counterfactual=None):
    if not isfinite(final_import_fee_eur_mwh) or final_import_fee_eur_mwh < 0:
        raise ValueError("The final scheduled import fee must be finite and nonnegative")
    if counterfactual is not None and not afrr:
        raise ValueError("A balancing comparison requires aFRR statement fields")
    extras = AFRR_VOLUMES + AFRR_STATEMENT if afrr else []
    subinterval_wear = afrr and costs.high_power_wear_eur_mwh > 0 and "high_power_export_mwh" in actual
    if subinterval_wear:
        extras = [*extras, "high_power_export_mwh"]
    data = interval_data(actual, METER_FIELDS + STATEMENT_FIELDS + extras)
    nonnegative = ["imported_mwh", "exported_mwh", *(AFRR_VOLUMES if afrr else [])]
    if (data.empty or not np.isfinite(data.to_numpy()).all()
            or data[nonnegative].lt(0).any().any()):
        raise ValueError("Provide finite statement values and nonnegative meter and settlement volumes")
    prices = interval_data(prices, PRICE_FIELDS + (AFRR_PRICES if afrr else [])).reindex(data.index)
    imported, exported, scheduled = (data[field].to_numpy() for field in ("imported_mwh", "exported_mwh", "scheduled_mwh"))
    estimated = energy_settlement(imported, exported, scheduled, prices["imbalance_up"], prices["imbalance_down"],
                                  costs, final_import_fee_eur_mwh,
                                  imbalance_adjustment_mwh=data["imbalance_adjustment_mwh"].to_numpy() if afrr else 0.)
    charges = ["grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
    estimated["net_adjustment_eur"] = estimated["imbalance_eur"] - sum(estimated[name] for name in charges)
    data["net_adjustment_eur"] = data["imbalance_eur"] - data[charges].sum(axis=1)
    if afrr:
        capacity_up, capacity_down, activation_up, activation_down = (
            afrr_amount(data[volume], prices[price], price) for volume, price in zip(AFRR_VOLUMES, AFRR_PRICES, strict=True)
        )
        estimated["reserve_eur"] = capacity_up + capacity_down
        estimated["activation_eur"] = activation_up - activation_down
        estimated["net_afrr_eur"] = estimated["reserve_eur"] + estimated["activation_eur"] - data["afrr_penalties_eur"]
        data["net_afrr_eur"] = data["reserve_eur"] + data["activation_eur"] - data["afrr_penalties_eur"]
        if subinterval_wear:
            high_power = data["high_power_export_mwh"].to_numpy()
            if np.any((high_power < 0) | (high_power > exported + 1e-7)):
                raise ValueError("Metered high-power export must be between zero and gross metered export")
        else:
            high_power = high_power_export(exported, .25, costs)
        data["wear_eur"] = exported * costs.wear_eur_mwh_discharged + high_power * costs.high_power_wear_eur_mwh
        data["net_profit_after_wear_eur"] = data["energy_market_eur"] + data["net_afrr_eur"] + data["net_adjustment_eur"] - data["wear_eur"]
        extras = [*AFRR_VOLUMES, "imbalance_adjustment_mwh", "energy_market_eur", "afrr_penalties_eur", "wear_eur", "net_profit_after_wear_eur"]
        if costs.high_power_wear_eur_mwh > 0:
            data["high_power_export_mwh"] = high_power
            extras.append("high_power_export_mwh")
    comparison = data[METER_FIELDS + extras].join(prices)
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
    if afrr:
        summary["afrr"] = {name: float(data[name].sum()) for name in (
            "reserve_eur", "activation_eur", "afrr_penalties_eur", "net_afrr_eur", "net_profit_after_wear_eur",
        )}
        if costs.high_power_wear_eur_mwh > 0:
            summary["afrr"]["power_wear_basis"] = ("metered subinterval energy" if subinterval_wear
                                                   else "quarter-hour average power estimate")
        if counterfactual is not None:
            summary["afrr"]["energy_only_comparison"] = compare_control(data, counterfactual)
    return comparison, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statement", type=Path, required=True, help="Normalized single-asset meter and settlement CSV")
    parser.add_argument("--prices", type=Path, required=True, help="Delivery-indexed imbalance prices CSV")
    parser.add_argument("--settings", type=Path, required=True, help="Saved auction run settings or a local asset config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--afrr", action="store_true", help="Audit aFRR awards, energy payments and adjusted imbalance")
    parser.add_argument("--counterfactual", type=Path, help="Energy-only interval profit CSV for the same asset and dates")
    args = parser.parse_args()
    ledger = args.output / "settlement_comparison.csv"
    report_path = args.output / "settlement_audit.json"
    inputs = [args.statement, args.prices, args.settings, args.counterfactual]
    if {ledger.resolve(), report_path.resolve()} & {file.resolve() for file in inputs if file is not None}:
        parser.error("Choose an output folder that does not overwrite an input file")
    settings = json.loads(args.settings.read_text(encoding="utf-8"))
    assumptions = (settings.get("auction_assumptions") or settings.get("auction_stack", {}).get("assumptions")
                   or settings.get("ida1_assumptions") or {})
    if "costs" not in settings or "final_import_fee_eur_mwh" not in assumptions:
        parser.error("Provide saved costs and the explicit final_import_fee_eur_mwh rate in --settings")
    costs = TradingCosts(**settings["costs"])
    control = pd.read_csv(args.counterfactual) if args.counterfactual else None
    intervals, summary = reconcile(pd.read_csv(args.statement), pd.read_csv(args.prices), costs,
                                   assumptions["final_import_fee_eur_mwh"], afrr=args.afrr, counterfactual=control)
    report = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(ledger, intervals.to_csv(index_label="delivery_utc").encode("utf-8"))
    atomic_write(report_path, report.encode("utf-8"))
    print(report)


if __name__ == "__main__":
    main()
