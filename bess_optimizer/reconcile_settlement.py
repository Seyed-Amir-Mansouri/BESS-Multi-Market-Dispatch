"""Recalculate interval charges on an operator's actual meter readings and schedule."""

import argparse
import hashlib
import json
from datetime import date, timedelta
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from .dispatch import TradingCosts
from .market import MADRID
from .market_inputs import parse_csv_source, read_source
from .omie import atomic_write
from .settlement import energy_settlement, high_power_export

METER_FIELDS = ["scheduled_mwh", "imported_mwh", "exported_mwh"]
STATEMENT_FIELDS = ["deviation_mwh", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
PRICE_FIELDS = ["imbalance_up", "imbalance_down"]
AFRR_VOLUMES = ["settled_reserve_up_mw", "settled_reserve_down_mw", "settled_activation_up_mwh", "settled_activation_down_mwh"]
AFRR_STATEMENT = ["energy_market_eur", "imbalance_adjustment_mwh", "reserve_eur", "activation_eur", "afrr_penalties_eur"]
AFRR_PRICES = ["reserve_up_eur_mw", "reserve_down_eur_mw", "activation_up_eur_mwh", "activation_down_eur_mwh"]
MFRR_VOLUMES = ["settled_mfrr_scheduled_up_mwh", "settled_mfrr_scheduled_down_mwh"]
MFRR_PRICES = ["mfrr_scheduled_up_eur_mwh", "mfrr_scheduled_down_eur_mwh"]
MFRR_CASH = ["mfrr_scheduled_up_eur", "mfrr_scheduled_down_eur"]
MFRR_STATEMENT = [*MFRR_CASH, "mfrr_penalties_eur"]
ENERGY_MARKETS = ("DA", "IDA1", "IDA2", "IDA3", "Continuous")
ENERGY_TRADE_FIELDS = ["settled_mwh", "trade_eur", "fee_eur"]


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


def balancing_amount(volume, price, name, service):
    if not np.isfinite(price[volume != 0]).all():
        raise ValueError(f"Missing {name} price for nonzero {service} settlement volume")
    return volume * price.where(volume != 0, 0.)


def delivery_quarters(first, last):
    start = pd.Timestamp(first, tz=MADRID)
    end = pd.Timestamp(last + timedelta(days=1), tz=MADRID)
    return pd.date_range(start, end, freq="15min", inclusive="left").tz_convert("UTC")


def compare_control(statement, counterfactual, *, before_revenue_tax=False):
    field = "net_eur_before_revenue_tax" if before_revenue_tax else "net_eur"
    control = interval_data(counterfactual, [field])[field]
    local_days = statement.index.tz_convert(MADRID).tz_localize(None).normalize()
    matched, excluded = [], []
    for day, delivered in statement.groupby(local_days):
        expected = delivery_quarters(day.date(), day.date())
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


def reconcile_revenue_tax(data, statement, columns, costs):
    try:
        first = date.fromisoformat(statement["first_delivery_date"])
        last = date.fromisoformat(statement["last_delivery_date"])
        amount = statement["revenue_tax_eur"]
        valid = isinstance(amount, (int, float)) and not isinstance(amount, bool) and isfinite(amount) and amount >= 0
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("The tax statement needs first and last delivery dates and the period's tax in EUR") from error
    if first > last or not valid:
        raise ValueError("The tax statement needs an ordered delivery period and finite nonnegative tax")
    expected = delivery_quarters(first, last)
    if not data.index.equals(expected):
        raise ValueError("Tax reconciliation requires every meter and sales interval of the stated Madrid delivery period")
    if data[list(columns.values())].lt(0).any().any():
        raise ValueError("Qualifying sale revenue must be nonnegative for each enabled market")
    revenue = {market: float(data[column].sum()) for market, column in columns.items()}
    modeled = sum(float(costs.sale_tax(total, market)) for market, total in revenue.items())
    return {"first_delivery_date": first.isoformat(), "last_delivery_date": last.isoformat(),
            "rate": costs.revenue_tax_fraction, "qualifying_sales_eur_by_market": revenue,
            "statement_eur": float(amount), "modeled_eur": modeled, "difference_eur": float(amount - modeled)}


def energy_trade_totals(records, timeline):
    if "market" not in records or not records["market"].isin(ENERGY_MARKETS).all():
        raise ValueError("Energy trades must identify each market as DA, IDA1, IDA2, IDA3 or Continuous")
    totals = pd.DataFrame(0., index=timeline, columns=ENERGY_TRADE_FIELDS)
    by_market = {}
    for market in ENERGY_MARKETS:
        trades = interval_data(records.loc[records["market"].eq(market)], ENERGY_TRADE_FIELDS)
        missing, extra = len(timeline.difference(trades.index)), len(trades.index.difference(timeline))
        if missing or extra:
            raise ValueError(f"{market} energy trades have {missing} missing intervals and {extra} extra intervals")
        if not np.isfinite(trades.to_numpy()).all():
            raise ValueError(f"{market} energy trades need finite quantities, cash and fees")
        totals += trades
        amounts = trades.sum()
        by_market[market] = {**amounts.to_dict(), "net_trade_eur": float(amounts["trade_eur"] - amounts["fee_eur"])}
    return totals, by_market


def reconcile(actual, prices, costs, final_import_fee_eur_mwh, *, afrr=False, mfrr=False, counterfactual=None,
              revenue_tax_statement=None, required_period=None, energy_trades=None):
    if not isfinite(final_import_fee_eur_mwh) or final_import_fee_eur_mwh < 0:
        raise ValueError("The final scheduled import fee must be finite and nonnegative")
    if counterfactual is not None and not afrr:
        raise ValueError("A balancing comparison requires aFRR statement fields")
    if counterfactual is not None and mfrr:
        raise ValueError("The aFRR control comparison requires a statement without mFRR")
    extras = AFRR_VOLUMES + AFRR_STATEMENT if afrr else []
    if mfrr:
        extras = [*extras, *MFRR_VOLUMES, *MFRR_STATEMENT]
        if not afrr:
            extras.extend(("energy_market_eur", "imbalance_adjustment_mwh"))
    elif not afrr and energy_trades is not None:
        extras.append("energy_market_eur")
    calculate_profit = afrr or mfrr or energy_trades is not None
    subinterval_wear = calculate_profit and costs.high_power_wear_eur_mwh > 0 and "high_power_export_mwh" in actual
    if subinterval_wear:
        extras = [*extras, "high_power_export_mwh"]
    tax_columns = {market: f"qualifying_{market.lower()}_sale_eur" for market in costs.revenue_tax_markets
                   if revenue_tax_statement is not None}
    data = interval_data(actual, METER_FIELDS + STATEMENT_FIELDS + extras + list(tax_columns.values()))
    if required_period is not None:
        start, end = required_period
        if start > end:
            raise ValueError("The required delivery period must start on or before its end date")
        expected = delivery_quarters(start, end)
        if not data.index.equals(expected):
            missing = len(expected.difference(data.index))
            extra = len(data.index.difference(expected))
            raise ValueError(f"Delivery period {start} to {end} has {missing} missing intervals and {extra} extra intervals")
    nonnegative = ["imported_mwh", "exported_mwh", *(AFRR_VOLUMES if afrr else []),
                   *([*MFRR_VOLUMES, "mfrr_penalties_eur"] if mfrr else [])]
    if (data.empty or not np.isfinite(data.to_numpy()).all()
            or data[nonnegative].lt(0).any().any()):
        raise ValueError("Provide finite statement values and nonnegative meter and settlement volumes")
    tax = reconcile_revenue_tax(data, revenue_tax_statement, tax_columns, costs) if revenue_tax_statement is not None else None
    price_fields = PRICE_FIELDS + (AFRR_PRICES if afrr else []) + (MFRR_PRICES if mfrr else [])
    prices = interval_data(prices, price_fields).reindex(data.index)
    imported, exported = (data[field].to_numpy() for field in ("imported_mwh", "exported_mwh"))
    scheduled = data["scheduled_mwh"].to_numpy()
    if energy_trades is not None:
        trades, by_market = energy_trade_totals(energy_trades, data.index)
        scheduled = trades["settled_mwh"].to_numpy()
    estimated = energy_settlement(imported, exported, scheduled, prices["imbalance_up"], prices["imbalance_down"],
                                  costs, final_import_fee_eur_mwh,
                                  imbalance_adjustment_mwh=data["imbalance_adjustment_mwh"].to_numpy() if afrr or mfrr else 0.)
    charges = ["grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"]
    estimated["net_adjustment_eur"] = estimated["imbalance_eur"] - sum(estimated[name] for name in charges)
    data["net_adjustment_eur"] = data["imbalance_eur"] - data[charges].sum(axis=1)
    if afrr:
        capacity_up, capacity_down, activation_up, activation_down = (
            balancing_amount(data[volume], prices[price], price, "aFRR")
            for volume, price in zip(AFRR_VOLUMES, AFRR_PRICES, strict=True)
        )
        estimated["reserve_eur"] = capacity_up + capacity_down
        estimated["activation_eur"] = activation_up - activation_down
        estimated["net_afrr_eur"] = estimated["reserve_eur"] + estimated["activation_eur"] - data["afrr_penalties_eur"]
        data["net_afrr_eur"] = data["reserve_eur"] + data["activation_eur"] - data["afrr_penalties_eur"]
    if mfrr:
        for volume, price, cash in zip(MFRR_VOLUMES, MFRR_PRICES, MFRR_CASH, strict=True):
            estimated[cash] = balancing_amount(data[volume], prices[price], price, "mFRR")
        up, down = MFRR_CASH
        estimated["net_mfrr_eur"] = estimated[up] - estimated[down] - data["mfrr_penalties_eur"]
        data["net_mfrr_eur"] = data[up] - data[down] - data["mfrr_penalties_eur"]
    if calculate_profit:
        if subinterval_wear:
            high_power = data["high_power_export_mwh"].to_numpy()
            if np.any((high_power < 0) | (high_power > exported + 1e-7)):
                raise ValueError("Metered high-power export must be between zero and gross metered export")
        else:
            high_power = high_power_export(exported, .25, costs)
        data["wear_eur"] = exported * costs.wear_eur_mwh_discharged + high_power * costs.high_power_wear_eur_mwh
        data["net_profit_after_wear_eur"] = (data["energy_market_eur"] + data.get("net_afrr_eur", 0.) + data.get("net_mfrr_eur", 0.)
                                             + data["net_adjustment_eur"] - data["wear_eur"])
        extras = [*extras, "wear_eur", "net_profit_after_wear_eur"]
        if costs.high_power_wear_eur_mwh > 0:
            data["high_power_export_mwh"] = high_power
            extras.append("high_power_export_mwh")
    if energy_trades is not None:
        estimated["scheduled_mwh"] = scheduled
        estimated["energy_market_eur"] = trades["trade_eur"] - trades["fee_eur"]
        estimated["net_profit_after_wear_eur"] = (estimated["energy_market_eur"] + estimated.get("net_afrr_eur", 0.)
                                                  + estimated.get("net_mfrr_eur", 0.)
                                                  + estimated["net_adjustment_eur"] - data["wear_eur"])
    comparison = data[METER_FIELDS + [key for key in extras if key not in estimated] + list(tax_columns.values())].join(prices)
    if energy_trades is not None:
        comparison["energy_trade_gross_eur"] = trades["trade_eur"]
        comparison["energy_trade_fee_eur"] = trades["fee_eur"]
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
    if required_period is not None:
        summary["verified_delivery_period"] = {
            "first_delivery_date": start.isoformat(), "last_delivery_date": end.isoformat(), "timezone": str(MADRID),
        }
    if tax is not None:
        summary["revenue_tax"] = tax
    if energy_trades is not None:
        summary["energy_trades"] = {"by_market": by_market}
        if costs.high_power_wear_eur_mwh > 0:
            summary["energy_trades"]["power_wear_basis"] = ("metered subinterval energy" if subinterval_wear
                                                             else "quarter-hour average power estimate")
        if tax is not None:
            net = fields["net_profit_after_wear_eur"]
            actual_after_tax = net["statement"] - tax["statement_eur"]
            modeled_after_tax = net["modeled"] - tax["modeled_eur"]
            summary["energy_trades"]["net_profit_after_wear_and_revenue_tax_eur"] = {
                "statement": actual_after_tax, "modeled": modeled_after_tax, "difference": actual_after_tax - modeled_after_tax,
            }
    if afrr:
        summary["afrr"] = {name: float(data[name].sum()) for name in (
            "reserve_eur", "activation_eur", "afrr_penalties_eur", "net_afrr_eur", "net_profit_after_wear_eur",
        )}
        if costs.high_power_wear_eur_mwh > 0:
            summary["afrr"]["power_wear_basis"] = ("metered subinterval energy" if subinterval_wear
                                                   else "quarter-hour average power estimate")
        if tax is not None:
            summary["afrr"]["net_profit_after_wear_and_revenue_tax_eur"] = summary["afrr"]["net_profit_after_wear_eur"] - tax["statement_eur"]
        if counterfactual is not None:
            before_revenue_tax = bool(tax is not None or (costs.revenue_tax_fraction and costs.revenue_tax_markets))
            summary["afrr"]["energy_only_comparison"] = compare_control(data, counterfactual, before_revenue_tax=before_revenue_tax)
    if mfrr:
        summary["mfrr"] = {name: float(data[name].sum()) for name in (*MFRR_STATEMENT, "net_mfrr_eur")}
        if not afrr:
            profit = float(data["net_profit_after_wear_eur"].sum())
            summary["mfrr"]["net_profit_after_wear_eur"] = profit
            if tax is not None:
                summary["mfrr"]["net_profit_after_wear_and_revenue_tax_eur"] = profit - tax["statement_eur"]
    return comparison, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statement", type=Path, required=True, help="Normalized single-asset meter and settlement CSV")
    parser.add_argument("--prices", type=Path, required=True, help="Delivery-indexed imbalance prices CSV")
    parser.add_argument("--settings", type=Path, required=True, help="Saved auction run settings or a local asset config")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--afrr", action="store_true", help="Audit aFRR awards, energy payments and adjusted imbalance")
    parser.add_argument("--mfrr", action="store_true", help="Audit scheduled mFRR assignments, energy payments and adjusted imbalance")
    parser.add_argument("--counterfactual", type=Path, help="Energy-only interval profit CSV for the same asset and dates")
    parser.add_argument("--energy-trades", type=Path, help="Settled five-market quantities, trade cash and fees per delivery quarter")
    parser.add_argument("--revenue-tax-statement", type=Path, help="JSON with the asset's total tax and its Madrid delivery date range")
    parser.add_argument("--require-complete-period", nargs=2, type=date.fromisoformat, metavar=("FIRST", "LAST"),
                        help="Require all meter intervals for these inclusive Madrid delivery dates (YYYY-MM-DD)")
    args = parser.parse_args()
    ledger = args.output / "settlement_comparison.csv"
    report_path = args.output / "settlement_audit.json"
    inputs = {key: getattr(args, key) for key in ("statement", "prices", "settings", "counterfactual", "revenue_tax_statement", "energy_trades")
              if getattr(args, key) is not None}
    if {ledger.resolve(), report_path.resolve()} & {file.resolve() for file in inputs.values()}:
        parser.error("Choose an output folder that does not overwrite an input file")
    sources = {key: read_source(path) for key, path in inputs.items()}
    settings = json.loads(sources["settings"][0])
    assumptions = (settings.get("auction_assumptions") or settings.get("auction_stack", {}).get("assumptions")
                   or settings.get("ida1_assumptions") or {})
    if "costs" not in settings or "final_import_fee_eur_mwh" not in assumptions:
        parser.error("Provide saved costs and the explicit final_import_fee_eur_mwh rate in --settings")
    costs = TradingCosts(**settings["costs"])
    control = parse_csv_source(sources["counterfactual"][0], args.counterfactual) if args.counterfactual else None
    trades = parse_csv_source(sources["energy_trades"][0], args.energy_trades) if args.energy_trades else None
    tax = json.loads(sources["revenue_tax_statement"][0]) if args.revenue_tax_statement else None
    if args.revenue_tax_statement and not isinstance(tax, dict):
        parser.error("The revenue tax statement must be a JSON object")
    try:
        intervals, summary = reconcile(parse_csv_source(sources["statement"][0], args.statement),
                                       parse_csv_source(sources["prices"][0], args.prices), costs,
                                       assumptions["final_import_fee_eur_mwh"], afrr=args.afrr, mfrr=args.mfrr, counterfactual=control,
                                       revenue_tax_statement=tax, required_period=args.require_complete_period, energy_trades=trades)
    except ValueError as error:
        parser.error(str(error))
    summary["input_sha256"] = {key: fingerprint for key, (_, fingerprint) in sources.items()}
    ledger_bytes = intervals.to_csv(index_label="delivery_utc").encode("utf-8")
    summary["comparison_sha256"] = hashlib.sha256(ledger_bytes).hexdigest()
    report = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(ledger, ledger_bytes)
    atomic_write(report_path, report.encode("utf-8"))
    print(report)


if __name__ == "__main__":
    main()
