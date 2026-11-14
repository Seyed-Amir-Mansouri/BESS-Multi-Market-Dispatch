"""Audit modeled intraday fills against records from the same submitted orders."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .market import MADRID, Market
from .omie import atomic_write

MARKETS = (Market.IDA1, Market.IDA2, Market.IDA3)
KEYS = ["market", "delivery_utc"]
VALUES = ["submitted_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur"]
MATCHED = "Same submitted order"


def normalize(records):
    missing = set(KEYS + VALUES).difference(records.columns)
    if missing:
        raise ValueError(f"Missing order fields: {', '.join(sorted(missing))}")
    data = records[KEYS + VALUES].copy()
    if not data["market"].isin(MARKETS).all():
        raise ValueError("Order market must be IDA1, IDA2 or IDA3")
    stamps = data["delivery_utc"].astype("string")
    if not stamps.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", case=False, na=False).all():
        raise ValueError("Delivery timestamps must include UTC or an explicit offset")
    data["delivery_utc"] = pd.to_datetime(stamps, utc=True, format="mixed")
    if data.duplicated(KEYS).any():
        raise ValueError("Provide at most one submitted order per auction and UTC delivery interval")
    data[VALUES] = data[VALUES].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(data[VALUES].to_numpy()).all() or data["submitted_mw"].eq(0).any():
        raise ValueError("Every submitted order needs finite prices, sizes, cash and fees")
    for market, rows in data.groupby("market"):
        product = Market(market)
        days = rows["delivery_utc"].dt.tz_convert(MADRID).dt.date
        for day, periods in rows.groupby(days):
            eligible = product.eligible_periods(day)
            if not periods["delivery_utc"].isin(eligible.values()).all():
                raise ValueError(f"{market} has an ineligible delivery interval on {day}")
            hours = product.duration(day).total_seconds() / 3600
            submitted, filled = periods["submitted_mw"], periods["filled_mwh"]
            if (filled.abs() > submitted.abs() * hours + 1e-7).any() or (filled * submitted < -1e-7).any():
                raise ValueError(f"{market} fill exceeds its submitted size or has the wrong sign on {day}")
    return data


def modeled_orders(dispatch, strategy, stage=None):
    if "stage" in dispatch and stage is None:
        raise ValueError("Select --stage for a replay with multiple auction stages")
    selected = dispatch.loc[dispatch["strategy"].eq(strategy)]
    if stage is not None:
        if "stage" not in selected:
            raise ValueError("This replay has no stage column")
        selected = selected.loc[selected["stage"].eq(stage)]
    if selected.empty or selected["delivery_utc"].duplicated().any():
        raise ValueError("Select a strategy and stage with one row per delivery interval")
    orders = []
    for market in MARKETS:
        prefix = market.lower()
        columns = [f"{prefix}_{field}" for field in ("bid_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur")]
        if columns[0] in selected:
            bids = selected[columns[0]].fillna(0).ne(0)
            orders.append(selected.loc[bids, ["delivery_utc", *columns]].rename(
                columns=dict(zip(columns, VALUES, strict=True)),
            ).assign(market=market))
    return pd.concat(orders, ignore_index=True) if orders else pd.DataFrame(columns=KEYS + VALUES)


def reconcile(modeled, actual):
    same = normalize(modeled).merge(normalize(actual), on=KEYS, how="outer", validate="one_to_one",
                                    suffixes=("_modeled", "_actual"), indicator=True)
    equal_order = np.isclose(same["submitted_mw_modeled"], same["submitted_mw_actual"], rtol=0, atol=1e-6) & np.isclose(
        same["limit_eur_mwh_modeled"], same["limit_eur_mwh_actual"], rtol=0, atol=1e-6,
    )
    same["comparison"] = np.select(
        [same["_merge"].eq("left_only"), same["_merge"].eq("right_only"), equal_order],
        ["Missing operator order", "Operator order only", MATCHED], default="Different submitted order",
    )
    match = same["comparison"].eq(MATCHED)
    same["absolute_fill_error_mwh"] = (same["filled_mwh_modeled"] - same["filled_mwh_actual"]).abs().where(match)
    for suffix in ("modeled", "actual"):
        same[f"net_trade_eur_{suffix}"] = same[f"trade_eur_{suffix}"] - same[f"fee_eur_{suffix}"]
    same["net_trade_difference_eur"] = (same["net_trade_eur_actual"] - same["net_trade_eur_modeled"]).where(match)
    values = same.loc[match]
    counts = {str(label): int(count) for label, count in same["comparison"].value_counts().items()}
    summary = {"order_counts": counts, "matched_orders": len(values), "matched_results": None}
    if not values.empty:
        summary["matched_results"] = {
            "modeled_filled_mwh": float(values["filled_mwh_modeled"].abs().sum()),
            "actual_filled_mwh": float(values["filled_mwh_actual"].abs().sum()),
            "absolute_fill_error_mwh": float(values["absolute_fill_error_mwh"].sum()),
            "modeled_net_trade_eur": float(values["net_trade_eur_modeled"].sum()),
            "actual_net_trade_eur": float(values["net_trade_eur_actual"].sum()),
        }
    return same.drop(columns="_merge").sort_values(KEYS), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Interval dispatch CSV from a replay")
    parser.add_argument("--orders", type=Path, required=True, help="Normalized operator order and settlement CSV")
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--stage")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = modeled_orders(pd.read_csv(args.model), args.strategy, args.stage)
    orders, summary = reconcile(model, pd.read_csv(args.orders))
    ledger = args.output / "order_comparison.csv"
    report_path = args.output / "execution_audit.json"
    if {ledger.resolve(), report_path.resolve()} & {args.model.resolve(), args.orders.resolve()}:
        parser.error("Choose an output folder that does not overwrite an input file")
    atomic_write(ledger, orders.to_csv(index=False).encode("utf-8"))
    report = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(report_path, report.encode("utf-8"))
    print(report)


if __name__ == "__main__":
    main()
