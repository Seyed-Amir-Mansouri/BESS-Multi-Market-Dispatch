"""Audit day-ahead positions and modeled intraday fills against operator records."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .market import MADRID, Market
from .market_inputs import parse_csv_source, read_source
from .omie import atomic_write

MARKETS = (Market.IDA1, Market.IDA2, Market.IDA3)
KEYS = ["market", "delivery_utc"]
CONTINUOUS_KEYS = ["delivery_utc", "decision_utc"]
VALUES = ["submitted_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur"]
MATCHED = "Same submitted order"
DAY_AHEAD_VALUES = ["settled_mwh", "trade_eur"]
FILL_TIMES = ["first_fill_utc", "last_fill_utc"]


def timestamps(values):
    stamps = values.astype("string")
    if not stamps.str.contains(r"(?:Z|[+-]\d{2}:\d{2})$", case=False, na=False).all():
        raise ValueError(f"{values.name} timestamps must include UTC or an explicit offset")
    return pd.to_datetime(stamps, utc=True, format="mixed")


def order_fields(records, columns):
    missing = set(columns + VALUES).difference(records.columns)
    if missing:
        raise ValueError(f"Missing order fields: {', '.join(sorted(missing))}")
    data = records[columns + VALUES].copy()
    data[VALUES] = data[VALUES].apply(pd.to_numeric, errors="raise").astype(float)
    if not np.isfinite(data[VALUES].to_numpy()).all() or data["submitted_mw"].eq(0).any():
        raise ValueError("Every submitted order needs finite prices, sizes, cash and fees")
    return data


def check_fill(data, hours, label):
    submitted, filled = data["submitted_mw"], data["filled_mwh"]
    if (filled.abs() > submitted.abs() * hours + 1e-7).any() or (filled * submitted < -1e-7).any():
        raise ValueError(f"{label} fill exceeds its submitted size or has the wrong sign")


def normalize(records):
    data = order_fields(records, KEYS)
    if not data["market"].isin(MARKETS).all():
        raise ValueError("Order market must be IDA1, IDA2 or IDA3")
    data["delivery_utc"] = timestamps(data["delivery_utc"])
    if data.duplicated(KEYS).any():
        raise ValueError("Provide at most one submitted order per auction and UTC delivery interval")
    for market, rows in data.groupby("market"):
        product = Market(market)
        days = rows["delivery_utc"].dt.tz_convert(MADRID).dt.date
        for day, periods in rows.groupby(days):
            eligible = product.eligible_periods(day)
            if not periods["delivery_utc"].isin(eligible.values()).all():
                raise ValueError(f"{market} has an ineligible delivery interval on {day}")
            hours = product.duration(day).total_seconds() / 3600
            check_fill(periods, hours, f"{market} on {day}")
    return data


def normalize_continuous(records, *, require_fill_times=False):
    records = records.reset_index(drop=True)
    columns = [*CONTINUOUS_KEYS, "expiry_utc"]
    data = order_fields(records, columns)
    for column in columns:
        data[column] = timestamps(data[column])
    if data.duplicated(CONTINUOUS_KEYS).any():
        raise ValueError("Provide one continuous order per decision and UTC delivery interval")
    delivery = data["delivery_utc"]
    if not delivery.eq(delivery.dt.floor("15min")).all():
        raise ValueError("Continuous products must begin on a quarter-hour")
    if not (data["decision_utc"].lt(data["expiry_utc"]) & data["expiry_utc"].le(delivery)).all():
        raise ValueError("Continuous expiry must follow the decision and occur by delivery")
    check_fill(data, 0.25, "Continuous")
    present = set(FILL_TIMES).intersection(records.columns)
    if require_fill_times or present:
        if present != set(FILL_TIMES):
            raise ValueError("Provide both first_fill_utc and last_fill_utc for the continuous fill audit")
        filled = data["filled_mwh"].ne(0.)
        if records.loc[~filled, FILL_TIMES].notna().any().any():
            raise ValueError("Continuous orders with zero fills must leave fill timestamps blank")
        for column in FILL_TIMES:
            data[column] = timestamps(records.loc[filled, column]).reindex(data.index)
        executed = data.loc[filled]
        if not (executed["decision_utc"].le(executed["first_fill_utc"])
                & executed["first_fill_utc"].le(executed["last_fill_utc"])
                & executed["last_fill_utc"].lt(executed["expiry_utc"])).all():
            raise ValueError("Continuous fills must be ordered and occur from the decision up to, but before, expiry")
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


def reconcile(modeled, actual, *, continuous=False, require_fill_times=False):
    if require_fill_times and not continuous:
        raise ValueError("Fill timestamps apply to continuous orders")
    keys = CONTINUOUS_KEYS if continuous else KEYS
    model = normalize_continuous(modeled) if continuous else normalize(modeled)
    operator = normalize_continuous(actual, require_fill_times=require_fill_times) if continuous else normalize(actual)
    same = model.merge(operator, on=keys, how="outer", validate="one_to_one",
                               suffixes=("_modeled", "_actual"), indicator=True)
    equal_order = np.isclose(same["submitted_mw_modeled"], same["submitted_mw_actual"], rtol=0, atol=1e-6) & np.isclose(
        same["limit_eur_mwh_modeled"], same["limit_eur_mwh_actual"], rtol=0, atol=1e-6,
    )
    if continuous:
        equal_order &= same["expiry_utc_modeled"].eq(same["expiry_utc_actual"])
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
    if continuous:
        summary["operator_fill_timing"] = {
            "timestamps_supplied": all(name in operator for name in FILL_TIMES),
            "filled_orders": int(operator["filled_mwh"].ne(0.).sum()),
            "orders_with_checked_timestamps": int(operator["first_fill_utc"].notna().sum()) if "first_fill_utc" in operator else 0,
        }
    if not values.empty:
        summary["matched_results"] = {
            "modeled_filled_mwh": float(values["filled_mwh_modeled"].abs().sum()),
            "actual_filled_mwh": float(values["filled_mwh_actual"].abs().sum()),
            "absolute_fill_error_mwh": float(values["absolute_fill_error_mwh"].sum()),
            "modeled_net_trade_eur": float(values["net_trade_eur_modeled"].sum()),
            "actual_net_trade_eur": float(values["net_trade_eur_actual"].sum()),
        }
    return same.drop(columns="_merge").sort_values(keys), summary


def day_ahead_positions(dispatch, strategy):
    selected = dispatch.loc[dispatch["strategy"].eq(strategy)]
    if "stage" in selected:
        selected = selected.loc[selected["stage"].eq("Day-ahead only")]
    elif strategy != "Day-ahead only":
        raise ValueError("Use the Day-ahead only strategy when the replay has no separate day-ahead stage")
    if selected.empty:
        raise ValueError("Select a strategy with a day-ahead-only dispatch")
    fields = ["delivery_utc", "scheduled_mwh", "da_trade_eur"]
    if missing := set(fields).difference(selected.columns):
        raise ValueError(f"Missing day-ahead replay fields: {', '.join(sorted(missing))}")
    return selected[fields].rename(
        columns={"scheduled_mwh": "settled_mwh", "da_trade_eur": "trade_eur"},
    )


def normalize_day_ahead(records, *, include_submissions=False):
    values = [*DAY_AHEAD_VALUES, "submitted_mwh"] if include_submissions else DAY_AHEAD_VALUES
    columns = ["delivery_utc", *values]
    if missing := set(columns).difference(records.columns):
        raise ValueError(f"Missing day-ahead fields: {', '.join(sorted(missing))}")
    data = records[columns].reset_index(drop=True)
    data["delivery_utc"] = timestamps(data["delivery_utc"])
    data[values] = data[values].apply(pd.to_numeric, errors="raise").astype(float)
    if data.duplicated("delivery_utc").any() or not np.isfinite(data[values].to_numpy()).all():
        raise ValueError("Provide unique day-ahead delivery intervals with finite energy and cash")
    if include_submissions:
        submitted, settled = data["submitted_mwh"], data["settled_mwh"]
        if (settled.abs() > submitted.abs() + 1e-7).any() or ((settled.abs() > 1e-7) & (settled * submitted < 0)).any():
            raise ValueError("Day-ahead fill exceeds its submitted energy or has the wrong sign")
    days = data["delivery_utc"].dt.tz_convert(MADRID).dt.date
    for day, rows in data.groupby(days):
        if not rows["delivery_utc"].isin(Market.DAY_AHEAD.periods(day)).all():
            raise ValueError(f"Day-ahead has an ineligible delivery interval on {day}")
    return data


def operator_fill_summary(actual):
    submitted = actual["submitted_mwh"]
    active = submitted.abs().gt(1e-7)
    fills = (actual["settled_mwh"].abs() / submitted.abs().where(active)).clip(upper=1.)
    stats = {}
    for side, use in (("buy", submitted.lt(-1e-7)), ("sell", submitted.gt(1e-7))):
        selected = fills[use]
        stats[side] = {"submitted_intervals": len(selected),
                       "zero_fill_intervals": int(actual.loc[use, "settled_mwh"].abs().le(1e-7).sum()),
                       "minimum_fraction": float(selected.min()) if len(selected) else None,
                       "volume_weighted_fraction": float(np.average(selected, weights=submitted[use].abs())) if len(selected) else None}

    daily_minima = []
    dates = actual["delivery_utc"].dt.tz_convert(MADRID).dt.date
    for day, rows in actual.groupby(dates):
        if len(rows) == len(Market.DAY_AHEAD.periods(day)) and active.loc[rows.index].any():
            daily_minima.append(float(fills.loc[rows.index].min()))
    stats["complete_days_with_orders"] = len(daily_minima)
    stats["minimum_daily_fill_fraction_p05"] = float(np.quantile(daily_minima, .05)) if daily_minima else None
    return fills, stats


def reconcile_day_ahead(modeled, actual, *, required_period=None):
    actual = normalize_day_ahead(actual, include_submissions="submitted_mwh" in actual)
    modeled = normalize_day_ahead(modeled)
    if required_period is not None:
        first, last = required_period
        if first > last:
            raise ValueError("The required delivery period must start on or before its end date")
        expected = pd.DatetimeIndex([period for day in pd.date_range(first, last)
                                     for period in Market.DAY_AHEAD.periods(day.date())])
        for name, intervals in (("Modeled", modeled), ("Operator", actual)):
            reported = pd.DatetimeIndex(intervals["delivery_utc"])
            missing, extra = len(expected.difference(reported)), len(reported.difference(expected))
            if missing or extra:
                raise ValueError(f"{name} day-ahead period {first} to {last} has {missing} missing intervals and {extra} extra intervals")
    fill_summary = None
    if "submitted_mwh" in actual:
        fills, fill_summary = operator_fill_summary(actual)
        actual = actual.assign(operator_fill_fraction=fills)
    rows = modeled.merge(actual, on="delivery_utc", how="outer",
                                              suffixes=("_modeled", "_actual"), indicator=True, validate="one_to_one")
    rows["comparison"] = rows.pop("_merge").map({
        "left_only": "Missing operator interval", "right_only": "Operator interval only", "both": "Both sides reported",
    })
    matched = rows["comparison"].eq("Both sides reported")
    matched_count = int(matched.sum())
    counts = rows["comparison"].value_counts()
    totals = {} if matched_count else None
    summary = {"market": "DA", "interval_counts": {key: int(count) for key, count in counts.items()},
               "matched_intervals": matched_count, "matched_results": totals}
    if required_period is not None:
        summary["verified_delivery_period"] = {"first_delivery_date": first.isoformat(), "last_delivery_date": last.isoformat(),
                                               "timezone": str(MADRID)}
    if fill_summary is not None:
        summary["operator_fills"] = fill_summary
    for field in DAY_AHEAD_VALUES:
        modeled_values, actual_values = rows[f"{field}_modeled"], rows[f"{field}_actual"]
        difference = actual_values - modeled_values
        rows[f"{field}_difference"] = difference
        if totals is not None:
            totals[field] = {
                "modeled": float(modeled_values[matched].sum()), "actual": float(actual_values[matched].sum()),
                "difference": float(difference.sum()), "total_absolute_error": float(difference.abs().sum()),
            }
    return rows.sort_values("delivery_utc"), summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Replay dispatch CSV, or rolling orders CSV with --continuous")
    parser.add_argument("--orders", type=Path, required=True, help="Normalized operator order or day-ahead settlement CSV")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--continuous", action="store_true", help="Compare continuous quarter-hour orders")
    mode.add_argument("--day-ahead", action="store_true", help="Compare day-ahead cleared quantities and gross energy cash")
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--stage")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-fill-timestamps", action="store_true", help="Require operator fill timestamps with --continuous")
    parser.add_argument("--require-complete-period", nargs=2, type=date.fromisoformat, metavar=("FIRST", "LAST"),
                        help="Require the full Madrid delivery timeline with --day-ahead")
    args = parser.parse_args()
    if args.require_fill_timestamps and not args.continuous:
        parser.error("--require-fill-timestamps requires --continuous")
    if args.require_complete_period and not args.day_ahead:
        parser.error("--require-complete-period requires --day-ahead")
    replay_bytes, replay_hash = read_source(args.model)
    actual_bytes, actual_hash = read_source(args.orders)
    replay = parse_csv_source(replay_bytes, args.model)
    actual = parse_csv_source(actual_bytes, args.orders)
    if (args.continuous or args.day_ahead) and args.stage is not None:
        parser.error("--stage applies to intraday auction orders")
    if args.day_ahead:
        orders, summary = reconcile_day_ahead(day_ahead_positions(replay, args.strategy), actual,
                                              required_period=args.require_complete_period)
    elif args.continuous:
        model = replay.loc[replay["strategy"].eq(args.strategy)].rename(columns={"bid_mw": "submitted_mw"})
        if model.empty:
            parser.error("Select a strategy with continuous orders")
        orders, summary = reconcile(model, actual, continuous=True, require_fill_times=args.require_fill_timestamps)
    else:
        orders, summary = reconcile(modeled_orders(replay, args.strategy, args.stage), actual)
    ledger = args.output / "order_comparison.csv"
    report_path = args.output / "execution_audit.json"
    if {ledger.resolve(), report_path.resolve()} & {args.model.resolve(), args.orders.resolve()}:
        parser.error("Choose an output folder that does not overwrite an input file")
    summary["input_sha256"] = {"model": replay_hash, "orders": actual_hash}
    atomic_write(ledger, orders.to_csv(index=False).encode("utf-8"))
    report = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(report_path, report.encode("utf-8"))
    print(report)


if __name__ == "__main__":
    main()
