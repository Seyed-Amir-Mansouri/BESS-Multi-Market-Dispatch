"""Replay late battery recovery orders against timestamped OMIE transactions."""

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import STACK_LABELS, settle
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .ida1 import AuctionAssumptions, scheduled_dispatch
from .market import MADRID, continuous_gate
from .omie import atomic_write

CONTINUOUS = "Day-ahead + IDA1 + IDA2 + IDA3 + continuous recovery"
CONTRACT = re.compile(r"(\d{8} \d{2}:\d{2})-(\d{8} \d{2}:\d{2})")
TRADE_NUMBER = re.compile(r"[+-]?(?:\d+|\d{1,3}(?:\.\d{3})+)(?:,\d+)?")
SPAIN = "10YES-REE------0"


@dataclass(frozen=True)
class ContinuousAssumptions:
    fee_eur_mwh: float = 0.1
    opposing_volume_share: float = 0.01
    quote_buffer_eur_mwh: float = 3.0
    slippage_eur_mwh: float = 2.0

    def __post_init__(self):
        if (not 0 < self.opposing_volume_share <= 1
                or not all(isfinite(value) and value >= 0 for value in
                           (self.fee_eur_mwh, self.quote_buffer_eur_mwh, self.slippage_eur_mwh))):
            raise ValueError("Continuous assumptions require a positive volume share and finite nonnegative fees and prices")


def recovery_windows(timeline, *, near_gate=False):
    if near_gate:
        windows = []
        for delivery in reversed(timeline[-4:]):
            close = pd.Timestamp(continuous_gate(delivery))
            end = min(close, windows[-1][0]) if windows else close
            windows.append((end - pd.Timedelta(minutes=10), end))
        return windows[::-1]
    # Place orders in the afternoon, after IDA3 and before either continuous gate regime.
    return [(t - pd.Timedelta(hours=6), t - pd.Timedelta(minutes=350)) for t in timeline[-4:]]


def read_trades(path, timeline_by_day, *, near_gate=False):
    names = {}
    with ZipFile(path) as book:
        for entry in book.namelist():
            match = re.fullmatch(r"trades_(\d{8})\.(\d+)", entry)
            if match:
                day, version = match.groups()
                if day not in names or int(version) > names[day][0]:
                    names[day] = int(version), entry
        for day, timeline in timeline_by_day.items():
            date_code = day.strftime("%Y%m%d")
            if date_code not in names:
                continue
            expected = {(t.tz_convert(MADRID).strftime("%Y%m%d %H:%M"),
                         (t + pd.Timedelta(minutes=15)).tz_convert(MADRID).strftime("%Y%m%d %H:%M")): t
                        for t in timeline[-4:]}
            windows = dict(zip(timeline[-4:], recovery_windows(timeline, near_gate=near_gate), strict=True))
            trades = {t: [] for t in windows}
            lines = book.read(names[date_code][1]).decode("latin-1").splitlines()
            if len(lines) < 3 or not lines[2].startswith("Fecha;Contrato;"):
                raise ValueError(f"Unexpected OMIE transaction format for {date_code}")
            for line in lines[3:]:
                if not line.strip("* ;"):
                    continue
                fields = line.rstrip(";").split(";")
                if len(fields) != 11:
                    raise ValueError(f"Malformed transaction row for {date_code}")
                contract = CONTRACT.fullmatch(fields[1])
                if not contract or contract.groups() not in expected or fields[4] != SPAIN or fields[7] != SPAIN:
                    continue
                delivery = expected[contract.groups()]
                # The late windows are away from the ambiguous local clock-change hour.
                clock = fields[10][11:]
                start, end = windows[delivery]
                if not start.tz_convert(MADRID).strftime("%H:%M:%S") <= clock < end.tz_convert(MADRID).strftime("%H:%M:%S"):
                    continue
                stamp = pd.to_datetime(fields[10], format="%d/%m/%Y %H:%M:%S").tz_localize(MADRID).tz_convert("UTC")
                if start <= stamp < end:
                    raw = fields[8:10]
                    if not all(TRADE_NUMBER.fullmatch(value) for value in raw):
                        raise ValueError(f"Invalid OMIE price or volume in {date_code}")
                    price, power = (float(value.replace(".", "").replace(",", ".")) for value in raw)
                    if not np.isfinite([price, power]).all() or power <= 0:
                        raise ValueError(f"Invalid OMIE price or volume for {date_code}")
                    trades[delivery].append((stamp, price, power))
            yield day, trades


def execute_order(trades, offer, limit, share, slippage):
    """Use a small fraction of qualifying traded MW and settle at the order limit."""
    if not offer:
        return 0.0
    sign = np.sign(offer)
    volume_mw = sum(power for _, price, power in trades if sign * (price - limit) >= slippage)
    filled_mw = np.floor(min(abs(offer), volume_mw * share) * 10 + 1e-7) / 10
    return sign * filled_mw * 0.25


def recover(rows, trades, battery, costs, assumptions, solver, limit_buffer, share, slippage, *, near_gate=False):
    schedule = rows["scheduled_mwh"].to_numpy(copy=True)
    da = rows["da_trade_eur"].to_numpy()
    da_net = schedule - sum(rows[f"ida{i}_filled_mwh"].to_numpy() for i in (1, 2, 3))
    if not np.allclose(da, da_net * rows["price_eur_mwh"]):
        raise ValueError("Auction ledger does not reconcile against day-ahead trade cash")
    cash = sum((rows[f"ida{i}_trade_eur"] - rows[f"ida{i}_fee_eur"]).to_numpy() for i in (1, 2, 3))
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    hours = np.full(len(schedule), 0.25)
    fills, trade, fee = (np.zeros(len(schedule)) for _ in range(3))
    orders, limits = np.zeros(len(schedule)), np.full(len(schedule), np.nan)
    result_verified = pd.to_datetime(rows["ida3_position_known_at"].iloc[0], utc=True)
    pending = rows[[f"ida{i}_bid_mw" for i in (1, 2, 3)]].ne(0).any().any()
    windows = recovery_windows(timeline, near_gate=near_gate)
    first_period = int(timeline.searchsorted(windows[-1][1]))
    past_correction = rows["deviation_mwh"].iloc[:first_period].ne(0).any()
    for i, (start, _) in zip(range(len(rows) - 4, len(rows)), windows, strict=True):
        if past_correction:
            break
        if pending and (pd.isna(result_verified) or result_verified >= start):
            continue
        physical = scheduled_dispatch(schedule, hours, battery, solver)
        error = battery.target_soc_mwh - physical.soc_mwh[-1]
        change = physical.imported_mwh[i] * battery.charge_efficiency - physical.exported_mwh[i] / battery.discharge_efficiency
        if error > 0:
            shift = max(0, min(error, battery.import_mw * 0.25 * battery.charge_efficiency - change,
                               battery.usable_mwh - physical.soc_mwh[i:].max()))
        else:
            shift = -max(0, min(-error, change + battery.export_mw * 0.25 / battery.discharge_efficiency,
                                physical.soc_mwh[i:].min()))
        new_change = change + shift
        target = -new_change / battery.charge_efficiency if new_change >= 0 else -new_change * battery.discharge_efficiency
        increment = target - schedule[i]
        offered = np.sign(increment) * np.floor(abs(increment) * 40 + 1e-7) / 10
        if not offered:
            continue
        limit = np.round(rows["price_eur_mwh"].iloc[i] - np.sign(offered) * limit_buffer, 2)
        orders[i], limits[i] = offered, limit
        fills[i] = execute_order(trades[timeline[i]], offered, limit, share, slippage)
        schedule[i] += fills[i]
        trade[i] = fills[i] * limit
        fee[i] = abs(fills[i]) * assumptions.fee_eur_mwh
    if not np.any(fills):
        return rows.assign(strategy=CONTINUOUS, continuous_bid_mw=orders, continuous_limit_eur_mwh=limits,
                           continuous_filled_mwh=fills, continuous_trade_eur=trade, continuous_fee_eur=fee)
    result = settle(rows, da_net, schedule, cash + trade - fee, battery, costs, assumptions, solver, first_period)
    return rows.assign(**result, strategy=CONTINUOUS, continuous_bid_mw=orders, continuous_limit_eur_mwh=limits,
                       continuous_filled_mwh=fills, continuous_trade_eur=trade, continuous_fee_eur=fee)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/continuous/trades_202608.zip"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/auction_stack_development"))
    parser.add_argument("--output", type=Path, default=Path("runs/continuous_august"))
    parser.add_argument("--limit-buffer", type=float, default=20.0)
    parser.add_argument("--share", type=float, default=0.01)
    parser.add_argument("--slippage", type=float, default=2.0)
    parser.add_argument("--near-gate", action="store_true", help="Replay the last four orders closer to the continuous close")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    if (args.output.resolve() == args.baseline.resolve() or not 0 < args.share <= 1
            or not all(np.isfinite(k) and k >= 0 for k in (args.limit_buffer, args.slippage))):
        parser.error("Provide distinct run folders, a positive volume share, and nonnegative price settings")
    settings = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    assumptions = AuctionAssumptions(**settings["auction_stack"]["assumptions"])
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    solver = make_solver(args.solver)
    data = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    days = {day: rows.reset_index(drop=True) for day, rows in data.loc[data["strategy"].eq(STACK_LABELS[-1])]
            .sort_values("delivery_utc").groupby("date")}
    timelines = {day: pd.DatetimeIndex(rows["delivery_utc"]) for day, rows in days.items()}
    results = []
    for day, trades in read_trades(args.archive, timelines, near_gate=args.near_gate):
        results.append(recover(days[day], trades, battery_for_delivery(battery, days[day]), costs, assumptions, solver,
                               args.limit_buffer, args.share, args.slippage, near_gate=args.near_gate))
    if not results:
        raise ValueError("The transaction archive contains no overlapping auction days")
    recovered = pd.concat(results, ignore_index=True)
    output = pd.concat([data.loc[data["date"].isin(recovered["date"])], recovered], ignore_index=True)
    settings["test_start"], settings["test_end"] = recovered["date"].min().date().isoformat(), recovered["date"].max().date().isoformat()
    settings["market"] = "Auctions and continuous recovery"
    settings["auction_stack"]["strategies"].insert(0, CONTINUOUS)
    settings["auction_stack"].pop("day_ahead_oracle_eur", None)
    settings["auction_stack"].pop("auction_oracle_eur", None)
    settings["continuous_recovery"] = {"archive": args.archive.name, "sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                                      "volume_share": args.share, "limit_buffer_eur_mwh": args.limit_buffer,
                                      "price_buffer_eur_mwh": args.slippage, "days": len(results),
                                      "order_timing": "Near continuous close" if args.near_gate else "Afternoon"}
    atomic_write(args.output / "dispatch.csv", output.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(settings, indent=2).encode("utf-8"))
    print(output.groupby("strategy")["net_eur"].sum().round(2).to_string())
    print(f"Continuous recovery covered {len(results)} delivery days with {recovered['continuous_filled_mwh'].abs().sum():.2f} MWh filled.")


if __name__ == "__main__":
    main()
