"""Review continuous-market orders against a timestamped displayed book."""

import json
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from math import isfinite
from time import perf_counter

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.continuous import ContinuousAssumptions
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import PRICE_CEILING, PRICE_FLOOR, BidEconomics, make_bids, scheduled_dispatch
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.reserve_commitment import charge_change

from .intraday import (
    EPSILON, INTRADAY, POSITION_FIELDS, QUARTER_HOURS, fill_envelope, incremental_cash, operating_bounds,
    owner_terms, position_snapshot, recovery_index, reserve_obligation,
)
from .schedule import read_schedule, utc_timestamp


WORKING = ["pending_buy_mw", "pending_sell_mw"]
BOOK = ["bid_eur_mwh", "ask_eur_mwh", "bid_mw", "ask_mw"]
OUTCOMES = ((True, True), (True, False), (False, True), (False, False))
MARKET = "Continuous"


def session(day, snapshot):
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    gates = [pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") for market in INTRADAY]
    closes = pd.Timestamp(continuous_gate(timeline[-1])).tz_convert("UTC")
    if Market.DAY_AHEAD.duration(day) != pd.Timedelta(hours=QUARTER_HOURS) or not gates[0] <= snapshot < closes:
        raise ValueError("The snapshot must be within the quarter-hour continuous trading day")
    timeline = timeline[timeline > snapshot]
    last_gate = max(gate for gate in gates if gate <= snapshot)
    reserve_receipt = pd.Timestamp(afrr_capacity_times(day)[1]).tz_convert("UTC")
    next_pause = min([closes, timeline[0], *(gate for gate in [*gates, reserve_receipt] if gate > snapshot)])
    confirm_after = max(last_gate, reserve_receipt) if reserve_receipt <= snapshot else last_gate
    return timeline, last_gate, next_pause, confirm_after


def books_at(payload, day, timeline, last_gate, snapshot, max_age):
    source = json.loads(payload)
    received, reopened = (utc_timestamp(source[field]) for field in ("received_utc", "reopened_utc"))
    if (source["delivery_date"] != day.isoformat() or source["trading_state"] != "open"
            or not last_gate <= reopened <= received < snapshot):
        raise ValueError("Use a timestamped open book after the latest auction gate and before the snapshot")
    if snapshot - received >= pd.Timedelta(seconds=max_age):
        raise ValueError("The displayed book is stale")
    premiums = np.array(source["recovery_premiums_eur_mwh"], dtype=float)
    if premiums.shape != (2,) or not np.isfinite(premiums).all() or (premiums < 0.).any():
        raise ValueError("Supply finite nonnegative deficit and surplus recovery premiums")
    book = pd.DataFrame(source["quotes"], columns=["delivery_utc", *BOOK])
    book["delivery_utc"] = book.delivery_utc.map(utc_timestamp)
    valid_day = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    if book.delivery_utc.duplicated().any() or not book.delivery_utc.isin(valid_day).all():
        raise ValueError("Book quotes need unique delivery quarters within the selected day")
    rows = book.set_index("delivery_utc")[BOOK].apply(pd.to_numeric, errors="raise").reindex(timeline)
    rows[["bid_mw", "ask_mw"]] = rows[["bid_mw", "ask_mw"]].fillna(0.)
    check_book(rows)
    return rows, premiums, received, reopened


def check_book(rows):
    depth = rows[["bid_mw", "ask_mw"]].to_numpy(dtype=float)
    prices = rows[["bid_eur_mwh", "ask_eur_mwh"]].to_numpy(dtype=float)
    posted = prices[depth > 0.]
    both = (depth > 0.).all(axis=1)
    if (not np.isfinite(depth).all() or (depth < 0.).any() or not np.isfinite(posted).all()
            or np.isinf(prices).any() or ((posted < PRICE_FLOOR) | (posted > PRICE_CEILING)).any()
            or (prices[both, 0] > prices[both, 1]).any()):
        raise ValueError("Displayed depth needs finite prices, nonnegative quantities and a non-crossed book")


def quote_caps(book, pending, rules, eligible):
    available = book[["ask_mw", "bid_mw"]].to_numpy(dtype=float).copy()
    available[~eligible] = 0.
    # Prevent a new order from crossing any working order on the other side.
    available[pending[:, ::-1] > 0.] = 0.
    return np.floor(available * rules.opposing_volume_share * 10 + 1e-7) / 10


def continuous_economics(book, caps, rules, costs, asset, da, premiums):
    asks = book.ask_eur_mwh.fillna(0.).to_numpy(dtype=float)
    bids = book.bid_eur_mwh.fillna(0.).to_numpy(dtype=float)
    buy_limit = np.clip(np.round(asks + rules.slippage_eur_mwh, 2), PRICE_FLOOR, PRICE_CEILING)
    sell_limit = np.clip(np.round(bids - rules.slippage_eur_mwh, 2), PRICE_FLOOR, PRICE_CEILING)
    paths = np.array(OUTCOMES, dtype=float)
    buys = np.broadcast_to(paths[:, 0, None], (len(paths), len(book))).copy()
    sells = np.broadcast_to(paths[:, 1, None], (len(paths), len(book))).copy()
    buys[:, caps[:, 0] == 0.] = 0.
    sells[:, caps[:, 1] == 0.] = 0.
    buy_fill, sell_fill = buys.mean(axis=0), sells.mean(axis=0)
    late = np.abs(da[-4:]).mean()
    return BidEconomics(caps[:, 0], caps[:, 1], buy_fill, sell_fill,
                        -buy_fill * (buy_limit + rules.fee_eur_mwh),
                        sell_fill * (sell_limit - costs.sale_tax(sell_limit, MARKET) - rules.fee_eur_mwh),
                        buys, sells, np.zeros_like(buys),
                        (late + premiums[0] + costs.marginal_import_eur_mwh) / asset.charge_efficiency,
                        (late + premiums[1] + costs.recovery_export_cost(asset.export_mw)) * asset.discharge_efficiency,
                        buy_limit, sell_limit, settle_at_limit=True, sell_tax_fraction=costs.tax_fraction_for(MARKET))


@dataclass(frozen=True)
class WorkingOrderProtection:
    reserve: object
    pending: np.ndarray
    tolerance_mwh: float

    def protect_orders(self, model, base, hours, asset, recovery):
        lower, upper, minimum, maximum = operating_bounds(base, hours, asset, self.reserve, recovery, self.tolerance_mwh)
        buys, sells = (self.pending * hours[:, None]).T
        change = charge_change(base, asset)
        reserved_gain = np.cumsum(charge_change(base - buys, asset) - change)
        reserved_loss = np.cumsum(change - charge_change(base + sells, asset))
        model.working_orders = pyo.ConstraintList()
        for t in model.period:
            model.working_orders.add(model.buy[t] <= max(0., base[t] - lower[t] - buys[t]))
            model.working_orders.add(model.sell[t] <= max(0., upper[t] - base[t] - sells[t]))
            model.working_orders.add(model.soc_low[t] >= minimum[t] + reserved_loss[t])
            model.working_orders.add(model.soc_high[t] <= maximum[t] - reserved_gain[t])


def cash_outcomes(position, pending, hours, offered, economics, asset, costs, rules, solver, recovery, da, premiums):
    scenarios = [position]
    if np.any(pending):
        buy, sell = pending.T * hours
        scenarios.extend((position - buy, position + sell, position - buy + sell))
    cash = [incremental_cash(base, hours, offered, economics, asset, costs, rules, solver, recovery, MARKET, da, premiums)
            for base in scenarios]
    return {"displayed_fill_increment_eur": float(cash[0][0]),
            "worst_tested_increment_eur": float(np.min(cash)), "tested_fill_combinations": int(np.size(cash))}


def order_expiry(pause, quote_received, oldest, book_age, position_age, closes, offered):
    sources = [pause, quote_received + pd.Timedelta(seconds=book_age), oldest + pd.Timedelta(seconds=position_age)]
    if np.any(offered):
        sources.append(closes[offered != 0.].min())
    return min(sources)


def build_continuous(args):
    started = perf_counter()
    sources = {name: getattr(args, name).read_bytes() for name in ("plan", "asset_config", "book", "positions", "opening")}
    plan = json.loads(sources["plan"])
    read_schedule(plan)
    day = pd.Timestamp(plan["delivery_date"]).date()
    now = pd.Timestamp.now(tz="UTC")
    snapshot = utc_timestamp(args.as_of) if args.as_of else now
    if snapshot > now:
        raise ValueError("Use a current or historical book snapshot")
    timeline, last_gate, pause, earliest = session(day, snapshot)
    book_age, position_age = args.max_book_age_seconds, args.max_position_age_seconds
    if not all(isfinite(value) and value > 0. for value in (book_age, position_age)):
        raise ValueError("Choose positive book and position freshness limits")
    book, premiums, quote_received, reopened = books_at(sources["book"], day, timeline, last_gate, snapshot, book_age)
    configured, costs, auction, continuous = owner_terms(args.asset_config, sources["asset_config"], plan)
    continuous = continuous or ContinuousAssumptions()
    rules = replace(auction, fee_eur_mwh=continuous.fee_eur_mwh)
    opening = json.loads(sources["opening"])
    if utc_timestamp(opening["delivery_utc"]) != timeline[0]:
        raise ValueError("Provide projected opening charge at the first remaining delivery quarter")
    opening_received = utc_timestamp(opening["received_utc"])
    asset = replace(configured, initial_soc_mwh=float(opening["soc_mwh"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    tolerance, duration = args.terminal_tolerance_mwh, args.reserve_duration_quarters
    if not isfinite(tolerance) or not 0 <= tolerance <= asset.usable_mwh or not 1 <= duration <= len(timeline):
        raise ValueError("Choose a closing charge tolerance within capacity and a valid reserve duration")
    rows = position_snapshot(sources["positions"], timeline, snapshot, max(reopened, earliest), fields=[*POSITION_FIELDS, *WORKING])
    oldest = min(opening_received, rows.received_utc.min())
    if opening_received >= snapshot or snapshot - oldest >= pd.Timedelta(seconds=position_age):
        raise ValueError("The position or opening charge snapshot is stale or late")
    pending = rows[WORKING].to_numpy(dtype=float)
    if (pending < 0.).any():
        raise ValueError("Working order quantities must be nonnegative")
    hours = np.full(len(timeline), QUARTER_HOURS)
    reserve = reserve_obligation(rows, duration, tolerance)
    recovery = recovery_index(timeline, reserve)
    position = rows.committed_mwh.to_numpy(dtype=float)
    zeros = np.zeros(len(rows))
    fill_envelope(rows, asset, zeros, np.full(len(rows), np.nan), tolerance, recovery, duration, pending=pending)
    closes = pd.DatetimeIndex([continuous_gate(delivery) for delivery in timeline])
    caps = quote_caps(book, pending, continuous, closes > snapshot)
    solver = make_solver(args.solver)
    base = scheduled_dispatch(position, hours, asset, solver)
    da = rows.da_clearing_eur_mwh.to_numpy(dtype=float)
    economics = continuous_economics(book, caps, continuous, costs, asset, da, premiums)
    if np.any(caps):
        if args.as_of is None:
            potential = np.any(caps > 0., axis=1).astype(float)
            deadline = order_expiry(pause, quote_received, oldest, book_age, position_age, closes, potential)
            seconds = (deadline - pd.Timestamp.now(tz="UTC")).total_seconds()
            if seconds <= 0.:
                raise ValueError("The continuous snapshot expired before optimization")
            solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = seconds
        estimates = np.broadcast_to(da[:, None], (len(da), len(QUANTILES)))
        offered, limits = make_bids(base, hours, estimates, asset, costs, rules, solver, economics, 0.,
                                    tolerance, recovery_start=recovery, reserve=WorkingOrderProtection(reserve, pending, tolerance))
    else:
        offered, limits = zeros, np.full(len(rows), np.nan)
    low, high = fill_envelope(rows, asset, offered, limits, tolerance, recovery, duration, pending=pending)
    if (np.abs(offered) > np.where(offered < 0., caps[:, 0], caps[:, 1]) + EPSILON).any():
        raise RuntimeError("Rounded orders exceed displayed liquidity or overlap an opposite working order")
    expires = order_expiry(pause, quote_received, oldest, book_age, position_age, closes, offered)
    cash = cash_outcomes(position, pending, hours, offered, economics, asset, costs, rules, solver, recovery, da, premiums)
    if expires <= (snapshot if args.as_of else pd.Timestamp.now(tz="UTC")):
        raise ValueError("The continuous snapshot expired before the review was ready")
    report = rows.join(book).assign(offered_mw=offered, limit_eur_mwh=limits, confirmed_soc_mwh=base.soc_mwh,
                                   minimum_fill_soc_mwh=low, maximum_fill_soc_mwh=high, buy_cap_mw=caps[:, 0], sell_cap_mw=caps[:, 1])
    report.index.name = "delivery_utc"
    return {"schema_version": 1, "kind": "continuous_shadow_orders", "market": MARKET, "delivery_date": day.isoformat(),
            "as_of_utc": snapshot.isoformat(), "expires_utc": expires.isoformat(), "historical_snapshot": args.as_of is not None,
            "input_sha256": {name: sha256(value).hexdigest() for name, value in sources.items()},
            "book_received_utc": quote_received.isoformat(), "reopened_utc": reopened.isoformat(),
            "oldest_position_received_utc": oldest.isoformat(), "max_book_age_seconds": book_age,
            "max_position_age_seconds": position_age, "continuous_assumptions": asdict(continuous),
            "battery": asdict(asset), "terminal_tolerance_mwh": tolerance, "reserve_duration_quarters": duration,
            "recovery_start_index": int(recovery), "runtime_seconds": perf_counter() - started,
            "active_orders": int(np.count_nonzero(offered)), "forecast_cash": cash,
            "orders": json.loads(report.reset_index().to_json(orient="records", date_format="iso", date_unit="ns", double_precision=15))}


def read_continuous_preview(report):
    if (not isinstance(report, dict) or report.get("kind") != "continuous_shadow_orders"
            or report.get("schema_version") != 1 or report.get("market") != MARKET):
        raise ValueError("Choose a supported continuous shadow preview")
    snapshot = utc_timestamp(report["as_of_utc"])
    day = pd.Timestamp(report["delivery_date"]).date()
    timeline, last_gate, pause, earliest = session(day, snapshot)
    received = utc_timestamp(report["book_received_utc"])
    reopened = utc_timestamp(report["reopened_utc"])
    oldest = utc_timestamp(report["oldest_position_received_utc"])
    rows = pd.DataFrame(report["orders"])
    for column in ("delivery_utc", "received_utc"):
        rows[column] = rows[column].map(utc_timestamp)
    if (not last_gate <= reopened <= received < snapshot or not oldest <= rows.received_utc.min() < snapshot
            or not pd.DatetimeIndex(rows.delivery_utc).equals(timeline)
            or not (rows.received_utc.ge(max(reopened, earliest)) & rows.received_utc.lt(snapshot)).all()
            or not np.isfinite(rows[[*POSITION_FIELDS, *WORKING]].to_numpy(dtype=float)).all()):
        raise ValueError("The preview contains inconsistent book, position or session evidence")
    checks = (report["max_book_age_seconds"], report["max_position_age_seconds"])
    asset = Battery(**report["battery"])
    tolerance, duration = report["terminal_tolerance_mwh"], report["reserve_duration_quarters"]
    if (not all(isfinite(value) and value > 0. for value in checks)
            or not isfinite(tolerance) or not 0. <= tolerance <= asset.usable_mwh or not 1 <= duration <= len(rows)):
        raise ValueError("The preview contains invalid site or freshness thresholds")
    offered, limit = rows[["offered_mw", "limit_eur_mwh"]].to_numpy(dtype=float).T
    closes = pd.DatetimeIndex([continuous_gate(delivery) for delivery in timeline])
    expires = order_expiry(pause, received, oldest, *checks, closes, offered)
    if expires <= snapshot or expires != utc_timestamp(report["expires_utc"]):
        raise ValueError("The preview has inconsistent order expiry")
    reserve = reserve_obligation(rows, duration, tolerance)
    recovery = recovery_index(timeline, reserve)
    pending = rows[WORKING].to_numpy(dtype=float)
    if (pending < 0.).any() or recovery != report["recovery_start_index"]:
        raise ValueError("The preview contains invalid working orders or recovery bounds")
    check_book(rows)
    rules = ContinuousAssumptions(**report["continuous_assumptions"])
    caps = quote_caps(rows, pending, rules, closes > snapshot)
    buy_limit = np.clip(np.round(rows.ask_eur_mwh.fillna(0.).to_numpy(dtype=float) + rules.slippage_eur_mwh, 2),
                        PRICE_FLOOR, PRICE_CEILING)
    sell_limit = np.clip(np.round(rows.bid_eur_mwh.fillna(0.).to_numpy(dtype=float) - rules.slippage_eur_mwh, 2),
                         PRICE_FLOOR, PRICE_CEILING)
    active = offered != 0.
    low, high = fill_envelope(rows, asset, offered, limit, tolerance, recovery, duration, pending=pending)
    confirmed = asset.initial_soc_mwh + np.cumsum(charge_change(rows.committed_mwh.to_numpy(dtype=float), asset))
    if ((np.abs(offered) > np.where(offered < 0., caps[:, 0], caps[:, 1]) + EPSILON).any()
            or not np.allclose(rows[["buy_cap_mw", "sell_cap_mw"]], caps, atol=EPSILON, rtol=0.)
            or not np.allclose(limit[active], np.where(offered < 0., buy_limit, sell_limit)[active], atol=EPSILON, rtol=0.)
            or np.count_nonzero(offered) != report["active_orders"]
            or not np.allclose(rows.confirmed_soc_mwh, confirmed, atol=EPSILON, rtol=0.)
            or not np.allclose(rows.minimum_fill_soc_mwh, low, atol=EPSILON, rtol=0.)
            or not np.allclose(rows.maximum_fill_soc_mwh, high, atol=EPSILON, rtol=0.)):
        raise ValueError("The preview does not reconcile to the displayed book or independent fill bounds")
    return rows


def continuous_status(report, now):
    read_continuous_preview(report)
    expires = utc_timestamp(report["expires_utc"])
    if now < utc_timestamp(report["as_of_utc"]):
        status = "future_snapshot"
    elif now >= expires:
        status = "snapshot_expired"
    elif report["historical_snapshot"]:
        status = "historical_snapshot"
    else:
        status = "ready_for_shadow_review"
    return {"status": status, "market": MARKET, "expires_utc": expires.isoformat(),
            "checked_utc": now.isoformat(), "active_orders": report["active_orders"]}
