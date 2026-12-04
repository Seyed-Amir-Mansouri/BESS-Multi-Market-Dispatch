"""Review backup and rolling aFRR balancing-energy quotes for awarded capacity."""

import json
from dataclasses import asdict, replace
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import isfinite
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, price_offers
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import Market, afrr_backup_deadline, afrr_capacity_times, afrr_energy_gate
from bess_optimizer.reserve_commitment import charge_change

from .capacity import Qualification, check_capacity, read_capacity_preview, recovery_index
from .continuous import WORKING
from .intraday import EPSILON, INTRADAY, POSITION_FIELDS, QUARTER_HOURS, owner_terms, position_snapshot
from .schedule import read_schedule, utc_timestamp


MARKET = "aFRR energy"
AWARDS = ["awarded_up_mw", "awarded_down_mw"]
RECOVERY_PRICES = ["recovery_sell_eur_mwh", "recovery_buy_eur_mwh"]
HISTORY_DUTY = ["history_repeat_up", "history_repeat_down"]


def window_for(mode, day, timeline, snapshot, target):
    if mode == "backup":
        if target is not None:
            raise ValueError("A backup preview covers the complete awarded day")
        return timeline, timeline, pd.Timestamp(afrr_backup_deadline(day)).tz_convert("UTC")
    if mode != "rolling" or target is None or target not in timeline:
        raise ValueError("A rolling preview needs one delivery quarter on the awarded day")
    gate = pd.Timestamp(afrr_energy_gate(target)).tz_convert("UTC")
    remaining = timeline[timeline > snapshot]
    if not len(remaining) or target not in remaining:
        raise ValueError("Choose a remaining awarded delivery quarter")
    later_auctions = [pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") for market in INTRADAY]
    cutoff = min([gate, remaining[0], *(boundary for boundary in later_auctions if boundary > snapshot)])
    return remaining, pd.DatetimeIndex([target]), cutoff


def evidence_rows(payload, timeline, columns, label):
    rows = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "received_utc", *columns])
    for column in ("delivery_utc", "received_utc"):
        rows[column] = rows[column].map(utc_timestamp)
    index = pd.DatetimeIndex(rows.delivery_utc)
    if not index.is_unique or not index.sort_values().equals(timeline):
        raise ValueError(f"{label} needs one record per required delivery interval")
    rows = rows.set_index("delivery_utc").loc[timeline]
    rows[columns] = rows[columns].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(rows[columns]).all().all():
        raise ValueError(f"{label} includes nonfinite values")
    return rows


def pricing_bounds(position, pending, award, asset, costs, recovery_prices, limits, target):
    """Conservative break-even prices across the working-order charge envelope."""
    low, high = position - pending[:, 0] * QUARTER_HOURS, position + pending[:, 1] * QUARTER_HOURS
    schedules = (low, position, high)
    inventories = [asset.initial_soc_mwh + charge_change(schedule, asset).sum() for schedule in schedules]
    economics = np.array([price_offers(schedule[target], award[target], asset, costs, recovery_prices, limits,
                                      projected_end_mwh=inventory)[1]
                          for schedule in schedules for inventory in inventories])
    active = award[target] > 0.
    breakeven = np.full(active.shape, np.nan)
    breakeven[active[:, 0], 0] = economics[:, active[:, 0], 0].max(axis=0)
    breakeven[active[:, 1], 1] = economics[:, active[:, 1], 1].min(axis=0)
    if not np.isfinite(breakeven[active]).all():
        raise ValueError("The energy pricing inputs produced nonfinite break-even prices")
    rounded = np.column_stack((np.ceil(breakeven[:, 0] * 100 - 1e-8), np.floor(breakeven[:, 1] * 100 + 1e-8))) / 100
    quotes = np.clip(rounded, limits.min_eur_mwh, limits.max_eur_mwh)
    return quotes, breakeven, active & (quotes != rounded)


def normalized(rows):
    return json.loads(rows.to_json(orient="records", date_format="iso", date_unit="ns", double_precision=15))


def verify_delivery(rows, awards, duty, asset, qualification, recovery, costs, prices, limits, target):
    rows = rows.assign(reserve_up_mw=0., reserve_down_mw=0., repeat_up_fraction=0., repeat_down_fraction=0.)
    pending = rows[WORKING].to_numpy(dtype=float)
    try:
        check_capacity(rows, awards, duty, asset, qualification, recovery)
    except ValueError as exc:
        empty = np.full(awards[target].shape, np.nan)
        return empty, empty.copy(), np.zeros(empty.shape, dtype=bool), str(exc)
    quotes, breakeven, clipped = pricing_bounds(rows.committed_mwh.to_numpy(dtype=float), pending,
                                                awards, asset, costs, prices, limits, target)
    return quotes, breakeven, clipped, None


def quote_rows(rows, awarded, duty, asset, qualification, recovery, costs, prices, limits, selected, requested):
    quotes, breakeven, clipped, blocked = verify_delivery(rows, awarded, duty, asset, qualification, recovery,
                                                          costs, prices, limits, selected)
    entries = []
    for k, side in np.argwhere(awarded[selected] > 0.):
        interval = requested[k]
        quantity = float(awarded[selected[k], side])
        quote, cost = (None, None) if blocked else (float(quotes[k, side]), float(breakeven[k, side]))
        exception = bool(clipped[k, side] and (quote < cost if side == 0 else quote > cost))
        entries.append({"delivery_utc": interval.isoformat(), "energy_gate_utc": pd.Timestamp(afrr_energy_gate(interval)).isoformat(),
                        "direction": ("up", "down")[side], "mandatory_mw": quantity, "reviewed_mw": 0. if blocked else quantity,
                        "quote_eur_mwh": quote, "break_even_eur_mwh": cost, "price_was_clipped": bool(clipped[k, side]),
                        "uncovered_break_even": exception})
    return entries, blocked


def build_balancing(args):
    started = perf_counter()
    sources = {name: getattr(args, name).read_bytes() for name in (
        "plan", "asset_config", "capacity", "awards", "positions", "opening", "recovery", "limits")}
    plan = json.loads(sources["plan"])
    read_schedule(plan)
    day = date.fromisoformat(plan["delivery_date"])
    capacity = json.loads(sources["capacity"])
    previous = read_capacity_preview(capacity)
    if (capacity["input_sha256"]["plan"] != sha256(sources["plan"]).hexdigest()
            or capacity["delivery_date"] != day.isoformat()):
        raise ValueError("Use the earlier capacity preview for this day-ahead plan")
    timeline = pd.DatetimeIndex(previous.delivery_utc)
    now = pd.Timestamp.now(tz="UTC")
    snapshot = utc_timestamp(args.as_of) if args.as_of else now
    if snapshot > now:
        raise ValueError("Use a current or historical balancing snapshot")
    target = utc_timestamp(args.delivery_utc) if args.delivery_utc else None
    remaining, requested, cutoff = window_for(args.mode, day, timeline, snapshot, target)
    if snapshot >= cutoff:
        raise ValueError("The balancing-energy deadline for this preview has passed")
    award = evidence_rows(sources["awards"], timeline, AWARDS, "Operator awards")
    capacity_gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
    awarded = award[AWARDS].to_numpy()
    if (not (award.received_utc.ge(capacity_gate) & award.received_utc.lt(snapshot)).all()
            or (awarded < 0.).any() or not np.allclose(awarded, np.rint(awarded), atol=EPSILON, rtol=0.)
            or (awarded > previous[["offer_up_mw", "offer_down_mw"]].to_numpy() + EPSILON).any()):
        raise ValueError("Use confirmed whole-MW awards after the capacity gate within the checked capacity offer")
    selected = remaining.get_indexer(requested)
    remaining_award = award.loc[remaining, AWARDS].to_numpy()
    if not np.any(remaining_award[selected]):
        raise ValueError("The requested balancing-energy preview has no awarded capacity")
    past_gates = (pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") for market in INTRADAY)
    earliest = max(award.received_utc.max(), *(gate for gate in past_gates if gate <= snapshot))
    rows = position_snapshot(sources["positions"], remaining, snapshot, earliest, fields=[*POSITION_FIELDS, *WORKING])
    if ((rows[WORKING] < 0.).any().any()
            or not np.allclose(rows[["reserve_up_mw", "reserve_down_mw"]], remaining_award, rtol=0., atol=EPSILON)):
        raise ValueError("Positions and working orders must reconcile to confirmed directional awards")
    configured, costs, _, _ = owner_terms(args.asset_config, sources["asset_config"], plan)
    opening = json.loads(sources["opening"])
    opening_received = utc_timestamp(opening["received_utc"])
    if utc_timestamp(opening["delivery_utc"]) != remaining[0] or opening_received >= snapshot:
        raise ValueError("Provide the opening charge projection for the first remaining delivery quarter")
    asset = replace(configured, initial_soc_mwh=float(opening["soc_mwh"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    qualification = Qualification(**capacity["qualification"])
    qualification.check(asset, day, snapshot, plan["asset_sha256"], len(timeline))
    approval = replace(qualification, full_call_quarters=min(qualification.full_call_quarters, len(remaining)))
    absolute_recovery = capacity["recovery_start_index"]
    recovery = remaining.searchsorted(timeline[absolute_recovery])
    recovery_prices = evidence_rows(sources["recovery"], timeline[absolute_recovery:], RECOVERY_PRICES, "Recovery prices")
    if recovery_prices.received_utc.ge(snapshot).any():
        raise ValueError("Recovery price receipts must precede the decision")
    limits = EnergyPriceLimits(**json.loads(sources["limits"]))
    oldest = min(rows.received_utc.min(), opening_received, recovery_prices.received_utc.min())
    max_age = args.max_input_age_minutes if args.max_input_age_minutes is not None else (30. if args.mode == "backup" else 5.)
    if not isfinite(max_age) or max_age <= 0.:
        raise ValueError("Choose a positive snapshot freshness limit")
    expires = min(cutoff, oldest + pd.Timedelta(minutes=max_age))
    if expires <= snapshot:
        raise ValueError("Position, recovery or projected opening charge evidence has expired")
    duty = previous.set_index("delivery_utc").loc[remaining, HISTORY_DUTY].to_numpy()
    prices = recovery_prices[RECOVERY_PRICES].to_numpy()
    entries, blocked = quote_rows(rows, remaining_award, duty, asset, approval, recovery, costs, prices, limits, selected, requested)
    if args.as_of is None and pd.Timestamp.now(tz="UTC") >= expires:
        raise ValueError("The balancing-energy preview expired before it was ready")
    evidence = rows.join(pd.DataFrame(duty, index=remaining, columns=HISTORY_DUTY))
    evidence.index.name = "delivery_utc"
    recovery_prices.index.name = "delivery_utc"
    return {"schema_version": 1, "kind": "balancing_shadow_quotes", "market": MARKET, "mode": args.mode, "delivery_date": day.isoformat(),
            "as_of_utc": snapshot.isoformat(), "expires_utc": expires.isoformat(), "historical_snapshot": args.as_of is not None,
            "delivery_blocker": blocked, "quote_exceptions": sum(row["uncovered_break_even"] for row in entries),
            "input_sha256": {name: sha256(value).hexdigest() for name, value in sources.items()},
            "award_received_utc": award.received_utc.max().isoformat(), "opening_received_utc": opening_received.isoformat(),
            "oldest_input_received_utc": oldest.isoformat(), "max_age_minutes": max_age,
            "battery": asdict(asset), "costs": asdict(costs), "qualification": asdict(qualification), "price_limits": asdict(limits),
            "target_delivery_utc": target.isoformat() if target is not None else None, "recovery_from_utc": timeline[absolute_recovery].isoformat(),
            "runtime_seconds": perf_counter() - started, "quotes": entries,
            "positions": normalized(evidence.reset_index()), "recovery_prices": normalized(recovery_prices.reset_index())}


def read_balancing_preview(report):
    if (not isinstance(report, dict) or report.get("kind") != "balancing_shadow_quotes"
            or report.get("schema_version") != 1 or report.get("market") != MARKET):
        raise ValueError("Choose a supported balancing-energy shadow preview")
    day = date.fromisoformat(report["delivery_date"])
    snapshot = utc_timestamp(report["as_of_utc"])
    capacity_gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
    awarded_at = utc_timestamp(report["award_received_utc"])
    if not capacity_gate <= awarded_at < snapshot or Market.DAY_AHEAD.duration(day) != pd.Timedelta(hours=QUARTER_HOURS):
        raise ValueError("The preview has inconsistent award times or delivery products")
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    target = utc_timestamp(report["target_delivery_utc"]) if report["target_delivery_utc"] else None
    remaining, requested, cutoff = window_for(report["mode"], day, timeline, snapshot, target)
    selected = remaining.get_indexer(requested)
    asset = Battery(**report["battery"])
    qualification = Qualification(**report["qualification"])
    qualification.check(asset, day, snapshot, report["input_sha256"]["asset_config"], len(timeline))
    recovery_start = timeline[recovery_index(timeline, qualification)]
    if recovery_start != utc_timestamp(report["recovery_from_utc"]):
        raise ValueError("The preview has an inconsistent recovery window")
    rows, recovery = pd.DataFrame(report["positions"]), pd.DataFrame(report["recovery_prices"])
    for frame in (rows, recovery):
        for field in ("delivery_utc", "received_utc"):
            frame[field] = frame[field].map(utc_timestamp)
    prior = [pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") for market in INTRADAY]
    earliest = max(awarded_at, *(gate for gate in prior if gate <= snapshot))
    if (not pd.DatetimeIndex(rows.delivery_utc).equals(remaining)
            or not pd.DatetimeIndex(recovery.delivery_utc).equals(timeline[timeline >= recovery_start])
            or not (rows.received_utc.ge(earliest) & rows.received_utc.lt(snapshot)).all()
            or recovery.received_utc.ge(snapshot).any()):
        raise ValueError("The preview has inconsistent confirmed positions or recovery price receipts")
    positions = rows[[*POSITION_FIELDS, *WORKING, *HISTORY_DUTY]].to_numpy(dtype=float)
    remaining_award = rows[["reserve_up_mw", "reserve_down_mw"]].to_numpy(dtype=float)
    prices = recovery[RECOVERY_PRICES].to_numpy(dtype=float)
    if (not np.isfinite(positions).all() or not np.isfinite(prices).all() or (rows[WORKING] < 0.).any().any()
            or (remaining_award < 0.).any() or not np.any(remaining_award[selected])):
        raise ValueError("The preview has invalid energy positions or missing awarded capacity")
    age = report["max_age_minutes"]
    opening_received = utc_timestamp(report["opening_received_utc"])
    oldest = min(rows.received_utc.min(), opening_received, recovery.received_utc.min())
    if not isfinite(age) or age <= 0. or opening_received >= snapshot or oldest != utc_timestamp(report["oldest_input_received_utc"]):
        raise ValueError("The preview has inconsistent freshness evidence")
    expires = min(cutoff, oldest + pd.Timedelta(minutes=age))
    if expires <= snapshot or expires != utc_timestamp(report["expires_utc"]):
        raise ValueError("The preview has inconsistent expiry")
    approval = replace(qualification, full_call_quarters=min(qualification.full_call_quarters, len(remaining)))
    duty = rows[HISTORY_DUTY].to_numpy(dtype=float)
    expected, blocked = quote_rows(rows, remaining_award, duty, asset, approval, remaining.searchsorted(recovery_start),
                                   TradingCosts(**report["costs"]), prices, EnergyPriceLimits(**report["price_limits"]),
                                   selected, requested)
    actual = report["quotes"]
    if (len(actual) != len(expected) or report["delivery_blocker"] != blocked
            or report["quote_exceptions"] != sum(entry["uncovered_break_even"] for entry in expected)):
        raise ValueError("Balancing quote coverage or exceptions do not reconcile")
    for row, check in zip(actual, expected, strict=True):
        for field, value in check.items():
            observed = row[field]
            if isinstance(value, float) and observed is not None:
                matches = np.isclose(observed, value, atol=EPSILON, rtol=0.)
            else:
                matches = observed == value
            if not matches:
                raise ValueError("Balancing quotes do not reconcile to awarded MW or checked break-even prices")
    return pd.DataFrame(actual)


def balancing_status(report, now):
    read_balancing_preview(report)
    expires = utc_timestamp(report["expires_utc"])
    if now < utc_timestamp(report["as_of_utc"]):
        status = "future_snapshot"
    elif now >= expires:
        status = "balancing_preview_expired"
    elif report["delivery_blocker"]:
        status = "delivery_exceptions"
    elif report["quote_exceptions"]:
        status = "price_exceptions"
    elif report["historical_snapshot"]:
        status = "historical_snapshot"
    else:
        status = "ready_for_shadow_review"
    return {"status": status, "market": MARKET, "mode": report["mode"], "expires_utc": expires.isoformat(),
            "checked_utc": now.isoformat(), "quote_exceptions": report["quote_exceptions"],
            "delivery_blocker": report["delivery_blocker"]}
