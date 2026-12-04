"""Prepare IDA shadow orders against confirmed positions and battery limits."""

import json
from dataclasses import asdict, replace
from hashlib import sha256
from io import BytesIO
from math import isfinite
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.backtest import asset_settings
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import (
    PRICE_CEILING, PRICE_FLOOR, AuctionAssumptions, dispatch_after_fills, estimate_bid_economics, make_bids, scheduled_dispatch,
)
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change
from bess_optimizer.settlement import energy_settlement, wear_charges

from .schedule import read_schedule, utc_timestamp


INTRADAY = (Market.IDA1, Market.IDA2, Market.IDA3)
POSITION_FIELDS = ["committed_mwh", "da_clearing_eur_mwh", "reserve_up_mw", "reserve_down_mw",
                   "repeat_up_fraction", "repeat_down_fraction"]
QUARTER_HOURS = .25
EPSILON = 1e-6


def periods_for(market, day):
    eligible = pd.DatetimeIndex(market.eligible_periods(day).values())
    if market not in INTRADAY or market.duration(day) != pd.Timedelta(hours=QUARTER_HOURS):
        raise ValueError("Use a quarter-hour IDA1, IDA2 or IDA3 market")
    return eligible


def confirmed_after(market, day):
    earlier = Market.DAY_AHEAD if market == Market.IDA1 else INTRADAY[INTRADAY.index(market) - 1]
    timestamp = earlier.auction_gate(day)
    if market != Market.IDA1:
        timestamp = max(timestamp, afrr_capacity_times(day)[1])
    return pd.Timestamp(timestamp).tz_convert("UTC")


def position_snapshot(payload, timeline, as_of, earliest, fields=POSITION_FIELDS):
    rows = pd.read_csv(BytesIO(payload), usecols=["delivery_utc", "received_utc", *fields])
    for column in ("delivery_utc", "received_utc"):
        rows[column] = rows[column].map(utc_timestamp)
    index = pd.DatetimeIndex(rows.delivery_utc)
    if not index.is_unique or not index.sort_values().equals(timeline):
        raise ValueError("Provide one confirmed position for every eligible quarter")
    rows = rows.set_index("delivery_utc").loc[timeline]
    if not (rows.received_utc.ge(earliest) & rows.received_utc.lt(as_of)).all():
        raise ValueError("Positions and reserve awards need receipts after prior market gates and before the snapshot")
    rows[fields] = rows[fields].apply(pd.to_numeric, errors="raise")
    if not np.isfinite(rows[fields]).all().all():
        raise ValueError("Position and reserve fields must be finite")
    return rows


def forecast_snapshot(payload, day, market, timeline):
    data = json.loads(payload)
    if data["delivery_date"] != day.isoformat() or data["market"] != market or not pd.DatetimeIndex(
            [utc_timestamp(value) for value in data["delivery_utc"]]).equals(timeline):
        raise ValueError("Forecast scenarios need the exact ordered delivery products for the selected auction")
    quantiles = np.array(data["quantiles_eur_mwh"], dtype=float)
    paths = np.array(data["price_scenarios_eur_mwh"], dtype=float)
    volume = np.column_stack((data["opposing_market_sell_mw"], data["opposing_market_buy_mw"])).astype(float)
    premiums = np.array(data["recovery_premiums_eur_mwh"], dtype=float)
    if (quantiles.shape != (len(timeline), len(QUANTILES)) or paths.ndim != 2 or not len(paths)
            or paths.shape[1] != len(timeline) or volume.shape != (len(timeline), 2) or premiums.shape != (2,)
            or not all(np.isfinite(values).all() for values in (quantiles, paths, volume, premiums))
            or (np.diff(quantiles, axis=1) < 0.).any() or (volume < 0.).any() or (premiums < 0.).any()):
        raise ValueError("Provide ordered price quantiles, complete scenario paths, and nonnegative depth and recovery premiums")
    return quantiles, paths, volume, premiums, utc_timestamp(data["received_utc"])


def reserve_obligation(rows, duration, tolerance):
    up, down = rows[["reserve_up_mw", "reserve_down_mw"]].to_numpy(dtype=float).T
    duty = rows[["repeat_up_fraction", "repeat_down_fraction"]].to_numpy(dtype=float)
    if ((np.r_[up, down, duty.ravel()] < 0.).any() or (duty.sum(axis=1) > 1. + EPSILON).any()
            or ((np.column_stack((up, down)) == 0.) & (duty > 0.)).any()):
        raise ValueError("Use nonnegative awarded reserve and directional activation fractions within each quarter")
    if not np.any(up) and not np.any(down):
        return None
    return ReserveCommitment(up, down, duration, tolerance, repeat_fractions=duty,
                             combine_full_call=True, mode_specific_efficiency=True)


def operating_bounds(position, hours, asset, reserve, recovery, tolerance):
    minimum, maximum = np.zeros(len(position)), np.full(len(position), asset.usable_mwh)
    lower, upper = -asset.import_mw * hours, asset.export_mw * hours
    if reserve is not None:
        lower, upper, minimum, maximum = reserve.position_bounds(position, hours, asset, recovery, tolerance)
    minimum[-1] = max(minimum[-1], asset.target_soc_mwh - tolerance)
    maximum[-1] = min(maximum[-1], asset.target_soc_mwh + tolerance)
    rest = hours[recovery:].sum()
    minimum[recovery - 1] = max(minimum[recovery - 1], asset.target_soc_mwh - rest * asset.import_mw * asset.charge_efficiency)
    maximum[recovery - 1] = min(maximum[recovery - 1], asset.target_soc_mwh + rest * asset.export_mw / asset.discharge_efficiency)
    return lower, upper, minimum, maximum


def fill_envelope(rows, asset, offered, limits, tolerance, recovery, duration, *, pending=None):
    """Rebuild the rounded orders' physical envelopes independently of the optimizer."""
    position = rows.committed_mwh.to_numpy(dtype=float)
    hours = np.full(len(rows), QUARTER_HOURS)
    active = np.abs(offered) > EPSILON
    if (not np.isfinite(offered).all() or not np.array_equal(active, np.isfinite(limits))
            or not np.isnan(limits[~active]).all()
            or ((limits[active] < PRICE_FLOOR) | (limits[active] > PRICE_CEILING)).any()
            or not np.allclose(offered * 10, np.round(offered * 10), atol=EPSILON, rtol=0.)):
        raise ValueError("Orders must use valid limits and 0.1 MW lots")
    lower = position + np.minimum(offered, 0.) * hours
    upper = position + np.maximum(offered, 0.) * hours
    if pending is not None:
        lower -= pending[:, 0] * hours
        upper += pending[:, 1] * hours
    low = asset.initial_soc_mwh + np.cumsum(charge_change(upper, asset))
    high = asset.initial_soc_mwh + np.cumsum(charge_change(lower, asset))
    reserve = reserve_obligation(rows, duration, tolerance)
    lower_power, upper_power, minimum, maximum = operating_bounds(position, hours, asset, reserve, recovery, tolerance)
    if ((lower < lower_power - EPSILON).any() or (upper > upper_power + EPSILON).any()
            or (low < minimum - EPSILON).any() or (high > maximum + EPSILON).any()):
        raise ValueError("No safe preview: an independent fill outcome exceeds power, charge, reserve or recovery limits")
    return low, high


def recovery_index(timeline, reserve):
    continuous_close = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
    return max(continuous_close, reserve.recovery_start if reserve else 0)


def incremental_cash(position, hours, offered, economics, asset, costs, rules, solver, recovery, market, da_prices, premiums):
    """Value each fill path against leaving the same commitments in place."""
    reference = dispatch_after_fills(position, hours, asset, solver, first_period=recovery)
    fill_rates = np.where(offered > 0, economics.sell_paths, economics.buy_paths)
    fills = fill_rates * offered * hours
    prices = (np.where(offered > 0., economics.sell_limit, economics.buy_limit) if economics.settle_at_limit
              else economics.price_paths)
    trading = (fills * prices - np.abs(fills) * rules.fee_eur_mwh
               - np.maximum(fills, 0.) * costs.sale_tax(prices, market)).sum(axis=1)
    late = np.abs(da_prices[-4:]).mean()

    def physical_cash(dispatch, schedule):
        settlement = energy_settlement(dispatch.imported_mwh, dispatch.exported_mwh, schedule,
                                       -(late + premiums[1]), late + premiums[0], costs, rules.final_import_fee_eur_mwh)
        amounts = settlement["imbalance_eur"] - settlement["grid_charge_eur"] - settlement["energy_tax_eur"]
        return (amounts - settlement["final_import_fee_eur"] - wear_charges(dispatch.exported_mwh, hours, costs)).sum()

    control = physical_cash(reference, position)
    results = []
    for fill, traded in zip(fills, trading, strict=True):
        scheduled = position + fill
        dispatched = dispatch_after_fills(scheduled, hours, asset, solver, first_period=recovery)
        results.append(float(traded + physical_cash(dispatched, scheduled) - control))
    if not np.isfinite(results).all():
        raise ValueError("The order scenarios produced nonfinite cash")
    return np.array(results)


def scenario_cash(position, hours, offered, economics, asset, costs, rules, solver, recovery, market, da_prices, premiums):
    results = incremental_cash(position, hours, offered, economics, asset, costs, rules, solver, recovery, market, da_prices, premiums)
    losses = np.sort(results)
    weights = np.clip(len(losses) * .10 - np.arange(len(losses)), 0., 1.)
    return {"scenario_count": len(results), "mean_increment_eur": float(np.mean(results)),
            "worst_decile_increment_eur": float(losses @ weights / weights.sum()), "worst_increment_eur": float(losses[0])}


def owner_terms(path, payload, plan):
    configured, costs, auction, continuous = asset_settings(SimpleNamespace(
        asset_config=path, import_mw=None, export_mw=None, usable_mwh=None,
        import_cost=None, export_cost=None, import_tax=None, export_tax=None, wear_cost=None))
    if (sha256(payload).hexdigest() != plan["asset_sha256"] or path.read_bytes() != payload
            or asdict(replace(configured, initial_soc_mwh=plan["battery"]["initial_soc_mwh"],
                              terminal_soc_mwh=configured.target_soc_mwh)) != plan["battery"]):
        raise ValueError("Use the original owner asset configuration and battery limits")
    fee = plan["scheduled_import_fee_eur_mwh"]
    auction = auction or AuctionAssumptions(final_import_fee_eur_mwh=fee)
    if auction.final_import_fee_eur_mwh != fee:
        raise ValueError("The scheduled import fee differs from the day-ahead plan")
    return configured, costs, auction, continuous


def build_intraday(args):
    started = perf_counter()
    sources = {name: getattr(args, name).read_bytes() for name in ("plan", "asset_config", "forecast", "positions", "opening")}
    plan = json.loads(sources["plan"])
    read_schedule(plan)
    market, day = Market(args.market), pd.Timestamp(plan["delivery_date"]).date()
    timeline = periods_for(market, day)
    now = pd.Timestamp.now(tz="UTC")
    as_of = utc_timestamp(args.as_of) if args.as_of else now
    gate = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC")
    earliest = confirmed_after(market, day)
    if not earliest <= as_of < gate or as_of > now:
        raise ValueError("Use a snapshot after the prior market gates and strictly before the selected auction gate")
    if (not isfinite(args.max_forecast_age_hours) or args.max_forecast_age_hours <= 0.
            or not isfinite(args.risk_weight) or not 0. <= args.risk_weight <= 1.):
        raise ValueError("Choose positive input freshness and a risk weight between zero and one")
    configured, costs, rules, _ = owner_terms(args.asset_config, sources["asset_config"], plan)
    opening = json.loads(sources["opening"])
    if utc_timestamp(opening["delivery_utc"]) != timeline[0]:
        raise ValueError("Provide projected opening charge at the first eligible delivery quarter")
    opening_received = utc_timestamp(opening["received_utc"])
    asset = replace(configured, initial_soc_mwh=float(opening["soc_mwh"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    tolerance, duration = args.terminal_tolerance_mwh, args.reserve_duration_quarters
    if not isfinite(tolerance) or not 0 <= tolerance <= asset.usable_mwh or not 1 <= duration <= len(timeline):
        raise ValueError("Choose a closing charge tolerance within capacity and a valid reserve duration")
    rows = position_snapshot(sources["positions"], timeline, as_of, earliest)
    quantiles, paths, volume, premiums, forecast_received = forecast_snapshot(sources["forecast"], day, market, timeline)
    oldest = min(forecast_received, opening_received, rows.received_utc.min())
    if max(forecast_received, opening_received) >= as_of or as_of - oldest > pd.Timedelta(hours=args.max_forecast_age_hours):
        raise ValueError("All input receipts must precede the snapshot and meet its freshness limit")
    position = rows.committed_mwh.to_numpy(dtype=float)
    hours = np.full(len(timeline), QUARTER_HOURS)
    reserve = reserve_obligation(rows, duration, tolerance)
    recovery = recovery_index(timeline, reserve)
    zeros = np.zeros(len(timeline))
    fill_envelope(rows, asset, zeros, np.full(len(timeline), np.nan), tolerance, recovery, duration)
    solver = make_solver(args.solver)
    current = scheduled_dispatch(position, hours, asset, solver)
    prices = rows.da_clearing_eur_mwh.to_numpy(dtype=float)
    economics = estimate_bid_economics(prices, quantiles, paths, volume, premiums, asset, costs, rules, market=market)
    offered, limits = make_bids(current, hours, quantiles, asset, costs, rules, solver, economics,
                                args.risk_weight, tolerance, recovery_start=recovery, reserve=reserve)
    low, high = fill_envelope(rows, asset, offered, limits, tolerance, recovery, duration)
    if (np.abs(offered) > np.where(offered < 0, economics.buy_cap, economics.sell_cap) + EPSILON).any():
        raise RuntimeError("Rounded orders exceed the configured liquidity cap")
    cash = scenario_cash(position, hours, offered, economics, asset, costs, rules, solver, recovery, market, prices, premiums)
    if args.as_of is None and pd.Timestamp.now(tz="UTC") >= gate:
        raise ValueError("The auction gate closed before order review was ready")
    report = rows.assign(offered_mw=offered, limit_eur_mwh=limits, confirmed_soc_mwh=current.soc_mwh,
                         minimum_fill_soc_mwh=low, maximum_fill_soc_mwh=high,
                         buy_cap_mw=economics.buy_cap, sell_cap_mw=economics.sell_cap)
    report.index.name = "delivery_utc"
    return {"schema_version": 1, "kind": "intraday_shadow_orders", "market": market.value, "delivery_date": day.isoformat(),
            "as_of_utc": as_of.isoformat(), "expires_utc": gate.isoformat(), "historical_snapshot": args.as_of is not None,
            "input_sha256": {name: sha256(value).hexdigest() for name, value in sources.items()},
            "oldest_input_received_utc": oldest.isoformat(), "max_age_hours": args.max_forecast_age_hours,
            "battery": asdict(asset), "terminal_tolerance_mwh": tolerance, "reserve_duration_quarters": duration,
            "recovery_start_index": int(recovery), "risk_weight": args.risk_weight, "runtime_seconds": perf_counter() - started,
            "active_orders": int(np.count_nonzero(offered)), "forecast_cash": cash,
            "orders": json.loads(report.reset_index().to_json(orient="records", date_format="iso", date_unit="ns", double_precision=15))}


def read_preview(report):
    if not isinstance(report, dict) or report.get("kind") != "intraday_shadow_orders" or report.get("schema_version") != 1:
        raise ValueError("Choose a supported intraday shadow preview")
    market, day = Market(report["market"]), pd.Timestamp(report["delivery_date"]).date()
    timeline = periods_for(market, day)
    snapshot, gate = utc_timestamp(report["as_of_utc"]), pd.Timestamp(market.auction_gate(day)).tz_convert("UTC")
    earliest = confirmed_after(market, day)
    if not earliest <= snapshot < gate or utc_timestamp(report["expires_utc"]) != gate:
        raise ValueError("The preview has inconsistent auction gates")
    rows = pd.DataFrame(report["orders"])
    for column in ("delivery_utc", "received_utc"):
        rows[column] = rows[column].map(utc_timestamp)
    if (not pd.DatetimeIndex(rows.delivery_utc).equals(timeline)
            or not (rows.received_utc.ge(earliest) & rows.received_utc.lt(snapshot)).all()):
        raise ValueError("The preview positions do not match the confirmed gate calendar")
    oldest = utc_timestamp(report["oldest_input_received_utc"])
    age = report["max_age_hours"]
    if (not isfinite(age) or age <= 0. or not oldest <= rows.received_utc.min() < snapshot
            or snapshot - oldest > pd.Timedelta(hours=age)):
        raise ValueError("The preview has inconsistent input freshness")
    asset = Battery(**report["battery"])
    tolerance, duration = report["terminal_tolerance_mwh"], report["reserve_duration_quarters"]
    if not isfinite(tolerance) or not 0 <= tolerance <= asset.usable_mwh or not 1 <= duration <= len(timeline):
        raise ValueError("The preview has invalid recovery constraints")
    if not np.isfinite(rows[POSITION_FIELDS].to_numpy(dtype=float)).all():
        raise ValueError("The preview contains invalid confirmed positions")
    reserve = reserve_obligation(rows, duration, tolerance)
    recovery = recovery_index(timeline, reserve)
    if report["recovery_start_index"] != recovery:
        raise ValueError("The preview does not protect the required recovery window")
    offered = rows.offered_mw.to_numpy(dtype=float)
    low, high = fill_envelope(rows, asset, offered, rows.limit_eur_mwh.to_numpy(dtype=float), tolerance, recovery, duration)
    cap = np.where(offered < 0., rows.buy_cap_mw, rows.sell_cap_mw)
    confirmed = asset.initial_soc_mwh + np.cumsum(charge_change(rows.committed_mwh.to_numpy(dtype=float), asset))
    if (not np.isfinite(cap).all() or (np.abs(offered) > cap + EPSILON).any()
            or np.count_nonzero(offered) != report["active_orders"]
            or not np.allclose(rows.confirmed_soc_mwh, confirmed, atol=EPSILON, rtol=0.)
            or not np.allclose(rows.minimum_fill_soc_mwh, low, atol=EPSILON, rtol=0.)
            or not np.allclose(rows.maximum_fill_soc_mwh, high, atol=EPSILON, rtol=0.)):
        raise ValueError("The preview orders, liquidity or charge bounds do not reconcile")
    return rows


def intraday_status(report, now):
    read_preview(report)
    gate = utc_timestamp(report["expires_utc"])
    age = (now - utc_timestamp(report["oldest_input_received_utc"])).total_seconds() / 3600.
    if now < utc_timestamp(report["as_of_utc"]):
        status = "future_snapshot"
    elif now >= gate:
        status = "auction_closed"
    elif age > report["max_age_hours"]:
        status = "input_stale"
    elif report["historical_snapshot"]:
        status = "historical_snapshot"
    else:
        status = "ready_for_shadow_review"
    return {"status": status, "market": report["market"], "expires_utc": gate.isoformat(),
            "checked_utc": now.isoformat(), "oldest_input_age_hours": age, "active_orders": report["active_orders"]}
