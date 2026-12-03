"""Optimize hindsight trades under the rolling replay's public-tape fill assumptions."""

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from datetime import date
from numbers import Real
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .activation_risk import protect_repeated_calls
from .afrr_capacity_hindsight import add_capacity_bids, fixed_mode_call_shifts, guard_capacity, guard_single_call
from .auction_history import confirmed_issues
from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction
from .dispatch import (
    Battery, TradingCosts, add_day_ahead_fill_guard, add_power_wear, battery_for_delivery, battery_model, make_solver,
    power_wear_at, solve_dispatch,
)
from .ida1 import AuctionAssumptions, BASELINE, auction_quote_limits, clear_bids, scheduled_dispatch
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .reserve import stress_margins
from .reserve_activation import activation_ledger, clamp_recovery_soc
from .reserve_commitment import ReserveCommitment, charge_change
from .rolling_continuous import ADAPTIVE, RECENT, STEP, archive_days, continuous_windows, fills_in_window, read_tape, reopening_time

LOT_MWH = 0.025
MARKET_CASH_FIELDS = ("DA", "IDA1", "IDA2", "IDA3", "Continuous", "aFRR capacity", "aFRR energy", "Imbalance", "Battery costs")


def replay_market_cash(dispatch, *, capacity_eur=0., activation_eur=0., imbalance_eur=None, net_eur=None):
    cash = dict.fromkeys(MARKET_CASH_FIELDS, 0.)
    for market in MARKET_CASH_FIELDS[:5]:
        prefix = market.lower()
        columns = [dispatch[column].sum() if column in dispatch else 0.
                   for column in (f"{prefix}_trade_eur", f"{prefix}_fee_eur", f"{prefix}_revenue_tax_eur")]
        cash[market] = float(columns[0] - columns[1] - columns[2])
    imbalance = dispatch["imbalance_eur"].sum() if imbalance_eur is None else imbalance_eur
    cash.update({"aFRR capacity": float(capacity_eur), "aFRR energy": float(activation_eur), "Imbalance": float(imbalance)})
    total = dispatch["net_eur"].sum() if net_eur is None else net_eur
    cash["Battery costs"] = float(total - sum(cash.values()))
    return cash


@dataclass(frozen=True)
class Opportunity:
    period: int
    buy_mwh: float
    sell_mwh: float
    buy_cost: float
    sell_credit: float
    buy_tiers: tuple[tuple[float, float], ...] = ()
    sell_tiers: tuple[tuple[float, float], ...] = ()
    fee_eur_mwh: float = 0.


@dataclass(frozen=True)
class TradingBatch:
    time: pd.Timestamp
    orders: tuple[Opportunity, ...]
    market: str
    result_at: pd.Timestamp | None = None


@dataclass(frozen=True)
class BenchmarkSolution:
    feasible_eur: float | None
    upper_eur: float
    capacity_eur: float | None = None
    awarded_mw_intervals: float | None = None
    used_day_ahead_fallback: bool = False
    used_auction_floor: bool = False
    market_cash: dict[str, float] | None = None


@dataclass(frozen=True)
class FixedReserve:
    schedule_mwh: np.ndarray
    trading_eur: float
    capacity_eur: float
    award_mw: np.ndarray
    fractions: np.ndarray
    rates: np.ndarray
    export_first: bool


def auction_opportunities(stage, timeline, battery, assumptions, *, quote_quantiles=()):
    rows, estimates, inputs = stage
    if inputs is None:
        return ()
    volume, _, _ = inputs
    buy_mw, sell_mw = submitted_caps(volume, battery, assumptions)
    prices = rows["ida_price"].where(rows["ida_status"].eq("cleared")).to_numpy()
    choices = [auction_quote_limits(estimates, assumptions, q) for q in (None, *quote_quantiles)]
    buy_limit = np.maximum.reduce([limits[0] for limits in choices])
    sell_limit = np.minimum.reduce([limits[1] for limits in choices])
    buy = -clear_bids(-buy_mw, buy_limit, prices,
                      rows["ida_buy_volume"].to_numpy(), rows["ida_sell_volume"].to_numpy(), 0.25, assumptions)
    sell = clear_bids(sell_mw, sell_limit, prices,
                      rows["ida_buy_volume"].to_numpy(), rows["ida_sell_volume"].to_numpy(), 0.25, assumptions)
    periods = timeline.get_indexer(rows.index)
    if (periods < 0).any():
        raise ValueError("Auction products do not align with the battery delivery timeline")
    return tuple(Opportunity(int(periods[i]), buy[i], sell[i], prices[i] + assumptions.fee_eur_mwh,
                             prices[i] - assumptions.fee_eur_mwh, fee_eur_mwh=assumptions.fee_eur_mwh)
                 for i in np.flatnonzero((buy > 0) | (sell > 0)))


def submitted_caps(volume, battery, assumptions):
    caps = np.floor(volume * assumptions.opposing_volume_share * 10 + 1e-7) / 10
    capped = np.minimum(caps, [battery.import_mw, battery.export_mw])
    return (np.floor(capped * 10 + 1e-7) / 10).T


def quote_tiers(pairs, side):
    """Discard quotes with both a worse price and no extra realized volume."""
    best_volume = 0.
    tiers = []
    for mwh, price in sorted(pairs, key=lambda pair: (-side * pair[1], -pair[0])):
        if mwh > best_volume:
            best_volume = mwh
            tiers.append((mwh, price))
    return tuple(tiers)


def continuous_batches(timeline, tape, start, stop, anchor, battery, assumptions, slippage, *, quote_levels=(), price_model=None):
    windows = continuous_windows(timeline, tape, start, stop, anchor, assumptions.opposing_volume_share,
                                 use_recent=True, require_reopening_prints=True)
    for decision, estimates, volume, observed, closes in windows:
        if price_model is not None:
            _, estimates, _ = price_model.predict_window(timeline, decision, stop, closes, anchor, estimates, volume, observed)
        limits = [auction_quote_limits(estimates, assumptions, q) for q in (None, *quote_levels)]
        buy_mw, sell_mw = submitted_caps(volume, battery, assumptions)
        orders = []
        for t in np.flatnonzero((buy_mw > 0) | (sell_mw > 0)):
            expiry = min(decision + STEP, stop, closes[t])
            buy = quote_tiers(((-fills_in_window(tape, t, decision, expiry, -buy_mw[t], price[t],
                                                assumptions.opposing_volume_share, slippage), price[t] + assumptions.fee_eur_mwh)
                               for price, _ in limits), -1)
            sell = quote_tiers(((fills_in_window(tape, t, decision, expiry, sell_mw[t], price[t],
                                                assumptions.opposing_volume_share, slippage), price[t] - assumptions.fee_eur_mwh)
                                for _, price in limits), 1)
            if buy or sell:
                buy_mwh_cap, buy_price = (buy[-1][0], buy[0][1]) if buy else (0., 0.)
                sell_mwh_cap, sell_price = (sell[-1][0], sell[0][1]) if sell else (0., 0.)
                orders.append(Opportunity(int(t), buy_mwh_cap, sell_mwh_cap, buy_price, sell_price,
                                          buy if len(buy) > 1 else (), sell if len(sell) > 1 else (), assumptions.fee_eur_mwh))
        if orders:
            yield TradingBatch(decision, tuple(orders), "Continuous")


def available_batches(day, timeline, stages, tape, anchor, battery, auctions, continuous, slippage, *, reserve_known_at=None,
                      quote_quantiles=(), continuous_quote_levels=(), continuous_model=None, include_ida1=False):
    earliest = stages[Market.IDA1][day][0]
    issue = confirmed_issues(earliest["volume_report_issued_at"], Market.DAY_AHEAD.auction_gate(day.date()))
    da_published = issue.max() if issue.notna().all() else pd.NaT
    reopening = None
    for market in AUCTIONS:
        stage = stages[market][day]
        gate = stage[0]["gate"].iat[0]
        if reopening is not None and pd.notna(da_published):
            start = max(reopening, da_published)
            if reserve_known_at is not None:
                start = max(start, reserve_known_at)
            yield from continuous_batches(timeline, tape, start, gate, anchor,
                                          battery, continuous, slippage, quote_levels=continuous_quote_levels,
                                          price_model=continuous_model)
        orders = () if reserve_known_at is not None and market == Market.IDA1 and not include_ida1 else auction_opportunities(
            stage, timeline, battery, auctions, quote_quantiles=quote_quantiles,
        )
        if orders:
            issued = stage[0]["ida_published_at"]
            published = issued.max() if issued.notna().all() else pd.NaT
            yield TradingBatch(gate, orders, market.value, published)
        reopening = reopening_time(stage, gate)
    if pd.notna(da_published):
        last = pd.Timestamp(continuous_gate(timeline[-1]))
        yield from continuous_batches(timeline, tape, max(reopening, da_published), last, anchor,
                                      battery, continuous, slippage, quote_levels=continuous_quote_levels,
                                      price_model=continuous_model)


def check_continuous_fills(day, timeline, baseline, delivered, batches, orders, fee):
    """Confirm that the benchmark can settle every recorded fill at its original limit."""
    by_window = {(batch.time, order.period): order for batch in batches if batch.market == "Continuous" for order in batch.orders}
    positions = timeline.get_indexer(orders["delivery_utc"])
    if (positions < 0).any():
        raise ValueError("A calibrated order is outside the benchmark delivery timeline")
    volume = np.zeros(len(timeline))
    for period, row in zip(positions, orders.itertuples(), strict=True):
        if not row.filled_mwh:
            continue
        opportunity = by_window.get((row.decision_utc, period))
        if opportunity is not None:
            cap, price = ((opportunity.sell_mwh, opportunity.sell_credit + fee) if row.filled_mwh > 0
                          else (opportunity.buy_mwh, opportunity.buy_cost - fee))
            if abs(row.filled_mwh) <= cap + 1e-8 and abs(row.limit_eur_mwh - price) < 1e-8:
                volume[period] += row.filled_mwh
                continue
        raise ValueError(f"{day:%Y-%m-%d}: the calibrated benchmark cannot reproduce a recorded continuous fill")
    base_position = baseline["exported_mwh"].to_numpy() - baseline["imported_mwh"].to_numpy()
    auction_fills = delivered[[f"ida{i}_filled_mwh" for i in (1, 2, 3)]].sum(axis=1).to_numpy()
    if (not np.allclose(base_position * baseline["price_eur_mwh"], delivered["da_trade_eur"].to_numpy(), atol=1e-6, rtol=0)
            or not np.allclose(base_position + auction_fills + volume, delivered["scheduled_mwh"], atol=1e-6, rtol=0)):
        raise ValueError(f"{day:%Y-%m-%d}: calibrated order fills do not reconcile to the benchmark's starting position")


def reserve_meter(model, t, scheduled, fractions, calls, export_first, battery, costs, *, opening_soc=None):
    up, down = fractions
    sequence = [(up, calls[0]), (max(0., 1 - up - down), 0.), (down, -calls[1])]
    if not export_first:
        sequence.reverse()
    segments = [(fraction, delta_mw) for fraction, delta_mw in sequence if fraction > 0]
    block = model.activation[t]
    block.segment = pyo.RangeSet(0, len(segments) - 1)
    block.charge = pyo.Var(block.segment, domain=pyo.NonNegativeReals)
    block.discharge = pyo.Var(block.segment, domain=pyo.NonNegativeReals)
    add_power_wear(block, block.discharge, [fraction * .25 for fraction, _ in segments], costs)
    block.charging = pyo.Var(block.segment, domain=pyo.Binary)
    block.balance = pyo.ConstraintList()
    soc = model.soc[t - 1] if t else battery.initial_soc_mwh if opening_soc is None else opening_soc
    for index, (fraction, delta_mw) in enumerate(segments):
        duration = fraction * 0.25
        charge, discharge = block.charge[index], block.discharge[index]
        block.balance.add(discharge - charge == fraction * scheduled + delta_mw * duration)
        block.balance.add(charge <= battery.import_mw * duration * block.charging[index])
        block.balance.add(discharge <= battery.export_mw * duration * (1 - block.charging[index]))
        soc = soc + charge * battery.charge_efficiency - discharge / battery.discharge_efficiency
        block.balance.add(pyo.inequality(0, soc, battery.usable_mwh))
    model.import_limit[t].deactivate()
    model.export_limit[t].deactivate()
    block.balance.add(sum(block.charge.values()) == model.charge[t])
    block.balance.add(sum(block.discharge.values()) == model.discharge[t])
    return sum(power_wear_at(block, j) for j in block.segment)


def build_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                    *, fixed_day_ahead=None, fractional_lots=False, fixed_reserve=None, joint_reserve=None,
                    opening_bounds=None, closing_bounds=None, minimum_day_ahead_fill=1., day_ahead_recovery_periods=None,
                    revisable_overnight_bounds=None):
    """Build one day of realized trading and expose its charge endpoints for linking."""
    if (opening_bounds is not None or closing_bounds is not None) and (fixed_day_ahead is not None or fixed_reserve is not None):
        raise ValueError("Variable charge endpoints require a free day-ahead schedule")
    if joint_reserve is not None and (fixed_reserve is not None or fixed_day_ahead is not None
            or any(t >= recovery_start for t, _ in joint_reserve.menus)
            ):
        raise ValueError("Joint capacity hindsight needs free energy bids and reserve-free recovery")
    if revisable_overnight_bounds is not None:
        low_soc, high_soc = revisable_overnight_bounds
        if (any(stage is not None for stage in (fixed_day_ahead, fixed_reserve, joint_reserve))
                or minimum_day_ahead_fill != 1. or not 0 <= low_soc <= high_soc <= battery.usable_mwh
                or any(batch.market not in (Market.IDA1, Market.IDA2, Market.IDA3) for batch in batches)):
            raise ValueError("Overnight target revisions require a free energy auction benchmark")
    periods = len(prices)
    hours = np.full(periods, 0.25)
    model = pyo.ConcreteModel()
    if opening_bounds is not None:
        model.opening_soc = pyo.Var(bounds=opening_bounds)
        opening = model.opening_soc
    else:
        opening = battery.initial_soc_mwh
    model.transfer_attributes_from(battery_model(hours, battery, opening_soc=opening, fix_terminal=closing_bounds is None))
    if closing_bounds is not None:
        model.soc[periods - 1].bounds = closing_bounds
        target = model.soc[periods - 1]
    else:
        target = battery.target_soc_mwh
    stage_target = target
    max_buy, max_sell = battery.import_mw / 4, battery.export_mw / 4
    if fixed_reserve is not None:
        if fixed_day_ahead is not None or fixed_reserve.award_mw[recovery_start:].any():
            raise ValueError("Fixed reserve already sets the energy position and requires reserve-free recovery")
        checked = scheduled_dispatch(fixed_reserve.schedule_mwh, hours, battery, solver)
        imports, exports, inventory = list(checked.imported_mwh), list(checked.exported_mwh), list(checked.soc_mwh)
        low, high = fixed_reserve.schedule_mwh.copy(), fixed_reserve.schedule_mwh.copy()
        signed_cash = fixed_reserve.award_mw * fixed_reserve.fractions * fixed_reserve.rates * hours[:, None]
        da_profit = fixed_reserve.trading_eur + fixed_reserve.capacity_eur + (signed_cash[:, 0] - signed_cash[:, 1]).sum()
    elif fixed_day_ahead is None:
        model.da = pyo.Block(concrete=True)
        model.da.transfer_attributes_from(battery_model(hours, battery, opening_soc=opening,
                                                        fix_terminal=closing_bounds is None and revisable_overnight_bounds is None))
        if revisable_overnight_bounds is not None:
            stage_target = model.da.soc[periods - 1]
            stage_target.bounds = revisable_overnight_bounds
        elif closing_bounds is not None:
            model.da.closing_soc = pyo.Constraint(expr=model.da.soc[periods - 1] == target)
        add_day_ahead_fill_guard(model.da, hours, battery, minimum_day_ahead_fill, day_ahead_recovery_periods,
                                start=opening, target=target)
        imports = list(model.da.charge.values())
        exports = list(model.da.discharge.values())
        inventory = list(model.da.soc.values())
        low, high = np.full(periods, -max_buy), np.full(periods, max_sell)
    else:
        checked = scheduled_dispatch(fixed_day_ahead, hours, battery, solver)
        if not np.isclose(checked.soc_mwh[-1], battery.target_soc_mwh, atol=1e-6, rtol=0):
            raise ValueError("The fixed day-ahead schedule must reach its closing charge target")
        imports = list(checked.imported_mwh)
        exports = list(checked.exported_mwh)
        inventory = list(checked.soc_mwh)
        low, high = fixed_day_ahead.copy(), fixed_day_ahead.copy()
    if fixed_reserve is None:
        da_tax = costs.sale_tax(prices, "DA")
        da_profit = sum((prices[t] - da_tax[t]) * exports[t] - prices[t] * imports[t] for t in range(periods))
    model.batch = pyo.Block(range(len(batches)))
    trading_profit = 0
    market_cash = {"DA": da_profit}
    pending_auctions = []
    lot_domain = pyo.NonNegativeReals if fractional_lots else pyo.NonNegativeIntegers
    if joint_reserve is not None:
        add_capacity_bids(model, joint_reserve)
        reserve_periods = sorted({t for t, _ in joint_reserve.menus})
        model.reserve_gate = pyo.Block(concrete=True)

        def protect_repeat(block, availability):
            if joint_reserve.repeat_fractions is not None:
                sizes = {key: getattr(value, availability) for key, value in model.capacity.items()}
                up, down = ([sizes.get((t, side), 0.) for t in model.period] for side in range(2))
                shifts = None
                if joint_reserve.mode_specific_efficiency:
                    shifts = fixed_mode_call_shifts(block, model.capacity, joint_reserve, battery, periods, availability)
                protect_repeated_calls(block, inventory, up, down, joint_reserve.repeat_fractions,
                                       battery, joint_reserve.terminal_margin_mwh, recovery_start,
                                       combine_full_call=joint_reserve.combine_full_call,
                                       allow_mode_switch=joint_reserve.allow_mode_switch, full_call_shifts=shifts,
                                       target_soc=target, opening_soc=opening)

        def before_awards():
            positions = {t: exports[t] - imports[t] for t in reserve_periods}
            model.reserve_gate.nominal = pyo.Expression(model.period, rule=lambda _, t: exports[t] - imports[t])
            guard_capacity(model.reserve_gate, model.capacity, positions, reserve_periods, max_buy, max_sell,
                           availability="offered", allow_mode_switch=joint_reserve.allow_mode_switch)
            guard_single_call(model.reserve_gate, model.capacity, imports, exports, inventory, battery, recovery_start,
                              availability="offered", allow_mode_switch=joint_reserve.allow_mode_switch,
                              terminal_margin_mwh=joint_reserve.terminal_margin_mwh, target_soc=target)
            protect_repeat(model.reserve_gate, "offered")
            model.reserve_gate.pending = pyo.ConstraintList()
            for t, side in joint_reserve.menus:
                offered = model.capacity[t, side].offered * hours[t]
                for published, sent in pending_auctions:
                    if pd.isna(published) or published >= joint_reserve.gate:
                        model.reserve_gate.pending.add(offered <= (max_buy + max_sell) * (1 - sent))

        reserve_ready = False

    for index, batch in enumerate(batches):
        if joint_reserve is not None and not reserve_ready and joint_reserve.gate <= batch.time:
            before_awards()
            reserve_ready = True
        block = model.batch[index]
        batch_cash = 0.
        orders = {order.period: order for order in batch.orders}
        def credit(price, order):
            return price - costs.sale_tax(price + order.fee_eur_mwh, batch.market)
        if len(orders) != len(batch.orders):
            raise ValueError("Allow only one order per market, decision time and contract")
        block.contract = pyo.Set(initialize=sorted(orders))
        block.buy = pyo.Var(block.contract, domain=lot_domain,
                            bounds=lambda b, t: (0, int(round(orders[t].buy_mwh / LOT_MWH))))
        block.sell = pyo.Var(block.contract, domain=lot_domain,
                             bounds=lambda b, t: (0, int(round(orders[t].sell_mwh / LOT_MWH))))
        # Opposite fills at the same decision can be canceled without changing
        # inventory. A side binary is only needed when canceling would lose cash.
        both = [t for t, order in orders.items() if order.buy_mwh and order.sell_mwh
                and order.buy_cost < credit(order.sell_credit, order)]
        block.is_buy = pyo.Var(both, domain=pyo.Binary)
        block.choice = pyo.ConstraintList()
        tiers = {(t, side, q): (int(round(mwh / LOT_MWH)), price)
                 for t, order in orders.items() for side, options in ((-1, order.buy_tiers), (1, order.sell_tiers))
                 for q, (mwh, price) in enumerate(options)}
        if tiers:
            block.tier = pyo.Set(initialize=tuple(tiers), dimen=3)
            block.tier_lots = pyo.Var(block.tier, domain=lot_domain, bounds=lambda b, t, side, q: (0, tiers[t, side, q][0]))
            block.tier_selected = pyo.Var(block.tier, domain=pyo.Binary)
            for key, (volume, price) in tiers.items():
                block.choice.add(block.tier_lots[key] <= volume * block.tier_selected[key])
                unit_cash = credit(price, orders[key[0]]) if key[1] > 0 else -price
                batch_cash += LOT_MWH * unit_cash * block.tier_lots[key]
        total_lots = sum(block.buy.values()) + sum(block.sell.values())
        max_lots = sum(block.buy[t].ub + block.sell[t].ub for t in orders)
        if revisable_overnight_bounds is not None:
            block.target_soc = pyo.Var(bounds=revisable_overnight_bounds)
            expected_target = stage_target
            stage_target = block.target_soc
        for release, submitted in pending_auctions:
            if pd.isna(release) or release >= batch.time:
                block.choice.add(total_lots <= max_lots * (1 - submitted))
                if revisable_overnight_bounds is not None:
                    allowed_change = (high_soc - low_soc) * (1 - submitted)
                    block.choice.add(stage_target - expected_target <= allowed_change)
                    block.choice.add(expected_target - stage_target <= allowed_change)
        if batch.result_at is not None and orders:
            block.submitted = pyo.Var(domain=pyo.Binary)
            block.choice.add(total_lots <= max_lots * block.submitted)
            pending_auctions.append((batch.result_at, block.submitted))
        for t in both:
            block.choice.add(block.buy[t] <= block.buy[t].ub * block.is_buy[t])
            block.choice.add(block.sell[t] <= block.sell[t].ub * (1 - block.is_buy[t]))

        # Periods without a new fill retain the expressions from the preceding batch.
        previous = {t: exports[t] - imports[t] for t in orders}
        for t, order in orders.items():
            low[t] = max(-max_buy, low[t] - order.buy_mwh)
            high[t] = min(max_sell, high[t] + order.sell_mwh)
        crossing = [t for t in orders if low[t] < -1e-9 and high[t] > 1e-9]
        block.charge = pyo.Var(crossing, bounds=lambda b, t: (0, -low[t]))
        block.discharge = pyo.Var(crossing, bounds=lambda b, t: (0, high[t]))
        block.charging = pyo.Var(crossing, domain=pyo.Binary)
        block.position = pyo.ConstraintList()
        for t, order in orders.items():
            net = previous[t] + LOT_MWH * (block.sell[t] - block.buy[t])
            if fixed_reserve is not None:
                committed_up, committed_down = fixed_reserve.award_mw[t] * hours[t]
                block.position.add(pyo.inequality(-max_buy + committed_down, net, max_sell - committed_up))
            if t in crossing:
                imports[t], exports[t] = block.charge[t], block.discharge[t]
                block.position.add(imports[t] <= -low[t] * block.charging[t])
                block.position.add(exports[t] <= high[t] * (1 - block.charging[t]))
                block.position.add(exports[t] - imports[t] == net)
            else:
                block.position.add(pyo.inequality(-max_buy, net, max_sell))
                imports[t], exports[t] = (-net, 0) if high[t] <= 1e-9 else (0, net)
            for side, lots, options, price in ((-1, block.buy[t], order.buy_tiers, order.buy_cost),
                                               (1, block.sell[t], order.sell_tiers, order.sell_credit)):
                if options:
                    keys = [(t, side, q) for q in range(len(options))]
                    block.choice.add(lots == sum(block.tier_lots[key] for key in keys))
                    block.choice.add(sum(block.tier_selected[key] for key in keys) <= 1)
                else:
                    unit_cash = credit(price, order) if side > 0 else -price
                    batch_cash += LOT_MWH * unit_cash * lots
        trading_profit += batch_cash
        market_cash[batch.market] = market_cash.get(batch.market, 0.) + batch_cash

        if joint_reserve is not None and reserve_ready:
            affected_reserve = sorted(set(orders).intersection(reserve_periods))
            guard_capacity(block, model.capacity, {t: exports[t] - imports[t] for t in affected_reserve}, affected_reserve,
                           max_buy, max_sell, availability="award", allow_mode_switch=joint_reserve.allow_mode_switch)

        first = min(orders, default=periods)
        affected = range(first, periods)
        block.soc = pyo.Var(affected, bounds=(0, battery.usable_mwh))
        block.inventory = pyo.ConstraintList()
        previous_soc = inventory[first - 1] if first else opening
        for t in affected:
            delta = battery.charge_efficiency * imports[t] - exports[t] / battery.discharge_efficiency
            block.inventory.add(block.soc[t] == previous_soc + delta)
            previous_soc = block.soc[t]
            inventory[t] = previous_soc
        end = inventory[-1]
        block.end_margin = pyo.ConstraintList()
        block.end_margin.add(end >= stage_target - tolerance)
        block.end_margin.add(end <= stage_target + tolerance)
        if recovery_start > first or (recovery_start and revisable_overnight_bounds is not None):
            remaining = hours[recovery_start:].sum()
            checkpoint = inventory[recovery_start - 1]
            block.end_margin.add(checkpoint >= stage_target - remaining * battery.import_mw * battery.charge_efficiency)
            block.end_margin.add(checkpoint <= stage_target + remaining * battery.export_mw / battery.discharge_efficiency)

    if revisable_overnight_bounds is not None:
        model.target_delivery = pyo.Constraint(expr=stage_target == target)
    if joint_reserve is not None:
        if not reserve_ready:
            before_awards()
        model.reserve_delivery = pyo.Block(concrete=True)
        positions = {t: exports[t] - imports[t] for t in reserve_periods}
        guard_capacity(model.reserve_delivery, model.capacity, positions, reserve_periods, max_buy, max_sell,
                       availability="award", allow_mode_switch=joint_reserve.allow_mode_switch)
        guard_single_call(model.reserve_delivery, model.capacity, imports, exports, inventory, battery, recovery_start,
                          availability="award", allow_mode_switch=joint_reserve.allow_mode_switch,
                          terminal_margin_mwh=joint_reserve.terminal_margin_mwh, target_soc=target)
        protect_repeat(model.reserve_delivery, "award")
    # Always close physical delivery at the target SOC. Allow only real imbalance in the recovery window.
    late = range(recovery_start, periods)
    repair_limit = max_buy + max_sell
    model.raise_export = pyo.Var(late, domain=pyo.Binary) if joint_reserve is not None else pyo.Var(domain=pyo.Binary)
    model.over = pyo.Var(late, bounds=(0, repair_limit))
    model.under = pyo.Var(late, bounds=(0, repair_limit))
    model.delivery = pyo.ConstraintList()
    activation_wear = {}
    if fixed_reserve is not None:
        active = np.flatnonzero(np.any((fixed_reserve.award_mw > 0) & (fixed_reserve.fractions > 0), axis=1)).tolist()
        model.activation = pyo.Block(active)
    if joint_reserve is not None:
        active = sorted({t for t, side in joint_reserve.menus if joint_reserve.fractions[t, side] > 0})
        model.activation = pyo.Block(active)
        market_cash["aFRR capacity"] = sum(block.cash for block in model.capacity.values())
        trading_profit += market_cash["aFRR capacity"]
        model.energy_and_capacity_eur = pyo.Expression(expr=da_profit + trading_profit)
        model.nominal = pyo.Expression(model.period, rule=lambda _, t: exports[t] - imports[t])
        model.recovery_below = pyo.Var(late, domain=pyo.Binary)
        model.recovery_above = pyo.Var(late, domain=pyo.Binary)
        activation_income = sum((1 if side == 0 else -1) * block.call * joint_reserve.fractions[t, side]
                                * joint_reserve.rates[t, side] * hours[t] for (t, side), block in model.capacity.items())
    else:
        activation_income = 0.
    for t in model.period:
        scheduled = exports[t] - imports[t]
        metered = model.discharge[t] - model.charge[t]
        if t in late:
            model.delivery.add(metered == scheduled + model.over[t] - model.under[t])
            exporting = model.raise_export[t] if joint_reserve is not None else model.raise_export
            model.delivery.add(model.over[t] <= repair_limit * exporting)
            model.delivery.add(model.under[t] <= repair_limit * (1 - exporting))
            if joint_reserve is not None:
                proposed = ((model.soc[t - 1] if t else opening) + battery.charge_efficiency * imports[t]
                            - exports[t] / battery.discharge_efficiency)
                max_change = max(max_buy * battery.charge_efficiency, max_sell / battery.discharge_efficiency)
                clamp_recovery_soc(model.delivery, proposed, model.soc[t], model.recovery_below[t], model.recovery_above[t],
                                   battery, (periods - t - 1) * hours[t], max_change,
                                   target_soc=target if closing_bounds is not None else None)
        elif fixed_reserve is not None and t in model.activation:
            activation_wear[t] = reserve_meter(model, t, scheduled, fixed_reserve.fractions[t], fixed_reserve.award_mw[t],
                                                fixed_reserve.export_first, battery, costs)
        elif joint_reserve is not None and t in model.activation:
            calls = [model.capacity[t, side].call if (t, side) in model.capacity else 0. for side in range(2)]
            activation_wear[t] = reserve_meter(model, t, scheduled, joint_reserve.fractions[t], calls,
                                                joint_reserve.export_first, battery, costs, opening_soc=opening)
        else:
            model.delivery.add(metered == scheduled)
    market_cash["aFRR energy"] = activation_income
    market_cash["Imbalance"] = sum(up[t] * model.over[t] - down[t] * model.under[t] for t in late)
    net = da_profit + trading_profit + activation_income + market_cash["Imbalance"]
    add_power_wear(model, {t: model.discharge[t] for t in model.period if t not in activation_wear}, hours, costs)
    net -= sum(import_fee * imports[t] + costs.marginal_import_eur_mwh * model.charge[t]
               + costs.marginal_export_eur_mwh * model.discharge[t] + power_wear_at(model, t) for t in model.period)
    net -= sum(activation_wear.values())
    model.net_eur = pyo.Expression(expr=net)
    if fixed_reserve is None:
        market_cash["Battery costs"] = net - sum(market_cash.values())
        model.market_cash = pyo.Expression(MARKET_CASH_FIELDS, rule=lambda _, market: market_cash.get(market, 0.))
    return model


def solve_benchmark_model(model, solver, *, known_upper_eur=None):
    name, backend = solver
    # Reference incumbents must pass the independent 1e-7 MWh activation audit,
    # including empty/full overnight boundaries. Restore the caller's options
    # so these reference tolerances do not change its trading solves.
    precise = {"FeasibilityTol": 1e-9, "IntFeasTol": 1e-9} if name == "gurobi" else {
        "primal_feasibility_tolerance": 1e-9, "mip_feasibility_tolerance": 1e-9}
    original = dict(backend.options)
    try:
        result = backend.solve(model, load_solutions=False, options=precise)
    finally:
        # Some persistent adapters retain per-call options in their config.
        backend.options.clear()
        backend.options.update(original)
    termination = result.solver.termination_condition
    if termination not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"{name} returned {termination} while solving the hindsight benchmark")
    bound = result.problem.upper_bound
    if not isinstance(bound, Real) or not np.isfinite(bound):
        if known_upper_eur is None:
            raise RuntimeError(f"{name} did not certify a finite hindsight upper bound ({termination})")
        bound = known_upper_eur
    if not len(result.solution) or getattr(result.problem, "number_of_solutions", None) == 0:
        return BenchmarkSolution(None, float(bound))
    model.solutions.load_from(result)
    feasible = float(pyo.value(model.objective))
    cash = {market: float(pyo.value(value)) for market, value in model.market_cash.items()} if hasattr(model, "market_cash") else None
    return BenchmarkSolution(feasible, max(float(bound), feasible), market_cash=cash)


def solve_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                    *, fixed_day_ahead=None, fractional_lots=False, fixed_reserve=None, joint_reserve=None,
                    minimum_day_ahead_fill=1., day_ahead_recovery_periods=None, fallback_solver=None, auction_floor_solver=None):
    """Bound hindsight profit under realized position limits and one-way SOC repair."""
    model = build_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                            fixed_day_ahead=fixed_day_ahead, fractional_lots=fractional_lots,
                            fixed_reserve=fixed_reserve, joint_reserve=joint_reserve,
                            minimum_day_ahead_fill=minimum_day_ahead_fill,
                            day_ahead_recovery_periods=day_ahead_recovery_periods)
    model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
    result = solve_benchmark_model(model, solver)
    free_energy = fixed_day_ahead is None and fixed_reserve is None and joint_reserve is None
    if result.feasible_eur is None and fallback_solver is not None and free_energy:
        # A day-ahead-only plan with no deviations or later orders is feasible in the full model.
        hours = np.full(len(prices), .25)
        day_ahead_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + import_fee)
        plan = solve_dispatch(prices, hours, battery, day_ahead_costs, fallback_solver,
                              minimum_day_ahead_fill=minimum_day_ahead_fill, day_ahead_recovery_periods=day_ahead_recovery_periods)
        feasible = float(plan.settle(prices, day_ahead_costs, hours=hours).sum())
        if feasible > result.upper_eur + .02:
            raise RuntimeError("The hindsight bound excludes a feasible day-ahead-only plan")
        cash = dict.fromkeys(MARKET_CASH_FIELDS, 0.)
        tax = costs.sale_tax(prices, "DA")
        cash["DA"] = float(((prices - tax) * plan.exported_mwh - prices * plan.imported_mwh).sum())
        cash["Battery costs"] = feasible - cash["DA"]
        result = BenchmarkSolution(feasible, max(result.upper_eur, feasible), used_day_ahead_fallback=True, market_cash=cash)
    if auction_floor_solver is not None and free_energy and (result.feasible_eur is None or result.feasible_eur < result.upper_eur - .02):
        auctions = tuple(batch for batch in batches if batch.market in AUCTIONS)
        if auctions and len(auctions) < len(batches):
            restricted = build_benchmark(prices, up, down, auctions, recovery_start, tolerance, battery, costs, import_fee,
                                         auction_floor_solver, fractional_lots=fractional_lots,
                                         minimum_day_ahead_fill=minimum_day_ahead_fill,
                                         day_ahead_recovery_periods=day_ahead_recovery_periods)
            restricted.objective = pyo.Objective(expr=restricted.net_eur, sense=pyo.maximize)
            auction_result = solve_benchmark_model(restricted, auction_floor_solver, known_upper_eur=result.upper_eur)
            feasible = auction_result.feasible_eur
            if feasible is not None and (result.feasible_eur is None or feasible > result.feasible_eur):
                if feasible > result.upper_eur + .02:
                    raise RuntimeError("The hindsight bound excludes a feasible auction-only plan")
                result = replace(result, feasible_eur=feasible, upper_eur=max(result.upper_eur, feasible),
                                 used_auction_floor=True, market_cash=auction_result.market_cash)
    if joint_reserve is not None and result.feasible_eur is not None:
        schedule = np.array([pyo.value(model.nominal[t]) for t in model.period])
        pre_award = np.array([pyo.value(model.reserve_gate.nominal[t]) for t in model.period])
        if joint_reserve.mode_specific_efficiency:
            # An inactive schedule can carry a tiny signed residual in an
            # incumbent. Resolve it as idle before applying the directional rate.
            for position in (schedule, pre_award):
                position[np.abs(position) <= 1e-8] = 0.
        awards, offers, fractions = (np.zeros((len(schedule), 2)) for _ in range(3))
        for (t, side), block in model.capacity.items():
            offers[t, side] = round(pyo.value(block.offered))
            awards[t, side] = round(pyo.value(block.award))
            if awards[t, side] > 0 and pyo.value(block.call) > .5:
                fractions[t, side] = joint_reserve.fractions[t, side]
        for stage, position, obligation in (("capacity bid", pre_award, offers), ("delivery", schedule, awards)):
            margins = stress_margins(position, obligation[:, 0], obligation[:, 1], battery, 1, joint_reserve.terminal_margin_mwh)
            if min(margins) < -1e-6:
                raise RuntimeError("The joint hindsight schedule failed the full-call reserve check")
            if joint_reserve.repeat_fractions is not None:
                guard = ReserveCommitment(obligation[:, 0], obligation[:, 1], 1, joint_reserve.terminal_margin_mwh,
                                          joint_reserve.allow_mode_switch, joint_reserve.repeat_fractions,
                                          joint_reserve.combine_full_call, joint_reserve.mode_specific_efficiency)
                duration = np.full(len(position), .25)
                if not guard.baseline_is_feasible(position, duration, battery, recovery_start, None):
                    lower, upper, minimum, maximum = guard.position_bounds(position, duration, battery, recovery_start, None)
                    charge = battery.initial_soc_mwh + np.cumsum(charge_change(position, battery))
                    excess = max((lower - position).max(), (position - upper).max(),
                                 (minimum - charge).max(), (charge - maximum).max())
                    raise RuntimeError(f"Joint hindsight {stage} exceeds the repeated-call limits by {excess:.9f} MWh")
        rows = pd.DataFrame({"delivery_utc": range(len(schedule)), "scheduled_mwh": schedule,
                             "imbalance_up": up, "imbalance_down": down})
        audit, cash = activation_ledger(rows, awards, (fractions, joint_reserve.rates), battery, costs, recovery_start,
                                       export_first=joint_reserve.export_first)
        proceeds = cash[["activation_eur", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum().to_numpy()
        value = pyo.value(model.energy_and_capacity_eur) + proceeds @ [1, 1, -1, -1, -1] - import_fee * np.maximum(-schedule, 0).sum()
        if not audit["fully_delivered"] or abs(value - result.feasible_eur) > .02:
            raise RuntimeError("The joint hindsight schedule did not reproduce delivery and cash in replay: "
                               f"cash difference={value - result.feasible_eur:.8f}, "
                               f"missed MWh={audit['missed_mwh']:.9f}, "
                               f"terminal error MWh={audit['terminal_error_mwh']:.9f}, "
                               f"pre-recovery deviation MWh={audit['pre_recovery_deviation_mwh']:.9f}")
        return replace(result, capacity_eur=sum(float(pyo.value(block.cash)) for block in model.capacity.values()),
                       awarded_mw_intervals=float(awards.sum()))
    return result


def monthly_performance(ledger):
    months = []
    for _, rows in ledger.groupby(ledger["date"].str[:7], sort=True):
        actual = float(rows["rolling_eur"].sum())
        best = float(rows["full_five_market_feasible_eur"].sum())
        upper = float(rows["full_five_market_eur"].sum())
        tail = max(len(rows) * .10, 1.)
        weights = np.clip(tail - np.arange(len(rows)), 0., 1.)
        months.append({"first": rows["date"].min(), "last": rows["date"].max(), "days": len(rows),
                       "strategy_eur": actual, "foresight_feasible_eur": best, "foresight_upper_eur": upper,
                       "gap_fraction": [1 - actual / best, 1 - actual / upper] if best > 0 and actual >= 0 else None,
                       "worst_10pct_daily_eur": float(weights @ np.sort(rows["rolling_eur"]) / tail)})
    return months


def daily_gap_attribution(ledger):
    fixed_low = ledger["fixed_five_market_feasible_eur"]
    fixed_high = ledger["fixed_five_market_eur"]
    actual = ledger["rolling_eur"]
    return pd.DataFrame({
        "date": ledger["date"],
        "intraday_low_eur": fixed_low - actual,
        "intraday_high_eur": fixed_high - actual,
        # Each fixed day-ahead schedule is feasible in the full model.
        "day_ahead_low_eur": (ledger["full_five_market_feasible_eur"] - fixed_high).clip(lower=0),
        "day_ahead_high_eur": ledger["full_five_market_eur"] - fixed_low,
    })


def summarize_ledger(ledger):
    profits = ledger.drop(columns="date")
    totals = {key: float(value) for key, value in profits.sum().items()}
    ordered = np.sort(profits.to_numpy(), axis=0)
    tail_length = len(ledger) * 0.10
    tail_weights = np.clip(tail_length - np.arange(len(ledger)), 0, 1)
    downside = dict(zip(profits.columns, (tail_weights @ ordered / tail_length).tolist(), strict=True))
    differences = {}
    for key in ("full_five_market_eur", "fixed_five_market_eur"):
        if key in totals:
            profit = totals[key]
            gap = profit - totals["rolling_eur"]
            differences[key] = {"gap_eur": gap, "gap_fraction": gap / profit if profit > 0 else None}
    summary = {"totals": totals, "gaps": differences, "worst_10pct_daily_eur": downside, "monthly": monthly_performance(ledger)}
    if "fixed_five_market_eur" in totals:
        bounds = daily_gap_attribution(ledger)
        summary["gap_attribution_eur"] = {
            "improve_later_trades_at_fixed_day_ahead": bounds[["intraday_low_eur", "intraday_high_eur"]].sum().tolist(),
            "also_change_day_ahead": bounds[["day_ahead_low_eur", "day_ahead_high_eur"]].sum().tolist(),
        }
        if "fixed_auction_hindsight_eur" in totals:
            auction_low = ledger["fixed_auction_feasible_eur"]
            auction_high = ledger["fixed_auction_hindsight_eur"]
            continuous_low = (ledger["fixed_five_market_feasible_eur"] - auction_high).clip(lower=0.)
            continuous_high = ledger["fixed_five_market_eur"] - auction_low
            auctions = totals["auctions_eur"]
            summary["fixed_day_ahead_market_comparison_eur"] = {
                "improve_intraday_auctions": [totals["fixed_auction_feasible_eur"] - auctions,
                                              totals["fixed_auction_hindsight_eur"] - auctions],
                "add_continuous_in_hindsight": [float(continuous_low.sum()), float(continuous_high.sum())],
                "continuous_in_replay": totals["rolling_eur"] - auctions,
            }
    return summary


def read_full_reference(folder, replay, settings, daily, fractional_lots, fingerprints):
    report = json.loads((folder / "five_market_benchmark.json").read_text(encoding="utf-8"))
    expected = {"replay": replay.name, "archive_sha256": settings["rolling_continuous"]["archive_sha256"],
                "fractional_lots": fractional_lots, "train_end": settings["train_end"],
                "calibration_end": settings["calibration_end"],
                "prior_session_tape": bool(settings["rolling_continuous"].get("prior_session_tape"))}
    if any(report.get(key) != value for key, value in expected.items()):
        raise ValueError("The saved full benchmark must match the replay, forecast dates, trade archive and lot sizes")
    if report.get("day_ahead_fill_guard") != settings.get("day_ahead_fill_guard"):
        raise ValueError("The saved full benchmark must use the same day-ahead fill guard")
    stored = report.get("market_inputs_sha256")
    if (stored is not None or settings["rolling_continuous"].get("market_inputs_sha256") is not None) and stored != fingerprints:
        raise ValueError("The saved full benchmark must use the same auction, imbalance and gas data")
    columns = ["date", "rolling_eur", "full_five_market_feasible_eur", "full_five_market_eur"]
    rows = pd.read_csv(folder / "five_market_daily.csv", usecols=columns, parse_dates=["date"]).set_index("date")
    if not rows.index.is_unique:
        raise ValueError("The saved full benchmark contains duplicate delivery dates")
    rows = rows.reindex(daily.index)
    if (not np.isfinite(rows.to_numpy()).all()
            or not np.allclose(rows["rolling_eur"], daily[RECENT], rtol=0., atol=1e-7)
            or (rows["rolling_eur"] > rows["full_five_market_feasible_eur"]).any()
            or (rows["full_five_market_feasible_eur"] > rows["full_five_market_eur"]).any()):
        raise ValueError("The saved full benchmark must give valid bounds for every requested day's same rolling profit")
    return rows


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    config = metadata["rolling_continuous"]
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != config["archive_sha256"]:
            raise ValueError("The benchmark must use the same trade archive as the rolling replay")
    selected = sorted(args.delivery_dates or ())
    if len(selected) != len(set(selected)):
        raise ValueError("Choose distinct delivery dates")
    window_start = args.start or metadata["test_start"]
    window_end = args.end or metadata["test_end"]
    if selected and not window_start <= selected[0] <= selected[-1] <= window_end:
        raise ValueError("Selected delivery dates must be inside the requested replay window")
    settings = {**metadata, "test_start": selected[0] if selected else window_start,
                "test_end": selected[-1] if selected else window_end}
    if selected:
        settings["test_delivery_dates"] = selected
    first, last = settings["test_start"], settings["test_end"]
    if not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Choose a date window within the rolling replay")
    data = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"], low_memory=False)
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data = data.loc[data["date"].between(first, last)].sort_values("delivery_utc")
    expected_dates = pd.DatetimeIndex(selected, name="date") if selected else pd.date_range(first, last, name="date")
    if selected:
        data = data.loc[data["date"].isin(expected_dates)]
    daily = data.groupby(["date", "strategy"])["net_eur"].sum().unstack("strategy")
    required_strategies = {BASELINE, RECENT, STACK_LABELS[-1]}
    if required_strategies.difference(daily.columns) or not daily.index.equals(expected_dates) or daily.isna().any().any():
        raise ValueError("The replay must cover the same delivery days for every strategy")
    expected_inputs = config.get("market_inputs_sha256")
    market_paths = market_input_paths(args, config.get("market_input_paths"))
    (auction_data, esios, gas), fingerprints = read_market_inputs(**market_paths, expected=expected_inputs)
    full_reference = (read_full_reference(args.reuse_full, args.replay, settings, daily, args.fractional_lots, fingerprints)
                      if args.reuse_full is not None else None)
    for frame in (auction_data, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(auction_data, esios, gas, market, archive, settings)[0] for market in AUCTIONS}
    asset, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    spec = metadata["auction_stack"]
    guard = metadata.get("day_ahead_fill_guard", {})
    continuous_quote_levels = tuple(config.get("adaptive_quote_levels", ()))
    if continuous_quote_levels and ADAPTIVE not in daily:
        raise ValueError("The adaptive comparison needs both recorded continuous policies")
    auctions = AuctionAssumptions(**spec["assumptions"])
    continuous = replace(auctions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=config["volume_share"],
                         quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"])
    orders = pd.read_csv(args.replay / "orders.csv")
    orders = orders.loc[orders["strategy"].eq(RECENT)].copy()
    for field in ("delivery_utc", "decision_utc"):
        orders[field] = pd.to_datetime(orders[field], utc=True, format="mixed")
    solver = make_solver(args.solver)
    fallback_solver = make_solver(solver[0]) if args.time_limit is not None and full_reference is None else None
    auction_floor_solver = None
    if args.auction_floor_seconds is not None:
        auction_floor_solver = make_solver(solver[0])
        auction_floor_solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.auction_floor_seconds
    if args.time_limit is not None:
        solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.time_limit
    records, market_records, day_ahead_fallback_dates, auction_floor_dates = [], [], [], []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        for day, rows in data.loc[data["strategy"].eq(BASELINE)].groupby("date", sort=True):
            battery = battery_for_delivery(asset, rows)
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
                raise ValueError(f"The replay has an incomplete timeline on {day:%Y-%m-%d}")
            prices = rows["price_eur_mwh"].to_numpy()
            source_da = stages[Market.IDA1][day][0].reindex(timeline)["da_price"].to_numpy()
            if not np.allclose(prices, source_da, atol=1e-8, rtol=0):
                raise ValueError(f"The day-ahead prices differ from the replay on {day:%Y-%m-%d}")
            fixed = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
            recovery_start = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
            if not np.isfinite([up[recovery_start:], down[recovery_start:]]).all():
                raise ValueError(f"Missing late imbalance prices on {day:%Y-%m-%d}")
            preceding = names.get(day - pd.Timedelta(days=1)) if config.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=preceding)
            market_inputs = (day, timeline, stages, tape, prices, battery, auctions, continuous, config["slippage_eur_mwh"])
            quote_quantiles = tuple(spec.get("quote_quantiles", ()))
            batches = tuple(available_batches(*market_inputs, quote_quantiles=quote_quantiles,
                                              continuous_quote_levels=continuous_quote_levels))
            shared = (recovery_start, spec["max_terminal_error_mwh"], battery, costs, auctions.final_import_fee_eur_mwh, solver)
            options = {"fractional_lots": args.fractional_lots}
            forecast = float(daily.at[day, RECENT])
            adaptive = float(daily.at[day, ADAPTIVE]) if continuous_quote_levels else forecast
            causal_auctions = float(daily.at[day, STACK_LABELS[-1]])
            record = {"date": day.date().isoformat(), "rolling_eur": forecast, "auctions_eur": causal_auctions}
            fixed_floor = max(forecast, adaptive, causal_auctions)
            fixed_status = ""
            delivered = data.loc[data["date"].eq(day) & data["strategy"].eq(RECENT)]
            original_limits = (tuple(available_batches(*market_inputs, quote_quantiles=quote_quantiles))
                               if continuous_quote_levels else batches)
            check_continuous_fills(day, timeline, rows, delivered, original_limits,
                                   orders.loc[orders["delivery_utc"].isin(timeline)], continuous.fee_eur_mwh)
            if not args.full_only:
                if full_reference is None:
                    auction_only = tuple(batch for batch in batches if batch.market != "Continuous")
                    fixed_auctions = solve_benchmark(prices, up, down, auction_only, *shared, fixed_day_ahead=fixed, **options)
                    auction_floor = max(value for value in (causal_auctions, fixed_auctions.feasible_eur) if value is not None)
                    if auction_floor > fixed_auctions.upper_eur + .02:
                        raise RuntimeError(f"Auction hindsight excludes the replay on {day:%Y-%m-%d}")
                    record.update(fixed_auction_hindsight_eur=max(auction_floor, fixed_auctions.upper_eur),
                                  fixed_auction_feasible_eur=auction_floor)
                    fixed_floor = max(fixed_floor, auction_floor)
                fixed_five = solve_benchmark(prices, up, down, batches, *shared, fixed_day_ahead=fixed, **options)
                fixed_floor = max(value for value in (fixed_floor, fixed_five.feasible_eur) if value is not None)
                if fixed_floor > fixed_five.upper_eur + .02:
                    raise RuntimeError(f"Fixed day-ahead hindsight excludes the rolling replay on {day:%Y-%m-%d}")
                fixed_upper = max(fixed_floor, fixed_five.upper_eur)
                if full_reference is not None:
                    fixed_upper = max(fixed_floor, min(fixed_upper, full_reference.at[day, "full_five_market_eur"]))
                record.update(fixed_five_market_eur=fixed_upper, fixed_five_market_feasible_eur=fixed_floor)
                fixed_status = f"fixed-day-ahead bound €{fixed_upper:.2f}  "
            if full_reference is None:
                full_five = solve_benchmark(prices, up, down, batches, *shared, **options,
                                            minimum_day_ahead_fill=guard.get("minimum_fraction", 1.),
                                            day_ahead_recovery_periods=guard.get("recovery_periods"),
                                            fallback_solver=fallback_solver, auction_floor_solver=auction_floor_solver)
            else:
                full_five = BenchmarkSolution(full_reference.at[day, "full_five_market_feasible_eur"],
                                              full_reference.at[day, "full_five_market_eur"])
            if full_five.used_day_ahead_fallback:
                day_ahead_fallback_dates.append(day.date().isoformat())
            if full_five.used_auction_floor:
                auction_floor_dates.append(day.date().isoformat())
            full_floor = max(value for value in (fixed_floor, full_five.feasible_eur) if value is not None)
            if full_floor > full_five.upper_eur + 0.02:
                raise RuntimeError(f"Hindsight feasibility differs from the rolling replay on {day:%Y-%m-%d}")
            record.update(full_five_market_eur=max(full_five.upper_eur, full_floor), full_five_market_feasible_eur=full_floor)
            if args.market_cash:
                if full_five.market_cash is None or abs(full_five.feasible_eur - full_floor) > .005:
                    raise RuntimeError(f"{day:%Y-%m-%d}: no attributable joint hindsight incumbent at the reported profit")
                actual = replay_market_cash(delivered)
                market_records.extend({"date": record["date"], "market": market, "strategy_eur": actual[market],
                                       "hindsight_eur": full_five.market_cash[market]} for market in MARKET_CASH_FIELDS)
            if continuous_quote_levels:
                record["adaptive_eur"] = adaptive
            records.append(record)
            print(f"{day:%Y-%m-%d}  rolling €{forecast:.2f}  {fixed_status}full bound €{full_five.upper_eur:.2f}", flush=True)
    ledger = pd.DataFrame(records)
    report = {"first": first, "last": last, "days": len(ledger), **summarize_ledger(ledger),
              "solver": solver[0], "time_limit_per_solve_seconds": args.time_limit,
              "fractional_lots": args.fractional_lots, "prior_session_tape": bool(config.get("prior_session_tape")),
              "replay": args.replay.name, "archive_sha256": config["archive_sha256"],
              "market_inputs_sha256": fingerprints, "market_inputs_verified_against_replay": expected_inputs is not None,
              "recent_price_fills_verified": True,
              "train_end": metadata["train_end"], "calibration_end": metadata["calibration_end"]}
    if selected:
        report["selected_delivery_dates"] = selected
    if continuous_quote_levels:
        totals = report["totals"]
        report["continuous_quote_levels"] = continuous_quote_levels
        report["adaptive_gap_range"] = [1 - totals["adaptive_eur"] / totals[key]
                                         for key in ("full_five_market_feasible_eur", "full_five_market_eur")
                                         ] if totals["adaptive_eur"] > 0 else None
    report["uses_recorded_overnight_charge"] = "opening_soc_mwh" in data
    for field in ("day_ahead_market_inputs_sha256", "auction_market_inputs_sha256"):
        if field in metadata:
            report[field] = metadata[field]
    if full_reference is None:
        report["day_ahead_fallback_dates"] = day_ahead_fallback_dates
    if args.auction_floor_seconds is not None:
        report.update(auction_floor_seconds=args.auction_floor_seconds, auction_floor_dates=auction_floor_dates)
    if guard:
        report["day_ahead_fill_guard"] = guard
    if args.reuse_full is not None:
        report["saved_full_benchmark"] = args.reuse_full.name
    atomic_write(args.output / "five_market_daily.csv", ledger.to_csv(index=False).encode("utf-8"))
    if args.market_cash:
        atomic_write(args.output / "market_cash.csv", pd.DataFrame(market_records).to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "five_market_benchmark.json", json.dumps(report, indent=2).encode("utf-8"))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in {
        "replay": "runs/rolling_continuous_august", "archive": "data/raw/continuous/trades_202608.zip",
        "output": "runs/five_market_august",
    }.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path, help="Use this file instead of the recorded rolling input")
    parser.add_argument("--start", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--end", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--delivery-dates", nargs="+", type=lambda value: date.fromisoformat(value).isoformat(),
                        help="Solve only the listed Madrid delivery dates")
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    parser.add_argument("--time-limit", type=float, help="Seconds per solve. Save the solver's upper bound if time expires")
    parser.add_argument("--auction-floor-seconds", type=float, help="Extra seconds per day to tighten the lower bound using auctions only")
    parser.add_argument("--fractional-lots", action="store_true", help="Relax lot increments to compute a faster upper bound")
    parser.add_argument("--market-cash", action="store_true", help="Save market cash for the full joint incumbent and rolling replay")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--full-only", action="store_true", help="Solve the full benchmark without the two fixed day-ahead diagnostics")
    modes.add_argument("--reuse-full", type=Path, help="Use a matching full benchmark directory and solve once at fixed day-ahead")
    args = parser.parse_args()
    if any(value is not None and (not np.isfinite(value) or value <= 0) for value in (args.time_limit, args.auction_floor_seconds)):
        parser.error("Solve time limits must be finite and positive")
    if args.reuse_full is not None and args.auction_floor_seconds is not None:
        parser.error("The auction-only lower bound requires a new full benchmark")
    if args.market_cash and not args.full_only:
        parser.error("Market cash attribution requires --full-only")
    if args.reuse_full is not None and args.reuse_full.resolve() == args.output.resolve():
        parser.error("Choose a separate folder to preserve the saved full benchmark")
    run(args)


if __name__ == "__main__":
    main()
