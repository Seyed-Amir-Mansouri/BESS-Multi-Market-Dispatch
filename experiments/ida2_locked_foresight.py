"""Attribute late-auction hindsight value with the earlier commitments held fixed."""

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.five_market_benchmark import LOT_MWH, Opportunity, TradingBatch, build_benchmark, solve_benchmark_model
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import TOLERANCE_MWH
from bess_optimizer.reserve_commitment import charge_change


def fixed_batches(study, day, timeline, opportunities):
    batches = []
    for market in AUCTIONS:
        rows = study.stages[market][day][0]
        issued = rows["ida_published_at"]
        published = issued.max() if issued.notna().all() else pd.NaT
        orders = tuple(opportunities[market].values())
        if not orders:
            # Retain earlier publication constraints when a market had bids but no fills.
            orders = (Opportunity(timeline.get_loc(rows.index[0]), 0., 0., 0., 0.),)
        batches.append(TradingBatch(rows["gate"].iat[0], orders, market.value, published))
    return batches


def pin_orders(model, batch_number, market, original):
    results = original[f"{market.lower()}_filled_mwh"].to_numpy()
    lots = np.rint(results / LOT_MWH).astype(int)
    if not np.allclose(lots * LOT_MWH, results, atol=1e-8, rtol=0.):
        raise ValueError(f"{market} fills must use the benchmark lot size")
    block = model.batch[batch_number]
    if not set(np.flatnonzero(lots)).issubset(block.contract):
        raise ValueError(f"{market} baseline settlements do not match benchmark opportunities")
    for period in block.contract:
        buy, sell = max(0, -lots[period]), max(0, lots[period])
        if buy > block.buy[period].ub or sell > block.sell[period].ub:
            raise ValueError(f"{market} baseline fill is outside the benchmark quote and volume")
        block.buy[period].fix(buy)
        block.sell[period].fix(sell)
    block.submitted.fix(int(original[f"{market.lower()}_bid_mw"].ne(0.).any()))


def protect_ida2_volume(model, schedule, original, battery):
    pre_ida2 = (schedule["exported_mwh"] - schedule["imported_mwh"] + original["ida1_filled_mwh"]).to_numpy()
    before = battery.initial_soc_mwh + charge_change(pre_ida2, battery).sum()
    maximum_buy = max(0., battery.target_soc_mwh + TOLERANCE_MWH - before)
    maximum_sell = max(0., before - battery.target_soc_mwh + TOLERANCE_MWH)
    block = model.batch[1]
    # Any robust submission must fit both one-sided outcomes. Use the smaller of the two slopes,
    # which gives a generous bound independent of positions crossing zero and realized fill ratios.
    slope = min(battery.charge_efficiency, 1. / battery.discharge_efficiency)
    model.partial_fill_ceiling = pyo.ConstraintList()
    model.partial_fill_ceiling.add(slope * LOT_MWH * sum(block.buy.values()) <= maximum_buy + 1e-7)
    model.partial_fill_ceiling.add(slope * LOT_MWH * sum(block.sell.values()) <= maximum_sell + 1e-7)


def late_hindsight(study, day, schedule, battery, original, opportunities, solver, *, protect=False):
    """Compare two models that both know IDA3 and keep the original DA and IDA1."""
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    batches = fixed_batches(study, day, timeline, opportunities)
    da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    bounds = []
    chosen_fills = []
    for lock_ida2 in (True, False):
        model = build_benchmark(prices, up, down, batches, recovery_index(timeline), TOLERANCE_MWH, battery,
                                study.costs, study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=da)
        pin_orders(model, 0, Market.IDA1, original)
        if protect:
            protect_ida2_volume(model, schedule, original, battery)
        if lock_ida2:
            pin_orders(model, 1, Market.IDA2, original)
        model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
        bounds.append(solve_benchmark_model(model, solver))
        if not lock_ida2 and bounds[-1].feasible_eur is not None:
            block = model.batch[1]
            chosen_fills = [(index, LOT_MWH * (pyo.value(block.sell[index]) - pyo.value(block.buy[index])))
                            for index in block.contract]
    locked, free = bounds
    actual = float(original["net_eur"].sum())
    locked_floor = max(actual, locked.feasible_eur if locked.feasible_eur is not None else -np.inf)
    if locked.upper_eur < actual - .02 or free.upper_eur < locked_floor - .02:
        raise ValueError(f"{day:%Y-%m-%d}: the late-auction bound excludes a recorded or feasible settlement")
    lower_late = max(0., (free.feasible_eur if free.feasible_eur is not None else -np.inf) - locked.upper_eur)
    upper_late = max(0., free.upper_eur - locked_floor)
    candidate = np.zeros(len(timeline))
    for index, net in chosen_fills:
        candidate[index] = net
    fills = original["ida2_filled_mwh"].to_numpy()
    bids = original["ida2_bid_mw"].to_numpy()
    return {"date": day.strftime("%Y-%m-%d"), "actual_eur": actual, "hold_ida2_feasible_eur": locked.feasible_eur,
            "hold_ida2_upper_eur": locked.upper_eur, "both_free_feasible_eur": free.feasible_eur,
            "both_free_upper_eur": free.upper_eur, "ida2_value_lower_eur": lower_late, "ida2_value_upper_eur": upper_late,
            "ida2_free_filled_mwh": float(np.abs(candidate).sum()) if free.feasible_eur is not None else None,
            "ida2_new_filled_quarters": int(((candidate != 0.) & (fills == 0.) & (bids == 0.)).sum())
            if free.feasible_eur is not None else None}
