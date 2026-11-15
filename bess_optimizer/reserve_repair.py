"""Offer corrective energy when previously cleared commitments are already at risk."""

import numpy as np
import pyomo.environ as pyo

from .dispatch import load_solution
from .reserve_commitment import charge_change


def corrective_bids(position, hours, battery, economics, reserve, recovery_start, tolerance, solver):
    """Reduce charge violations while keeping any subset of fills from worsening them."""
    lower, upper, loss, gain = reserve.protection(position, hours, battery)
    empty = np.zeros(len(hours)), np.full(len(hours), np.nan)
    if np.any(position < lower - 1e-7) or np.any(position > upper + 1e-7):
        return empty
    minimum, maximum = reserve.inventory_limits(hours, battery, loss, gain, recovery_start, tolerance)
    base = battery.initial_soc_mwh + np.cumsum(charge_change(position, battery))
    shortage, excess = base < minimum - 1e-7, base > maximum + 1e-7
    # An order can help only if it precedes an existing violation in its direction.
    buying = np.maximum.accumulate(shortage[::-1])[::-1] & (economics.buy_fill > 0)
    selling = np.maximum.accumulate(excess[::-1])[::-1] & (economics.sell_fill > 0)
    lot = .1 * hours
    buys = np.floor(np.minimum(economics.buy_cap * hours, np.maximum(0., position - lower)) / lot + 1e-7) * buying
    sells = np.floor(np.minimum(economics.sell_cap * hours, np.maximum(0., upper - position)) / lot + 1e-7) * selling
    if not (buys.any() or sells.any()):
        return empty

    model = pyo.ConcreteModel()
    model.period = pyo.RangeSet(0, len(hours) - 1)
    model.buy = pyo.Var(model.period, domain=pyo.NonNegativeIntegers, bounds=lambda m, t: (0, buys[t]))
    model.sell = pyo.Var(model.period, domain=pyo.NonNegativeIntegers, bounds=lambda m, t: (0, sells[t]))
    both = np.flatnonzero((buys > 0) & (sells > 0)).tolist()
    model.is_buy = pyo.Var(both, domain=pyo.Binary)
    model.one_side = pyo.ConstraintList()
    for t in both:
        model.one_side.add(model.buy[t] <= buys[t] * model.is_buy[t])
        model.one_side.add(model.sell[t] <= sells[t] * (1 - model.is_buy[t]))

    short = np.flatnonzero(shortage).tolist()
    long = np.flatnonzero(excess).tolist()
    model.deficit = pyo.Var(short, domain=pyo.NonNegativeReals)
    model.surplus = pyo.Var(long, domain=pyo.NonNegativeReals)
    model.margin = pyo.ConstraintList()
    bought = sold = expected_buy = expected_sell = 0.
    low_slope, high_slope = battery.charge_efficiency, 1 / battery.discharge_efficiency
    for t in model.period:
        incoming, outgoing = lot[t] * model.buy[t], lot[t] * model.sell[t]
        bought += incoming
        sold += outgoing
        expected_buy += incoming * economics.buy_fill[t]
        expected_sell += outgoing * economics.sell_fill[t]
        # The opposite side may fail to fill. Bound both worst outcomes separately.
        model.margin.add(high_slope * sold <= max(0., base[t] - minimum[t]))
        model.margin.add(high_slope * bought <= max(0., maximum[t] - base[t]))
        if shortage[t]:
            model.margin.add(model.deficit[t] >= minimum[t] - base[t] - low_slope * expected_buy + high_slope * expected_sell)
        if excess[t]:
            model.margin.add(model.surplus[t] >= base[t] - maximum[t] + high_slope * expected_buy - low_slope * expected_sell)

    shortfall = sum(model.deficit.values()) + sum(model.surplus.values())
    model.objective = pyo.Objective(expr=shortfall, sense=pyo.minimize)
    load_solution(model, solver)
    unchanged = (minimum - base)[shortage].sum() + (base - maximum)[excess].sum()
    best = pyo.value(shortfall)
    if best >= unchanged - 1e-7:
        return empty
    model.best_repair = pyo.Constraint(expr=shortfall <= best + 1e-7)
    value = sum(lot[t] * (economics.buy_value[t] * model.buy[t] + economics.sell_value[t] * model.sell[t]) for t in model.period)
    cash_bound = float(np.sum(lot * (np.abs(economics.buy_value) * buys + np.abs(economics.sell_value) * sells)))
    # Among equally effective repairs, minimize the number of lots and then improve cash.
    model.objective.set_value(sum(model.buy.values()) + sum(model.sell.values()) - value / (4 * cash_bound + 1.))
    load_solution(model, solver)
    offered = .1 * np.array([round(pyo.value(model.sell[t])) - round(pyo.value(model.buy[t])) for t in model.period])
    limits = np.where(offered > 0, economics.sell_limit, economics.buy_limit)
    return offered, np.where(offered != 0, limits, np.nan)
