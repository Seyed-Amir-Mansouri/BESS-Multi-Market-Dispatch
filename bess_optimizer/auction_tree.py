"""Optimize auction order quantities on a tree of as-of-gate price scenarios."""

from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo

from .dispatch import load_solution
from .ida1 import bid_limits, price_fill_fraction

PLANNING_PATHS = 8
LOT_MWH = 0.025  # 0.1 MW over one quarter-hour
TAIL_MASS = 0.10


@dataclass(frozen=True)
class AuctionPaths:
    """One auction on a common delivery timeline. Ineligible periods have zero caps."""

    prices: np.ndarray
    median: np.ndarray
    buy_cap_mwh: np.ndarray
    sell_cap_mwh: np.ndarray


def decision_nodes(auctions):
    """Branch on the observed auction's average price within each preceding node."""
    path_count = len(auctions[0].prices)
    nodes = np.zeros((len(auctions), path_count), dtype=int)
    for step, auction in enumerate(auctions[:-1], start=1):
        observed = auction.prices.mean(axis=1)
        for parent in np.unique(nodes[step - 1]):
            members = nodes[step - 1] == parent
            threshold = np.median(observed[members])
            nodes[step, members] = 2 * parent + (observed[members] > threshold)
    return nodes


def solve_auction_tree(schedule, auctions, battery, costs, assumptions, solver, risk_weight, terminal_tolerance,
                       *, deficit_eur_soc, surplus_eur_soc):
    """Return the executable root order. Each future node shares one order across its paths."""
    schedule = np.asarray(schedule, dtype=float)
    if (schedule.ndim != 1 or not len(schedule) or not np.isfinite(schedule).all() or not auctions
            or not 0 <= risk_weight <= 1
            or not all(np.isfinite(value) and value >= 0 for value in
                       (terminal_tolerance, deficit_eur_soc, surplus_eur_soc))):
        raise ValueError("Invalid auction horizon, schedule, risk or recovery costs")
    path_count = len(auctions[0].prices)
    for auction in auctions:
        if (not path_count or auction.prices.shape != (path_count, len(schedule))
                or not np.isfinite(auction.prices).all()
                or any(values.shape != schedule.shape or not np.isfinite(values).all()
                       for values in (auction.median, auction.buy_cap_mwh, auction.sell_cap_mwh))
                or (auction.buy_cap_mwh < 0).any() or (auction.sell_cap_mwh < 0).any()):
            raise ValueError("Each auction needs aligned price paths and nonnegative delivery caps")
    nodes = decision_nodes(auctions)
    stages, paths = nodes.shape
    periods = len(schedule)
    buy_limit = np.array([bid_limits(a.median, -1, assumptions) for a in auctions])
    sell_limit = np.array([bid_limits(a.median, 1, assumptions) for a in auctions])
    prices = np.array([a.prices for a in auctions])
    buy_fraction = price_fill_fraction(buy_limit[:, None, :] - prices, assumptions.marginal_fill)
    sell_fraction = price_fill_fraction(prices - sell_limit[:, None, :], assumptions.marginal_fill)
    limits = {}
    for k, auction in enumerate(auctions):
        for node in np.unique(nodes[k]):
            members = nodes[k] == node
            buy_cap = auction.buy_cap_mwh * np.any(buy_fraction[k, members] > 0, axis=0)
            sell_cap = auction.sell_cap_mwh * np.any(sell_fraction[k, members] > 0, axis=0)
            for t in np.flatnonzero((buy_cap > 0) | (sell_cap > 0)):
                limits[k, int(node), int(t)] = (buy_cap[t], sell_cap[t])

    if not any(k == 0 for k, _, _ in limits):
        return np.zeros(periods), np.full(periods, np.nan)
    model = pyo.ConcreteModel()
    model.orders = pyo.Set(dimen=3, initialize=list(limits))
    model.two_sided = pyo.Set(dimen=3, initialize=[key for key, (buy, sell) in limits.items() if buy and sell])
    model.buy = pyo.Var(model.orders, bounds=lambda m, k, n, t: (0, limits[k, n, t][0]))
    model.sell = pyo.Var(model.orders, bounds=lambda m, k, n, t: (0, limits[k, n, t][1]))
    model.is_buy = pyo.Var(model.two_sided, domain=pyo.Binary)
    model.buy_side = pyo.Constraint(model.two_sided, rule=lambda m, k, n, t:
                                   m.buy[k, n, t] <= limits[k, n, t][0] * m.is_buy[k, n, t])
    model.sell_side = pyo.Constraint(model.two_sided, rule=lambda m, k, n, t:
                                    m.sell[k, n, t] <= limits[k, n, t][1] * (1 - m.is_buy[k, n, t]))
    model.path = pyo.RangeSet(0, paths - 1)
    model.state = pyo.RangeSet(0, stages)
    model.period = pyo.RangeSet(0, periods - 1)

    def submitted(k, s, t):
        if k == stages:
            return 0., 0.
        key = (k, int(nodes[k, s]), t)
        return (model.buy[key], model.sell[key]) if key in limits else (0., 0.)

    def position(m, s, k, t):
        if k == 0:
            return float(schedule[t])
        buy, sell = submitted(k - 1, s, t)
        return m.position[s, k - 1, t] + sell_fraction[k - 1, s, t] * sell - buy_fraction[k - 1, s, t] * buy

    model.position = pyo.Expression(model.path, model.state, model.period, rule=position)

    # After each forecast history, protect against any fraction of the next order clearing.
    def minimum_export(m, s, k, t):
        buy, _ = submitted(k, s, t)
        return m.position[s, k, t] - buy

    def maximum_export(m, s, k, t):
        _, sell = submitted(k, s, t)
        return m.position[s, k, t] + sell

    model.minimum_export = pyo.Expression(model.path, model.state, model.period, rule=minimum_export)
    model.maximum_export = pyo.Expression(model.path, model.state, model.period, rule=maximum_export)

    def power(m, s, k, t, field, limit, sign):
        bound = field[s, k, t]
        if bound.is_constant():
            return pyo.Constraint.Feasible if sign * pyo.value(bound) <= limit + 1e-7 else pyo.Constraint.Infeasible
        return sign * bound <= limit

    model.import_limit = pyo.Constraint(model.path, model.state, model.period,
                                        rule=lambda m, s, k, t: power(m, s, k, t, m.minimum_export, battery.import_mw / 4, -1))
    model.export_limit = pyo.Constraint(model.path, model.state, model.period,
                                        rule=lambda m, s, k, t: power(m, s, k, t, m.maximum_export, battery.export_mw / 4, 1))
    end = periods - 1
    low_end = max(0, battery.initial_soc_mwh - terminal_tolerance)
    high_end = min(battery.usable_mwh, battery.initial_soc_mwh + terminal_tolerance)
    model.soc_low = pyo.Var(model.path, model.state, model.period,
                           bounds=lambda m, s, k, t: (low_end if t == end else 0, battery.usable_mwh))
    model.soc_high = pyo.Var(model.path, model.state, model.period,
                            bounds=lambda m, s, k, t: (None, high_end if t == end else battery.usable_mwh))

    def start_soc(field, s, k, t):
        return field[s, k, t - 1] if t else battery.initial_soc_mwh

    # SOC change is the minimum of the charge and discharge efficiency lines.
    slopes = (battery.charge_efficiency, 1 / battery.discharge_efficiency)
    for name, slope in zip(("lower_charge", "lower_discharge"), slopes, strict=True):
        def lower_bound(m, s, k, t, slope=slope):
            return m.soc_low[s, k, t] <= start_soc(m.soc_low, s, k, t) - slope * m.maximum_export[s, k, t]

        model.add_component(name, pyo.Constraint(model.path, model.state, model.period, rule=lower_bound))

    # The line through the known position bounds the highest possible SOC safely
    # when a trade reverses the battery's direction. No future price is used here.
    tangent = np.where(np.asarray(schedule) <= 0, slopes[0], slopes[1])
    model.upper_soc = pyo.Constraint(model.path, model.state, model.period, rule=lambda m, s, k, t:
                                    m.soc_high[s, k, t] == start_soc(m.soc_high, s, k, t)
                                    - tangent[t] * m.minimum_export[s, k, t])
    model.imported = pyo.Var(model.path, model.period, domain=pyo.NonNegativeReals)
    model.exported = pyo.Var(model.path, model.period, domain=pyo.NonNegativeReals)
    model.imported_energy = pyo.Constraint(model.path, model.period, rule=lambda m, s, t:
                                           m.imported[s, t] >= -m.position[s, stages, t])
    model.exported_energy = pyo.Constraint(model.path, model.period, rule=lambda m, s, t:
                                           m.exported[s, t] >= m.position[s, stages, t])
    model.recovery = pyo.Var(model.path, domain=pyo.NonNegativeReals)
    model.deficit = pyo.Constraint(model.path, rule=lambda m, s: m.recovery[s] >= deficit_eur_soc *
                                   (battery.initial_soc_mwh - m.soc_low[s, stages, end]))
    model.surplus = pyo.Constraint(model.path, rule=lambda m, s: m.recovery[s] >= surplus_eur_soc *
                                   (m.soc_high[s, stages, end] - battery.initial_soc_mwh))

    def profit(m, s):
        fees = assumptions.fee_eur_mwh
        cash = sum(
            sell_fraction[k, s, t] * (prices[k, s, t] - fees) * sell
            - buy_fraction[k, s, t] * (prices[k, s, t] + fees) * buy
            for k in range(stages) for t in m.period for buy, sell in (submitted(k, s, t),)
        )
        expenses = sum((costs.marginal_import_eur_mwh + assumptions.final_import_fee_eur_mwh) * m.imported[s, t]
                       + costs.marginal_export_eur_mwh * m.exported[s, t] for t in m.period)
        return cash - expenses - m.recovery[s]

    model.profit = pyo.Expression(model.path, rule=profit)
    mean = sum(model.profit.values()) / paths
    objective = mean
    if risk_weight:
        model.threshold = pyo.Var(domain=pyo.Reals)
        model.shortfall = pyo.Var(model.path, domain=pyo.NonNegativeReals)
        model.tail = pyo.Constraint(model.path, rule=lambda m, s: m.shortfall[s] >= m.threshold - m.profit[s])
        cvar = model.threshold - sum(model.shortfall.values()) / (paths * TAIL_MASS)
        objective = (1 - risk_weight) * mean + risk_weight * cvar
    # Prefer smaller submissions when price scenarios leave the economic objective tied.
    gross_orders = sum(model.buy.values()) + sum(model.sell.values())
    model.objective = pyo.Objective(expr=objective - gross_orders * 1e-5, sense=pyo.maximize)
    load_solution(model, solver)
    net_mwh = np.array([pyo.value(sell - buy) for t in model.period for buy, sell in (submitted(0, 0, t),)])
    offered = np.sign(net_mwh) * np.floor(np.abs(net_mwh) / LOT_MWH + 1e-7) / 10
    quotes = np.where(offered > 0, sell_limit[0], buy_limit[0])
    return offered, np.where(offered != 0, quotes, np.nan)
