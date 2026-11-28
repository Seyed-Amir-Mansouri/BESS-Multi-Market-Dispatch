"""Optimize auction order quantities on a tree of as-of-gate price scenarios."""

from dataclasses import dataclass, replace
from numbers import Real

import numpy as np
import pyomo.environ as pyo

from .dispatch import add_power_wear, battery_model, load_solution, power_wear_at, trade_profit
from .settlement import high_power_export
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
    market: str | None = None


@dataclass(frozen=True)
class DayAheadPlan:
    schedule_mwh: np.ndarray
    status: str


@dataclass(frozen=True)
class DayAheadGuard:
    max_change_mwh: float
    max_standalone_loss_eur: float
    min_projected_gain_eur: float

    def __post_init__(self):
        if not all(np.isfinite(value) and value >= 0 for value in (
            self.max_change_mwh, self.max_standalone_loss_eur, self.min_projected_gain_eur,
        )):
            raise ValueError("Day-ahead change, loss and gain limits must be finite and nonnegative")


def decision_nodes(auctions, day_ahead_prices=None):
    """Branch on the observed auction's average price within each preceding node."""
    path_count = len(auctions[0].prices)
    nodes = np.zeros((len(auctions), path_count), dtype=int)
    observations = [auction.prices for auction in auctions[:-1]]
    previous = np.zeros(path_count, dtype=int)
    minimum = 1
    if day_ahead_prices is not None:
        observations.insert(0, day_ahead_prices)
        minimum = 2
    for step, prices in enumerate(observations, start=len(auctions) - len(observations)):
        observed = prices.mean(axis=1)
        for parent in np.unique(previous):
            members = previous == parent
            threshold = np.median(observed[members])
            high = observed[members] > threshold
            split = min(int(high.sum()), int((~high).sum())) >= minimum
            nodes[step, members] = 2 * parent + (high if split else 0)
        previous = nodes[step]
    return nodes


def solve_auction_tree(schedule, auctions, battery, costs, assumptions, solver, risk_weight, terminal_tolerance,
                       *, deficit_eur_soc, surplus_eur_soc, day_ahead_prices=None, day_ahead_guard=None):
    """Return the current gate's decision. Each later node shares orders across its paths."""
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
    if day_ahead_prices is not None:
        day_ahead_prices = np.asarray(day_ahead_prices, dtype=float)
        if day_ahead_prices.shape != (path_count, len(schedule)) or not np.isfinite(day_ahead_prices).all():
            raise ValueError("Day-ahead prices must align with the auction scenario paths")
    elif day_ahead_guard is not None:
        raise ValueError("Day-ahead forecasts are required to limit changes to the day-ahead schedule")
    nodes = decision_nodes(auctions, day_ahead_prices)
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

    if day_ahead_prices is not None and not limits:
        return DayAheadPlan(schedule, "No intraday opportunities")
    if day_ahead_prices is None and not any(k == 0 for k, _, _ in limits):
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
    forward_tax = np.array([costs.sale_tax(a.prices, a.market) for a in auctions])
    if day_ahead_prices is None:
        day_ahead = schedule
    else:
        stage_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + assumptions.final_import_fee_eur_mwh)
        model.day_ahead = pyo.Block(concrete=True)
        model.day_ahead.transfer_attributes_from(battery_model(np.full(periods, 0.25), battery, costs=stage_costs))
        day_ahead = [model.day_ahead.discharge[t] - model.day_ahead.charge[t] for t in model.period]
        imports, exports = np.maximum(-schedule, 0), np.maximum(schedule, 0)
        expenses = (stage_costs.marginal_import_eur_mwh * imports.sum() + stage_costs.marginal_export_eur_mwh * exports.sum()
                    + costs.high_power_wear_eur_mwh * high_power_export(exports, .25, costs).sum())
        da_tax = costs.sale_tax(day_ahead_prices, "DA")
        fixed_profit = day_ahead_prices @ schedule - da_tax @ exports - expenses
        if day_ahead_guard is not None:
            model.change_up = pyo.Var(model.period, domain=pyo.NonNegativeReals)
            model.change_down = pyo.Var(model.period, domain=pyo.NonNegativeReals)
            model.schedule_change = pyo.Constraint(model.period, rule=lambda m, t:
                                                   day_ahead[t] - schedule[t] == m.change_up[t] - m.change_down[t])
            model.change_budget = pyo.Constraint(expr=sum(model.change_up.values()) + sum(model.change_down.values())
                                                 <= day_ahead_guard.max_change_mwh)
            model.standalone_cash_limit = pyo.Constraint(model.path, rule=lambda m, s:
                trade_profit(m.day_ahead, day_ahead_prices[s], stage_costs) >= fixed_profit[s] - day_ahead_guard.max_standalone_loss_eur)

    def submitted(k, s, t):
        if k == stages:
            return 0., 0.
        key = (k, int(nodes[k, s]), t)
        return (model.buy[key], model.sell[key]) if key in limits else (0., 0.)

    def position(m, s, k, t):
        if k == 0:
            return day_ahead[t]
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
    target = battery.target_soc_mwh
    low_end = max(0, target - terminal_tolerance)
    high_end = min(battery.usable_mwh, target + terminal_tolerance)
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

    # The supporting line selected by the reference schedule bounds SOC above,
    # even if the optimized day-ahead decision or a later fill reverses direction.
    tangent = np.where(np.asarray(schedule) <= 0, slopes[0], slopes[1])
    model.upper_soc = pyo.Constraint(model.path, model.state, model.period, rule=lambda m, s, k, t:
                                    m.soc_high[s, k, t] == start_soc(m.soc_high, s, k, t)
                                    - tangent[t] * m.minimum_export[s, k, t])
    model.imported = pyo.Var(model.path, model.period, domain=pyo.NonNegativeReals)
    model.exported = pyo.Var(model.path, model.period, domain=pyo.NonNegativeReals)
    add_power_wear(model, model.exported, np.full(periods, .25), costs)
    model.imported_energy = pyo.Constraint(model.path, model.period, rule=lambda m, s, t:
                                           m.imported[s, t] >= -m.position[s, stages, t])
    model.exported_energy = pyo.Constraint(model.path, model.period, rule=lambda m, s, t:
                                           m.exported[s, t] >= m.position[s, stages, t])
    model.recovery = pyo.Var(model.path, domain=pyo.NonNegativeReals)
    model.deficit = pyo.Constraint(model.path, rule=lambda m, s: m.recovery[s] >= deficit_eur_soc *
                                   (target - m.soc_low[s, stages, end]))
    model.surplus = pyo.Constraint(model.path, rule=lambda m, s: m.recovery[s] >= surplus_eur_soc *
                                   (m.soc_high[s, stages, end] - target))

    def profit(m, s):
        fees = assumptions.fee_eur_mwh
        cash = sum(
            sell_fraction[k, s, t] * (prices[k, s, t] - fees - forward_tax[k, s, t]) * sell
            - buy_fraction[k, s, t] * (prices[k, s, t] + fees) * buy
            for k in range(stages) for t in m.period for buy, sell in (submitted(k, s, t),)
        )
        expenses = sum((costs.marginal_import_eur_mwh + assumptions.final_import_fee_eur_mwh) * m.imported[s, t]
                       + costs.marginal_export_eur_mwh * m.exported[s, t] + power_wear_at(m, (s, t)) for t in m.period)
        if day_ahead_prices is not None:
            cash += sum(day_ahead_prices[s, t] * day_ahead[t] - da_tax[s, t] * m.day_ahead.discharge[t] for t in m.period)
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
    if day_ahead_prices is not None:
        if day_ahead_guard is not None:
            for t in model.period:
                model.day_ahead.charge[t].fix(imports[t])
                model.day_ahead.discharge[t].fix(exports[t])
            reference = solver[1].solve(model, load_solutions=False)
            status = reference.solver.termination_condition
            bound = reference.problem.upper_bound
            if (status not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit)
                    or not isinstance(bound, Real) or not np.isfinite(bound)):
                return DayAheadPlan(schedule, "Kept schedule without a reference bound")
            fixed_objective = float(bound) + day_ahead_guard.min_projected_gain_eur
            for t in model.period:
                model.day_ahead.charge[t].unfix()
                model.day_ahead.discharge[t].unfix()
        else:
            weights = np.clip(paths * TAIL_MASS - np.arange(paths), 0, 1)
            fixed_tail = np.dot(weights, np.sort(fixed_profit)) / weights.sum()
            fixed_objective = (1 - risk_weight) * fixed_profit.mean() + risk_weight * fixed_tail
        result = solver[1].solve(model, load_solutions=False)
        condition = result.solver.termination_condition
        if condition == pyo.TerminationCondition.maxTimeLimit and not len(result.solution):
            return DayAheadPlan(schedule, "Fallback after time limit")
        if condition not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
            raise RuntimeError(f"{solver[0]} returned {condition} for the day-ahead plan")
        model.solutions.load_from(result)
        if pyo.value(model.objective) <= fixed_objective + 0.01:
            return DayAheadPlan(schedule, "Kept day-ahead control")
        status = "Optimal" if condition == pyo.TerminationCondition.optimal else "Feasible at time limit"
        return DayAheadPlan(np.array([pyo.value(net) for net in day_ahead]), status)
    load_solution(model, solver)
    net_mwh = np.array([pyo.value(sell - buy) for t in model.period for buy, sell in (submitted(0, 0, t),)])
    offered = np.sign(net_mwh) * np.floor(np.abs(net_mwh) / LOT_MWH + 1e-7) / 10
    quotes = np.where(offered > 0, sell_limit[0], buy_limit[0])
    return offered, np.where(offered != 0, quotes, np.nan)
