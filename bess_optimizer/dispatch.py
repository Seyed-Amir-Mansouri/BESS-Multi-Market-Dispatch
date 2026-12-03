"""Day-ahead battery dispatch with a lower-tail profit objective."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
import pyomo.environ as pyo
from pyomo.common.errors import ApplicationError

from .settlement import export_levy, high_power_export


@dataclass(frozen=True)
class Battery:
    import_mw: float = 20.0
    export_mw: float = 20.0
    usable_mwh: float = 40.0
    initial_soc_mwh: float = 20.0
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    terminal_soc_mwh: float | None = None

    def __post_init__(self):
        if (
            not all(isfinite(value) and value > 0 for value in (self.import_mw, self.export_mw, self.usable_mwh))
            or not 0 <= self.initial_soc_mwh <= self.usable_mwh
            or not 0 <= self.target_soc_mwh <= self.usable_mwh
            or not 0 < self.charge_efficiency <= 1
            or not 0 < self.discharge_efficiency <= 1
        ):
            raise ValueError("Invalid battery limits, efficiency, or initial state of charge")

    @property
    def target_soc_mwh(self):
        return self.initial_soc_mwh if self.terminal_soc_mwh is None else self.terminal_soc_mwh


DELIVERY_SOC_COLUMNS = ("opening_soc_mwh", "target_soc_mwh")


def battery_for_delivery(asset, rows):
    """Read a constant opening projection and closing commitment from a delivery ledger."""
    supplied = [column for column in DELIVERY_SOC_COLUMNS if column in rows]
    if not supplied:
        return asset
    endpoints = rows[supplied].drop_duplicates()
    if len(supplied) != 2 or len(endpoints) != 1:
        raise ValueError("A delivery day must have one opening charge and one closing charge target")
    opening, target = endpoints.iloc[0]
    return replace(asset, initial_soc_mwh=float(opening), terminal_soc_mwh=float(target))


@dataclass(frozen=True)
class TradingCosts:
    import_eur_mwh: float = 0.0
    export_eur_mwh: float = 0.0
    wear_eur_mwh_discharged: float = 5.0
    import_tax_eur_mwh: float = 0.0
    export_tax_eur_mwh: float = 0.0
    high_power_wear_mw: float | None = None
    high_power_wear_eur_mwh: float = 0.0
    revenue_tax_fraction: float = 0.0
    revenue_tax_markets: tuple[str, ...] = ("DA", "IDA1", "IDA2", "IDA3", "Continuous")

    def __post_init__(self):
        export_levy(0., self.revenue_tax_fraction)
        markets = tuple(self.revenue_tax_markets)
        if len(set(markets)) != len(markets) or any(m not in ("DA", "IDA1", "IDA2", "IDA3", "Continuous") for m in markets):
            raise ValueError("Revenue tax markets must be unique five-market identifiers")
        object.__setattr__(self, "revenue_tax_markets", markets)
        if not all(isfinite(value) and value >= 0 for value in (
            self.import_eur_mwh, self.export_eur_mwh, self.wear_eur_mwh_discharged,
            self.import_tax_eur_mwh, self.export_tax_eur_mwh, self.high_power_wear_eur_mwh,
        )):
            raise ValueError("Trading costs must be finite and nonnegative")
        threshold = self.high_power_wear_mw
        if ((threshold is not None and (not isfinite(threshold) or threshold < 0))
                or (self.high_power_wear_eur_mwh and threshold is None)):
            raise ValueError("High-power wear requires a finite nonnegative discharge threshold in MW")

    @property
    def marginal_import_eur_mwh(self):
        return self.import_eur_mwh + self.import_tax_eur_mwh

    @property
    def marginal_export_eur_mwh(self):
        return self.export_eur_mwh + self.export_tax_eur_mwh + self.wear_eur_mwh_discharged

    def recovery_export_cost(self, export_mw):
        surcharge = self.high_power_wear_eur_mwh if self.high_power_wear_mw is not None and export_mw > self.high_power_wear_mw else 0.
        return self.marginal_export_eur_mwh + surcharge

    def sale_tax(self, prices, market):
        return export_levy(prices, self.tax_fraction_for(market))

    def tax_fraction_for(self, market):
        return self.revenue_tax_fraction if market in self.revenue_tax_markets else 0.


@dataclass(frozen=True)
class Dispatch:
    imported_mwh: np.ndarray
    exported_mwh: np.ndarray
    soc_mwh: np.ndarray
    solver: str

    def settle(self, price_eur_mwh: np.ndarray, costs: TradingCosts, *, hours=None) -> np.ndarray:
        return (
            self.exported_mwh * (price_eur_mwh - costs.marginal_export_eur_mwh - costs.sale_tax(price_eur_mwh, "DA"))
            - self.imported_mwh * (price_eur_mwh + costs.marginal_import_eur_mwh)
            - costs.high_power_wear_eur_mwh * high_power_export(self.exported_mwh, hours, costs)
        )


@dataclass(frozen=True)
class PrefixCashLimit:
    prices_eur_mwh: np.ndarray
    reference_eur: np.ndarray
    max_shortfall_eur: float


def make_solver(preferred: str = "auto"):
    candidates = ("gurobi", "highs") if preferred == "auto" else (preferred,)
    for name in candidates:
        solver = pyo.SolverFactory("gurobi_direct" if name == "gurobi" else "highs")
        try:
            if solver.available(exception_flag=False):
                solver.options["MIPGap" if name == "gurobi" else "mip_rel_gap"] = 1e-6
                solver.options["Threads" if name == "gurobi" else "threads"] = 1
                if name == "gurobi" and preferred == "auto" and not gurobi_supports_replay(solver):
                    continue
                return name, solver
        except (ApplicationError, ImportError):
            continue
    raise RuntimeError(f"No usable MILP solver among {', '.join(candidates)}")


def gurobi_supports_replay(solver):
    """Check that Gurobi can obtain a license and solve beyond the bundled size limit."""
    import gurobipy as gp

    probe = pyo.ConcreteModel()
    probe.position = pyo.Var(range(2001), bounds=(0., 1.))
    probe.objective = pyo.Objective(expr=sum(probe.position.values()))
    try:
        result = solver.solve(probe, load_solutions=False)
    except gp.GurobiError as error:
        if error.errno in (gp.GRB.Error.NO_LICENSE, gp.GRB.Error.SIZE_LIMIT_EXCEEDED):
            return False
        raise
    return result.solver.termination_condition == pyo.TerminationCondition.optimal


def add_power_wear(block, exports, hours, costs):
    """Attach the convex charge for metered discharge above the configured power."""
    if costs.high_power_wear_eur_mwh == 0:
        return
    keys = list(exports)
    if not keys:
        return
    threshold = costs.high_power_wear_mw * np.asarray(hours)
    block.high_power_mwh = pyo.Var(keys, domain=pyo.NonNegativeReals)
    block.power_wear_bound = pyo.ConstraintList()
    for key in keys:
        t = key[-1] if isinstance(key, tuple) else key
        block.power_wear_bound.add(block.high_power_mwh[key] >= exports[key] - float(threshold[t]))
    block.power_wear_eur = pyo.Expression(keys, rule=lambda m, *key: costs.high_power_wear_eur_mwh * m.high_power_mwh[key])


def power_wear_at(block, key):
    charge = getattr(block, "power_wear_eur", None)
    return charge[key] if charge is not None and key in charge else 0.


def battery_model(hours, battery, *, opening_soc=None, fix_terminal=True, costs=None):
    model = pyo.ConcreteModel()
    model.period = pyo.RangeSet(0, len(hours) - 1)
    model.charge = pyo.Var(model.period, domain=pyo.NonNegativeReals)
    model.discharge = pyo.Var(model.period, domain=pyo.NonNegativeReals)
    model.soc = pyo.Var(model.period, bounds=(0, battery.usable_mwh))
    model.charging = pyo.Var(model.period, domain=pyo.Binary)
    model.import_limit = pyo.Constraint(
        model.period, rule=lambda m, t: m.charge[t] <= battery.import_mw * hours[t] * m.charging[t]
    )
    model.export_limit = pyo.Constraint(
        model.period, rule=lambda m, t: m.discharge[t] <= battery.export_mw * hours[t] * (1 - m.charging[t])
    )

    start = battery.initial_soc_mwh if opening_soc is None else opening_soc

    def inventory(m, t):
        previous = start if t == 0 else m.soc[t - 1]
        return m.soc[t] == previous + battery.charge_efficiency * m.charge[t] - m.discharge[t] / battery.discharge_efficiency

    model.inventory = pyo.Constraint(model.period, rule=inventory)
    if fix_terminal:
        model.soc[len(hours) - 1].fix(battery.target_soc_mwh)
    if costs is not None:
        add_power_wear(model, model.discharge, hours, costs)
    return model


def load_solution(model, solver):
    solver_name, backend = solver
    result = backend.solve(model, load_solutions=False)
    if result.solver.termination_condition != pyo.TerminationCondition.optimal:
        raise RuntimeError(f"{solver_name} returned {result.solver.termination_condition}")
    model.solutions.load_from(result)


def trade_profit(block, path, costs):
    buy_cost, sell_cost = costs.marginal_import_eur_mwh, costs.marginal_export_eur_mwh
    prices = np.asarray(path)
    sale_prices = prices - costs.sale_tax(prices, "DA")
    if prices.ndim == 2:
        # The tax applies to positive sale revenue in each scenario.
        prices, sale_prices = prices.mean(axis=0), sale_prices.mean(axis=0)
    return sum((sale_prices[t] - sell_cost) * block.discharge[t] - (price + buy_cost) * block.charge[t] - power_wear_at(block, t)
               for t, price in enumerate(prices))


def relax_unprofitable_cycles(block, minimum_prices, battery, costs):
    trip = battery.charge_efficiency * battery.discharge_efficiency
    cycle_cost = (1 - trip) * minimum_prices + costs.marginal_import_eur_mwh + trip * costs.marginal_export_eur_mwh
    # Canceling a simultaneous cycle at fixed charge improves all price scenarios.
    for t in np.flatnonzero(cycle_cost > 1e-8):
        block.charging[int(t)].domain = pyo.UnitInterval


def add_cash_limit(model, block, cash_limit, probability, costs):
    prices = np.asarray(cash_limit.prices_eur_mwh, dtype=float)
    reference = np.asarray(cash_limit.reference_eur, dtype=float)
    budget = cash_limit.max_shortfall_eur
    if (prices.ndim != 2 or not prices.size or prices.shape[1] > len(block.period)
            or reference.shape != prices.shape[:1] or not np.isfinite(prices).all()
            or not np.isfinite(reference).all() or not isfinite(budget) or budget < 0):
        raise ValueError("Cash limit needs finite scenarios and reference cash within the plan")
    model.cash_case = pyo.RangeSet(0, len(prices) - 1)
    model.cash_threshold = pyo.Var(domain=pyo.Reals)
    model.cash_shortfall = pyo.Var(model.cash_case, domain=pyo.NonNegativeReals)
    model.cash_tail = pyo.Constraint(
        model.cash_case,
        rule=lambda m, s: m.cash_shortfall[s] >= m.cash_threshold - trade_profit(block, prices[s], costs) + reference[s],
    )
    model.cash_budget = pyo.Constraint(
        expr=model.cash_threshold - sum(model.cash_shortfall.values()) / (probability * len(prices)) >= -budget,
    )
    return prices


def add_day_ahead_fill_guard(model, hours, battery, minimum_day_ahead_fill, day_ahead_recovery_periods, *, start, target):
    """Constrain the extreme charge paths when every interval can partially fill."""
    if not 0 <= minimum_day_ahead_fill <= 1:
        raise ValueError("Minimum day-ahead fill must be between zero and one")
    if day_ahead_recovery_periods is not None and day_ahead_recovery_periods not in range(1, len(hours) + 1):
        raise ValueError("The recovery window must contain between one and all delivery periods")
    if minimum_day_ahead_fill < 1:
        model.low_fill_soc = pyo.Var(model.period, bounds=(0, battery.usable_mwh))
        model.high_fill_soc = pyo.Var(model.period, bounds=(0, battery.usable_mwh))

        def low_fill_inventory(m, t):
            previous = start if t == 0 else m.low_fill_soc[t - 1]
            return (m.low_fill_soc[t] == previous + minimum_day_ahead_fill * battery.charge_efficiency * m.charge[t]
                    - m.discharge[t] / battery.discharge_efficiency)

        def high_fill_inventory(m, t):
            previous = start if t == 0 else m.high_fill_soc[t - 1]
            return (m.high_fill_soc[t] == previous + battery.charge_efficiency * m.charge[t]
                    - minimum_day_ahead_fill * m.discharge[t] / battery.discharge_efficiency)

        model.low_fill_inventory = pyo.Constraint(model.period, rule=low_fill_inventory)
        model.high_fill_inventory = pyo.Constraint(model.period, rule=high_fill_inventory)
        if day_ahead_recovery_periods is not None and day_ahead_recovery_periods < len(hours):
            cutoff = len(hours) - int(day_ahead_recovery_periods)
            remaining_hours = hours[cutoff:].sum()
            model.recover_from_low_fill = pyo.Constraint(
                expr=model.low_fill_soc[cutoff - 1] >= target - remaining_hours * battery.import_mw * battery.charge_efficiency,
            )
            model.recover_from_high_fill = pyo.Constraint(
                expr=model.high_fill_soc[cutoff - 1] <= target + remaining_hours * battery.export_mw / battery.discharge_efficiency,
            )


def solve_dispatch(
    scenarios: np.ndarray,
    hours: np.ndarray,
    battery: Battery,
    costs: TradingCosts,
    solver,
    risk_weight: float = 0.0,
    tail_probability: float = 0.10,
    *,
    max_discharge_mwh: float | None = None,
    risk_reference: Dispatch | None = None,
    terminal_soc_mwh: float | None = None,
    interim_soc_bounds: tuple[int, float, float] | Sequence[tuple[int, float, float]] | None = None,
    cash_limit: PrefixCashLimit | None = None,
    minimum_day_ahead_fill: float = 1.,
    day_ahead_recovery_periods: int | None = None,
    continuation_eur_per_mwh: np.ndarray | None = None,
    forecast_group_sizes: tuple[int, ...] | None = None,
) -> Dispatch:
    prices = np.atleast_2d(np.asarray(scenarios, dtype=float))
    hours = np.asarray(hours, dtype=float)
    if (prices.ndim != 2 or prices.size == 0 or hours.shape != prices.shape[1:]
            or not np.isfinite(prices).all() or not np.isfinite(hours).all() or (hours <= 0).any()
            or not 0 <= risk_weight <= 1 or not 0 < tail_probability < 1):
        raise ValueError("Invalid scenario prices, interval durations, or risk settings")
    model = battery_model(hours, battery, costs=costs)
    target = battery.target_soc_mwh if terminal_soc_mwh is None else terminal_soc_mwh
    add_day_ahead_fill_guard(model, hours, battery, minimum_day_ahead_fill, day_ahead_recovery_periods,
                            start=battery.initial_soc_mwh, target=target)
    if terminal_soc_mwh is not None:
        if not 0 <= terminal_soc_mwh <= battery.usable_mwh:
            raise ValueError("Terminal charge must be within usable capacity")
        model.soc[len(hours) - 1].fix(terminal_soc_mwh)
    if interim_soc_bounds is not None:
        limits = (interim_soc_bounds,) if len(interim_soc_bounds) == 3 and np.isscalar(interim_soc_bounds[0]) else interim_soc_bounds
        periods = set()
        for period, lower, upper in limits:
            if period in periods or period not in range(len(hours) - 1) or not 0 <= lower <= upper <= battery.usable_mwh:
                raise ValueError("Invalid or repeated charge bounds at an intermediate period")
            periods.add(period)
            model.soc[period].setlb(lower)
            model.soc[period].setub(upper)
    if max_discharge_mwh is not None:
        if not isfinite(max_discharge_mwh) or max_discharge_mwh < 0:
            raise ValueError("Maximum discharge energy must be finite and nonnegative")
        model.discharge_budget = pyo.Constraint(expr=sum(model.discharge.values()) <= max_discharge_mwh)
    if cash_limit is not None:
        cash_prices = add_cash_limit(model, model, cash_limit, tail_probability, costs)
        if cash_prices.shape[1] >= len(hours):
            raise ValueError("Cash limit must cover less than the full horizon")
    if (risk_weight or cash_limit is not None or forecast_group_sizes is not None
            or continuation_eur_per_mwh is None and minimum_day_ahead_fill == 1.):
        minimum = prices.min(axis=0)
        if cash_limit is not None:
            prefix = cash_prices.shape[1]
            minimum[:prefix] = np.minimum(minimum[:prefix], cash_prices.min(axis=0))
        relax_unprofitable_cycles(model, minimum, battery, costs)

    mean_profit = trade_profit(model, prices, costs)
    objective = mean_profit
    reference_profit = np.zeros(len(prices))
    if (risk_weight or forecast_group_sizes is not None) and risk_reference is not None:
        if (risk_reference.imported_mwh.shape != hours.shape or risk_reference.exported_mwh.shape != hours.shape
                or not np.isfinite([risk_reference.imported_mwh, risk_reference.exported_mwh]).all()):
            raise ValueError("Risk reference must cover the same delivery intervals")
        reference_profit = risk_reference.settle(prices, costs, hours=hours).sum(axis=1)
    if forecast_group_sizes is not None:
        if (risk_reference is None or len(forecast_group_sizes) < 2
                or any(not isinstance(size, (int, np.integer)) or size < 1 for size in forecast_group_sizes)
                or sum(forecast_group_sizes) != len(prices)):
            raise ValueError("Forecast agreement needs a reference and at least two complete scenario groups")
        # Each forecast family must support the change in expected after-cost cash.
        model.forecast_agreement = pyo.ConstraintList()
        start = 0
        for stop in np.cumsum(forecast_group_sizes):
            model.forecast_agreement.add(trade_profit(model, prices[start:stop], costs) >= reference_profit[start:stop].mean())
            start = stop
    if risk_weight:
        model.scenario = pyo.RangeSet(0, len(prices) - 1)
        model.threshold = pyo.Var(domain=pyo.Reals)
        model.shortfall = pyo.Var(model.scenario, domain=pyo.NonNegativeReals)
        model.tail = pyo.Constraint(
            model.scenario,
            rule=lambda m, s: m.shortfall[s] >= m.threshold - trade_profit(m, prices[s], costs) + reference_profit[s],
        )
        lower_tail = model.threshold - sum(model.shortfall.values()) / (tail_probability * len(prices))
        objective = (1 - risk_weight) * mean_profit + risk_weight * lower_tail
    if continuation_eur_per_mwh is not None:
        values = np.asarray(continuation_eur_per_mwh, dtype=float)
        if values.shape != hours.shape or not np.isfinite(values).all():
            raise ValueError("Continuation values must be finite and match the dispatch intervals")
        objective += sum(values[t] * (model.discharge[t] - model.charge[t]) for t in model.period)
    model.objective = pyo.Objective(expr=objective, sense=pyo.maximize)
    load_solution(model, solver)
    return Dispatch(*(np.array([pyo.value(variable[t]) for t in model.period])
                      for variable in (model.charge, model.discharge, model.soc)), solver[0])
