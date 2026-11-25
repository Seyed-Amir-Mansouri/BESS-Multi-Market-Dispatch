"""Bound the value of aFRR energy prices at a fixed energy position and award."""

import numpy as np
import pyomo.environ as pyo

from .afrr_energy import effective_price_profile
from .dispatch import battery_model, power_wear_at
from .five_market_benchmark import BenchmarkSolution, solve_benchmark_model
from .reserve import QUARTER_HOURS
from .reserve_activation import activation_ledger, recovery_soc_bounds
from .reserve_commitment import charge_change
from .settlement import wear_charges

AFRR_CASH_TERMS = ("activation_eur", "imbalance_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur")


def recovery_cash(model, schedule, prices, start, battery, costs):
    """Follow the planned position while the remaining periods can restore the charge target."""
    count = len(schedule)
    block = model.recovery = pyo.Block(concrete=True)
    block.transfer_attributes_from(battery_model(np.full(count, QUARTER_HOURS), battery,
                                                 opening_soc=model.soc[start], costs=costs))
    block.below = pyo.Var(block.period, domain=pyo.Binary)
    block.above = pyo.Var(block.period, domain=pyo.Binary)
    block.surplus = pyo.Var(block.period, domain=pyo.NonNegativeReals)
    block.deficit = pyo.Var(block.period, domain=pyo.NonNegativeReals)
    block.export_deviation = pyo.Var(block.period, domain=pyo.Binary)
    block.recovery_rule = pyo.ConstraintList()
    cash = []
    for t in block.period:
        previous = model.soc[start] if t == 0 else block.soc[t - 1]
        change = float(charge_change(schedule[t], battery))
        floor, ceiling = recovery_soc_bounds(battery, (count - t - 1) * QUARTER_HOURS)
        block.soc[t].setlb(floor)
        block.soc[t].setub(ceiling)
        if floor < ceiling:
            # The three modes clamp the proposed charge at the reachable bounds.
            proposed = previous + change
            below, above = block.below[t], block.above[t]
            big = battery.usable_mwh + abs(change)
            block.recovery_rule.add(below + above <= 1)
            block.recovery_rule.add(block.soc[t] - proposed >= -big * above)
            block.recovery_rule.add(block.soc[t] - proposed <= big * below)
            block.recovery_rule.add(block.soc[t] <= floor + (ceiling - floor) * (1 - below))
            block.recovery_rule.add(block.soc[t] >= ceiling - (ceiling - floor) * (1 - above))
        else:
            block.below[t].fix(0)
            block.above[t].fix(0)
        net = block.discharge[t] - block.charge[t]
        block.recovery_rule.add(net - schedule[t] == block.surplus[t] - block.deficit[t])
        block.recovery_rule.add(block.surplus[t] <= max(0., battery.export_mw * QUARTER_HOURS - schedule[t])
                                * block.export_deviation[t])
        block.recovery_rule.add(block.deficit[t] <= max(0., battery.import_mw * QUARTER_HOURS + schedule[t])
                                * (1 - block.export_deviation[t]))
        cash.append(prices[t, 0] * block.surplus[t] - prices[t, 1] * block.deficit[t]
                    - costs.marginal_import_eur_mwh * block.charge[t] - costs.marginal_export_eur_mwh * block.discharge[t]
                    - power_wear_at(block, t))
    return sum(cash)


def price_hindsight(rows, awards, profile, battery, costs, recovery_start, limits, solver, *, export_first):
    """Price every required bid within the original bounds, knowing the realized proxy path."""
    schedule = rows["scheduled_mwh"].to_numpy()
    fractions, rates = profile
    prices = rows[["imbalance_up", "imbalance_down"]].to_numpy()
    if (not 0 <= recovery_start < len(schedule) or awards.shape != (len(schedule), 2) or fractions.shape != awards.shape
            or rates.shape != awards.shape or not np.isfinite(schedule).all() or not np.isfinite(awards).all()
            or not np.isfinite(fractions).all() or not np.isfinite(rates).all() or not np.isfinite(prices[recovery_start:]).all()
            or (awards < 0).any() or (fractions < 0).any() or (fractions.sum(axis=1) > 1 + 1e-9).any()
            or awards[recovery_start:].any() or np.any(schedule + awards[:, 0] * QUARTER_HOURS > battery.export_mw * QUARTER_HOURS + 1e-7)
            or np.any(schedule - awards[:, 1] * QUARTER_HOURS < -battery.import_mw * QUARTER_HOURS - 1e-7)):
        raise ValueError("aFRR price hindsight needs aligned activation, available power and a reserve-free recovery window")

    best_priority = np.broadcast_to([limits.min_eur_mwh, limits.max_eur_mwh], awards.shape)
    least_priority = np.broadcast_to([limits.max_eur_mwh, limits.min_eur_mwh], awards.shape)
    can_call = effective_price_profile(profile, best_priority)[0] * awards > 0
    must_call = effective_price_profile(profile, least_priority)[0] * awards > 0
    model = pyo.ConcreteModel()
    model.call = pyo.Var([tuple(i) for i in np.argwhere(can_call & ~must_call)], domain=pyo.Binary)
    model.soc = pyo.Var(range(recovery_start + 1), bounds=(0., battery.usable_mwh))
    model.soc[0].fix(battery.initial_soc_mwh)
    model.delivery = pyo.ConstraintList()
    cash = []

    def metered_cash(net, hours):
        imported, exported = max(-net, 0.), max(net, 0.)
        return -(costs.marginal_import_eur_mwh * imported + (costs.export_eur_mwh + costs.export_tax_eur_mwh) * exported
                 + float(wear_charges(exported, hours, costs)))

    direction = (0, None, 1) if export_first else (1, None, 0)
    for t in range(recovery_start):
        soc = model.soc[t]
        for side in direction:
            fraction = max(0., 1 - fractions[t].sum()) if side is None else fractions[t, side]
            if fraction == 0:
                continue
            hours = fraction * QUARTER_HOURS
            base = schedule[t] * fraction
            movement, value = float(charge_change(base, battery)), metered_cash(base, hours)
            if side is not None and can_call[t, side]:
                sign = 1 if side == 0 else -1
                activation = sign * awards[t, side] * hours
                # A rejected call leaves this segment at the scheduled power.
                taken = 1 if must_call[t, side] else model.call[t, side]
                meter = base + activation
                value += taken * (metered_cash(meter, hours) - value + activation * rates[t, side])
                movement += taken * (float(charge_change(meter, battery)) - movement)
            soc += movement
            model.delivery.add(pyo.inequality(0., soc, battery.usable_mwh))
            cash.append(value)
        model.delivery.add(model.soc[t + 1] == soc)

    repair = recovery_cash(model, schedule[recovery_start:], prices[recovery_start:], recovery_start, battery, costs)
    model.objective = pyo.Objective(expr=sum(cash) + repair, sense=pyo.maximize)
    result = solve_benchmark_model(model, solver)
    if result.feasible_eur is None:
        return result, None
    accepted = must_call.copy()
    for index, variable in model.call.items():
        accepted[index] = pyo.value(variable) > .5
    quotes = np.where(awards > 0, np.where(accepted, best_priority, least_priority), np.nan)
    requested = effective_price_profile(profile, quotes)
    summary, ledger = activation_ledger(rows, awards, requested, battery, costs, recovery_start, export_first=export_first)
    metered = float(ledger[list(AFRR_CASH_TERMS)].sum().to_numpy() @ [1, 1, -1, -1, -1])
    if not summary["fully_delivered"] or abs(metered - result.feasible_eur) > .01:
        raise RuntimeError("The hindsight energy bids did not reproduce their cash and physical dispatch in replay")
    return BenchmarkSolution(metered, max(metered, result.upper_eur)), quotes
