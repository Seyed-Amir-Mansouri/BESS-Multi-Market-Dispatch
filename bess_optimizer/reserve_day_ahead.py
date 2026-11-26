"""Value aFRR headroom before choosing the day-ahead energy schedule."""

import json

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .activation_risk import protect_repeated_calls
from .afrr_capacity_hindsight import guard_capacity, guard_single_call
from .dispatch import Dispatch, PrefixCashLimit, add_cash_limit, battery_model, trade_profit
from .five_market_benchmark import solve_benchmark_model
from .reserve import PRICE_FIELDS, QUARTER_HOURS, reserve_plan, stress_margins
from .reserve_commitment import ReserveCommitment


def capacity_forecast(path, expected, settings):
    metadata = json.loads((path / "screen.json").read_text(encoding="utf-8"))
    if (metadata["price_feature_cutoff"] != "DA"
            or any(metadata[key] != settings[key] for key in ("train_end", "calibration_end"))
            or metadata["calibration_end"] >= metadata["test_start"]):
        raise ValueError("Use balancing forecasts frozen at the same training and calibration cutoffs as day-ahead")
    rows = pd.read_csv(path / "intervals.csv", usecols=["delivery_utc", *PRICE_FIELDS])
    rows["delivery_utc"] = pd.to_datetime(rows["delivery_utc"], utc=True, format="mixed")
    aligned = rows.set_index("delivery_utc").reindex(expected)
    return aligned.to_numpy(), metadata


def plan_reserve_before_auction(median, prices, scenarios, reference, battery, costs, budget, probability,
                                recovery_quarters, solver, backup_solver, *, expected_fraction=.5, terminal_margin=2.,
                                repeat_fractions=None, combine_full_call=False):
    """Use a discounted capacity forecast and keep the energy-only downside limit."""
    count = len(prices)
    if (median.shape != (count, 2) or not np.isfinite(median).all() or not 1 <= recovery_quarters < count
            or not 0 < expected_fraction <= 1):
        raise ValueError("Reserve planning needs finite directional prices, a recovery window and a receipt discount")
    recovery_start = count - recovery_quarters
    weights = expected_fraction * np.maximum(median, 0.)
    hours = np.full(count, QUARTER_HOURS)
    nominal = reference.exported_mwh - reference.imported_mwh
    up, down, _ = reserve_plan(nominal, weights, battery, 1, terminal_margin, backup_solver,
                               recovery_periods=recovery_quarters, repeat_fractions=repeat_fractions, combine_full_call=combine_full_call)
    protected = np.column_stack((up, down))
    baseline_objective = float(reference.settle(prices, costs, hours=hours).sum() + (protected * weights).sum())
    reference_profit = reference.settle(scenarios, costs, hours=hours).sum(axis=1)

    model = battery_model(hours, battery, costs=costs)
    add_cash_limit(model, model, PrefixCashLimit(scenarios, reference_profit, budget), probability, costs)
    active = [tuple(index) for index in np.argwhere(weights[:recovery_start] > 0)]
    model.capacity = pyo.Block(active)
    qualified = battery.export_mw, battery.import_mw
    for (t, side), block in model.capacity.items():
        block.offered = pyo.Var(domain=pyo.NonNegativeIntegers, bounds=(0, int(qualified[side])))
    model.reserve = pyo.Block(concrete=True)
    periods = sorted({t for t, _ in active})
    imports, exports, inventory = (list(vector.values()) for vector in (model.charge, model.discharge, model.soc))
    guard_capacity(model.reserve, model.capacity, {t: exports[t] - imports[t] for t in periods}, periods,
                   battery.import_mw * QUARTER_HOURS, battery.export_mw * QUARTER_HOURS,
                   availability="offered", allow_mode_switch=False)
    guard_single_call(model.reserve, model.capacity, imports, exports, inventory, battery, recovery_start,
                      availability="offered", allow_mode_switch=False, terminal_margin_mwh=terminal_margin)
    if repeat_fractions is not None:
        capacity = {key: block.offered for key, block in model.capacity.items()}
        up, down = ([capacity.get((t, side), 0.) for t in range(count)] for side in (0, 1))
        protect_repeated_calls(model.reserve, inventory, up, down, repeat_fractions, battery, terminal_margin, recovery_start,
                               combine_full_call=combine_full_call)
    income = sum(weights[t, side] * block.offered for (t, side), block in model.capacity.items())
    model.objective = pyo.Objective(expr=trade_profit(model, prices, costs) + income, sense=pyo.maximize)
    solution = solve_benchmark_model(model, solver)
    if solution.feasible_eur is None or solution.feasible_eur < baseline_objective - .01:
        return reference, protected, "reference", float((protected * weights).sum())
    plan = Dispatch(*(np.array([pyo.value(variable[t]) for t in model.period])
                      for variable in (model.charge, model.discharge, model.soc)), solver[0])
    offers = np.zeros_like(median)
    for key, block in model.capacity.items():
        offers[key] = round(pyo.value(block.offered))
    margins = stress_margins(plan.exported_mwh - plan.imported_mwh, offers[:, 0], offers[:, 1], battery, 1, terminal_margin)
    relative = plan.settle(scenarios, costs, hours=hours).sum(axis=1) - reference_profit
    mass = np.clip(len(relative) * probability - np.arange(len(relative)), 0., 1.)
    if min(margins) < -1e-6 or mass @ np.sort(relative) / mass.sum() < -budget - .01:
        raise RuntimeError("The day-ahead reserve plan exceeded its charge or energy cash limit")
    if repeat_fractions is not None:
        reserve = ReserveCommitment(offers[:, 0], offers[:, 1], 1, terminal_margin,
                                    repeat_fractions=repeat_fractions, combine_full_call=combine_full_call)
        if not reserve.baseline_is_feasible(plan.exported_mwh - plan.imported_mwh, hours, battery, recovery_start, None):
            raise RuntimeError("The day-ahead reserve plan exceeded the repeated-call limits")
    return plan, offers, "optimized", float((offers * weights).sum())
