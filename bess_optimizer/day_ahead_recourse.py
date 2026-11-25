"""Pair historical forecast errors and plan around tomorrow's forecast update."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .dispatch import Dispatch, add_cash_limit, battery_model, relax_unprofitable_cycles, trade_profit
from .forecast import QUANTILES


@dataclass(frozen=True)
class TwoDayPaths:
    today: np.ndarray
    tomorrow: np.ndarray
    branch: np.ndarray


@dataclass(frozen=True)
class PairedHistory:
    ranks: np.ndarray
    errors: np.ndarray
    branches: np.ndarray
    audit: dict

    def paths(self, today_quantiles, today_quarters, tomorrow_reference, tomorrow_quarters, count, seed):
        sample = np.random.default_rng(seed).choice(len(self.ranks), count, replace=True)
        today = np.column_stack([np.interp(self.ranks[sample, q], QUANTILES, today_quantiles[i])
                                 for i, q in enumerate(today_quarters)])
        tomorrow = tomorrow_reference + self.errors[sample][:, tomorrow_quarters]
        return TwoDayPaths(today, tomorrow, self.branches[sample])


def paired_history(fitted, forward):
    calibration, calibrated = fitted.calibration, fitted.forecast
    median = np.sort(fitted.shifted[:len(calibration)] + calibrated.offsets, axis=1)[:, 4]
    rows = calibration.assign(fresh=median, early=forward.reindex(calibration["delivery_utc"]).to_numpy())
    days = {}
    for day, group in rows.groupby("date", sort=True):
        group = group.sort_values("quarter")
        if (np.array_equal(group["quarter"], np.arange(96)) and day in calibrated.residual_dates
                and np.isfinite(group[["fresh", "early", "price_eur_mwh"]]).all().all()):
            days[day] = group
    dates, available, errors, revisions = [], [], [], []
    for day, current in days.items():
        following = day + pd.Timedelta(days=1)
        if following not in days:
            continue
        night = days[following]
        dates.append(day)
        available.append(night["known_at"].max())
        alignment = current["fresh"].median() - current["early"].median()
        early = night["early"].to_numpy() + alignment
        errors.append(night["price_eur_mwh"].to_numpy() - early)
        revisions.append(night["fresh"].to_numpy() - early)
    if len(dates) < 10:
        raise ValueError("Two-day planning needs at least ten consecutive published pairs for calibration")
    expiry = pd.Timestamp(fitted.audit["calibration_cutoff_utc"])
    if max(available) >= expiry:
        raise ValueError("Two-day calibration includes an outcome published after the fit cutoff")
    revisions = np.asarray(revisions)
    level = np.median(revisions, axis=1)
    opening_spread = revisions[:, :16].mean(axis=1) - revisions[:, 16:].mean(axis=1)
    # Branch on a revision visible before tomorrow's auction, never on tomorrow's clearing price.
    branches = 2 * (level > np.median(level)).astype(int) + (opening_spread > np.median(opening_spread)).astype(int)
    if len(np.unique(branches)) < 2:
        raise ValueError("Calibration has too little variety in the next-day forecast updates")
    audit = {"calibration_pairs": len(dates), "first_pair": dates[0].date().isoformat(),
             "last_pair_first_day": dates[-1].date().isoformat(), "latest_outcome_utc": max(available).isoformat(),
             "fit_cutoff_utc": expiry.isoformat(), "available_branches": int(len(np.unique(branches)))}
    return PairedHistory(calibrated.residual_paths[calibrated.residual_dates.get_indexer(dates)], np.asarray(errors), branches, audit)


def solve_recourse(paths, hours, next_hours, battery, costs, solver, soc_bounds, cash_limit, *,
                   risk_weight, tail_probability, time_limit, allow_replan):
    """Commit one schedule today. Tomorrow's schedule can depend on the new forecast branch."""
    if (paths.today.ndim != 2 or not paths.today.size or paths.today.shape[1] != len(hours)
            or paths.tomorrow.shape != (len(paths.today), len(next_hours)) or not len(next_hours)
            or paths.branch.shape != (len(paths.today),) or not np.isfinite(paths.today).all()
            or not np.isfinite(paths.tomorrow).all() or not np.isfinite(paths.branch).all()
            or not np.isfinite(hours).all() or not np.isfinite(next_hours).all()
            or not (np.asarray(hours) > 0).all() or not (np.asarray(next_hours) > 0).all()
            or not 0 <= soc_bounds[0] <= soc_bounds[1] <= battery.usable_mwh
            or not 0 <= risk_weight <= 1 or not 0 < tail_probability < 1 or not 0 < time_limit < np.inf):
        raise ValueError("Invalid two-day price paths, charge limits, or risk settings")
    nodes = paths.branch if allow_replan else np.zeros(len(paths.today), dtype=int)
    model = pyo.ConcreteModel()
    model.first = pyo.Block(concrete=True)
    model.first.transfer_attributes_from(battery_model(hours, battery, fix_terminal=False, costs=costs))
    closing = model.first.soc[len(hours) - 1]
    closing.bounds = soc_bounds
    cash_prices = add_cash_limit(model, model.first, cash_limit, tail_probability, costs)
    if cash_prices.shape[1] != len(hours):
        raise ValueError("The cash limit must cover the complete first day")
    relax_unprofitable_cycles(model.first, np.minimum(paths.today.min(axis=0), cash_prices.min(axis=0)), battery, costs)
    model.next = pyo.Block(sorted(set(nodes)))
    for node, block in model.next.items():
        block.transfer_attributes_from(battery_model(next_hours, battery, opening_soc=closing, costs=costs))
        relax_unprofitable_cycles(block, paths.tomorrow[nodes == node].min(axis=0), battery, costs)
    model.path = pyo.RangeSet(0, len(paths.today) - 1)
    model.net = pyo.Expression(model.path, rule=lambda m, s: trade_profit(m.first, paths.today[s], costs)
                               + trade_profit(m.next[nodes[s]], paths.tomorrow[s], costs))
    mean = sum(model.net.values()) / len(paths.today)
    model.threshold = pyo.Var(domain=pyo.Reals)
    model.shortfall = pyo.Var(model.path, domain=pyo.NonNegativeReals)
    model.tail = pyo.Constraint(model.path, rule=lambda m, s: m.shortfall[s] >= m.threshold - m.net[s])
    cvar = model.threshold - sum(model.shortfall.values()) / (tail_probability * len(paths.today))
    model.objective = pyo.Objective(expr=(1 - risk_weight) * mean + risk_weight * cvar, sense=pyo.maximize)
    name, backend = solver
    option = "TimeLimit" if name == "gurobi" else "time_limit"
    result = backend.solve(model, load_solutions=False, options={option: time_limit})
    status = result.solver.termination_condition
    if status == pyo.TerminationCondition.maxTimeLimit and not len(result.solution):
        return None, "Cash-limit fallback"
    if status not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"{name} returned {status} while planning through the next day")
    model.solutions.load_from(result)
    first = model.first

    def values(column):
        return np.array([pyo.value(column[t]) for t in first.period])

    imports, exports = values(first.charge), values(first.discharge)
    factor = battery.charge_efficiency * battery.discharge_efficiency
    cycle = np.minimum(imports, exports / factor)
    # A time-limited incumbent may still contain a dominated cycle in a relaxed interval.
    dispatch = Dispatch(imports - cycle, exports - cycle * factor, values(first.soc), name)
    return dispatch, "Optimal" if status == pyo.TerminationCondition.optimal else "Feasible at time limit"
