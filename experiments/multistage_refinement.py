"""Final design trial. Penalize weak DA cash and uncertain later payments."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import gurobipy as gp
import numpy as np

from bess_optimizer.auction_holdout import fingerprint
from experiments import multistage_replay as runner
from experiments import recovery_coord_plan as policy
from experiments.multistage_capacity import allocate
from experiments.multistage_history import estimates


def source_lock():
    return {**runner.source_lock(), Path(__file__).name: fingerprint(Path(__file__))}


def risk_charge(model, p, scenarios, cost):
    """Charge a euro for each euro of adverse-decile wholesale cash below EUR 500.

    This is a soft objective term. The relative loss constraint and the action
    domain of the original EUR 500 benchmark remain unchanged.
    """
    threshold = model.addVar(lb=-gp.GRB.INFINITY)
    losses = model.addVars(len(scenarios))
    for k, row in enumerate(scenarios):
        profit = gp.quicksum(float(px)*p.net(t) for t, px in enumerate(row))-cost
        model.addConstr(losses[k] >= threshold-profit)
    charge = model.addVar()
    model.addConstr(charge >= policy.CASH_LIMIT-threshold+losses.sum()/(.10*len(scenarios)))
    return charge


def discount(values):
    """Discount the value of an uncertain MW by one empirical standard error."""
    paths = values.revenue_paths
    if len(paths) < 2 or not np.isfinite(paths).all():
        raise ValueError("Insufficient empirical reserve outcomes")
    penalty = np.std(paths, axis=0, ddof=1)/np.sqrt(len(paths))
    return replace(values, service=np.maximum(0., values.service-penalty))


def merit(paths, orders):
    cash = (paths*orders).sum(axis=(1, 2))
    return float(cash.mean()-cash.std(ddof=1)/np.sqrt(len(cash)))


def diversified(plan, endpoints, paths):
    """Allocate one MW at a time using the entire portfolio's dispersion.

    Update the marginal cost of concentration after each lot. Each earlier
    session is a single draw across all products, preserving joint shocks.
    """
    k = len(paths)
    if k < 2 or paths.shape != (k, policy.N, 2) or not np.isfinite(paths).all():
        raise ValueError("Invalid service scenarios")
    mean = paths.mean(axis=0)[:policy.STOP]
    centered = paths[:, :policy.STOP]-mean
    order = np.zeros((policy.N, 2), dtype=int)
    room = policy.power_room(plan)[:policy.STOP]
    energy = policy.margin(plan, endpoints)
    shocks = np.zeros(k)
    dispersion = 0.
    while True:
        valid = (room-order[:policy.STOP] >= 1.-policy.TOL)
        valid &= order[:policy.STOP].sum(axis=1, keepdims=True) < policy.LIMIT
        valid &= np.minimum.accumulate(energy[::-1], axis=0)[::-1] >= policy.STRESS-policy.TOL
        if not valid.any():
            break
        new_risk = np.linalg.norm(centered+shocks[:, None, None], axis=0)/np.sqrt(k*(k-1))
        gain = np.where(valid, mean+dispersion-new_risk, -np.inf)
        t, j = np.unravel_index(gain.argmax(), gain.shape)
        if gain[t, j] <= 0.:
            break
        order[t, j] += 1
        energy[t:, j] -= policy.STRESS
        shocks += centered[:, t, j]
        dispersion = new_risk[t, j]
    policy.free(plan, endpoints, order)
    return order


def gate(day, plan, endpoints, observed, da, reserve, quantiles, close, c_template):
    values = estimates(day, observed, da, reserve, quantiles=quantiles, close=close.mean(axis=0))
    alternative = np.maximum(values.ida.max(axis=0), values.manual)*values.acceptance
    paths = values.revenue_paths-alternative
    projected = allocate(plan, endpoints, np.maximum(values.service, 1.e-8), c_template)
    free = diversified(plan, endpoints, paths)
    choices = {"hold": np.zeros_like(projected), "protected C": projected, "diversified": free}
    prices = {k: merit(paths, orders) for k, orders in choices.items()}
    key = max(prices, key=prices.get)
    quote = np.maximum(.01, np.round(quantiles[:, :, 3], 2))
    return choices[key], quote, dict(capacity_choice=key,
                                     expected_award_mw_quarters=(values.acceptance*choices[key]).sum(),
                                     expected_capacity_eur=(values.capacity*choices[key]).sum(),
                                     projected_c_eur=prices["protected C"], linked_eur=prices["diversified"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    options = parser.parse_args()
    runner.design(options.archive.resolve(), options.target, refinement=sys.modules[__name__])
