"""Nonanticipative DA scheduling and conditional reserve reallocation.

The conditional portfolios value optional flexibility. They are never submitted.
Only an independently verified action at its own gate may enter execution.
"""

from time import perf_counter

import gurobipy as gp
import numpy as np

from experiments import recovery_coord_plan as policy
from experiments import recovery_reference_model as model_tools
from experiments.multistage_capacity import allocate
from experiments.multistage_history import estimates

N, STOP = policy.N, policy.STOP
SUM = gp.quicksum
DA_DEADLINE = 3.
DOWNSIDE_WEIGHT = .10


def nodes(x, day, observations):
    """Two equiprobable branches split by the DA price of replenishing at close."""
    if (x.scenarios.shape != (32, N) or not np.isfinite(x.scenarios).all()
            or x.median.shape != (N,) or not np.isfinite(x.median).all()):
        raise ValueError("Incomplete day-ahead forecast")
    ordering = np.argsort(x.scenarios[:, -4:].mean(axis=1), kind="stable")
    return [estimates(day, observations, x.scenarios[index].mean(axis=0), x.reserve)
            for index in np.split(ordering, 2)]


def recourse(model, p, closing, values, rate):
    """Continuous relaxation of future opportunity, with shared MW and SOC.

    One MW can back a capacity offer, a later auction or scheduled balancing.
    Keep reserve and scheduled actions distinct from wholesale changes. The
    execution pass checks exact integer sizes, fills and both ramp shoulders.
    """
    reserve = model.addVars(STOP, 2, ub=policy.LIMIT)
    manual = model.addVars(STOP, 2, ub=policy.TRANCHE)
    intraday = model.addVars(2, STOP, 2, ub=7.6)
    credit, spent = gp.LinExpr(), [gp.LinExpr(), gp.LinExpr()]
    for m in (0, 1):
        for j in (0, 1):
            model.addConstr(intraday.sum(m, "*", j) <= 7.6)
    for t in range(STOP):
        low, high = model_tools.limits(t, closing)
        occupied = gp.LinExpr()
        for j in (0, 1):
            r, f = reserve[t, j], manual[t, j]
            trades = intraday[0, t, j]+intraday[1, t, j]
            if t < 48:
                intraday[1, t, j].UB = 0.
            if t == 0 or t == STOP-1:
                f.UB = 0.
            else:
                model.addConstr(f <= 4.*p.room(t-1, j))
                model.addConstr(f <= 4.*p.room(t+1, j))
            used = r+f+trades
            model.addConstr(used <= 4.*p.room(t, j))
            occupied += used
            spent[j] += policy.STRESS*used
            # Reserve the scheduled ramp's inventory from the preceding slot.
            early = policy.STRESS*manual[t+1, j] if t+1 < STOP else 0.
            margin = p.soc[t]-low if j == 0 else high-p.soc[t]
            model.addConstr(spent[j]+early <= margin)
            credit += rate*values.service[t, j]*r + values.manual[t, j]*f
            for m in (0, 1):
                credit += values.ida[m, t, j]*intraday[m, t, j]
        model.addConstr(occupied <= policy.LIMIT)
    return credit


def optimize(x, branches, rate, env, *, risk_charge=None):
    """One DA bid vector for both price regimes, under the original cash budget."""
    if not 0 <= rate <= 1 or len(branches) != 2:
        raise ValueError("Expected two conditional price branches and a probability")
    with gp.Model(env=env) as model:
        model.Params.Threads = 1
        model.Params.TimeLimit = 2.
        model.Params.FeasibilityTol = 1.e-9
        model.Params.IntFeasTol = 1.e-9
        model.Params.MIPGap = 1.e-5
        model.Params.MIPGapAbs = .01
        p = model_tools.program(model, x.endpoints[0])
        model.addConstr(p.soc[-1] == x.endpoints[1])
        for t, mw in enumerate(x.baseline):
            p.buy[t].Start = max(0., -mw)
            p.sell[t].Start = max(0., mw)
            p.charging[t].Start = int(mw < 0.)
            p.exporting[t].Start = int(mw > 0.)
        cost = policy.WEAR*SUM(p.sell)+policy.FEE*SUM(p.buy)
        baseline = policy.cash(x.scenarios, x.baseline)
        theta = model.addVar(lb=-gp.GRB.INFINITY)
        residual = model.addVars(len(x.scenarios))
        for k, row in enumerate(x.scenarios):
            gain = SUM(float(px)*p.net(t) for t, px in enumerate(row))-cost-baseline[k]
            model.addConstr(residual[k] >= theta-gain)
        tail = theta-residual.sum()/(.1*len(x.scenarios))
        model.addConstr(tail >= -policy.CASH_LIMIT)
        wholesale = SUM(float(px)*p.net(t) for t, px in enumerate(x.median))-cost
        credit = [recourse(model, p, x.endpoints[1], node, rate) for node in branches]
        objective = (1.-DOWNSIDE_WEIGHT)*(wholesale+.5*SUM(credit))+DOWNSIDE_WEIGHT*tail
        if risk_charge is not None:
            objective -= risk_charge(model, p, x.scenarios, cost)
        model.setObjective(objective, gp.GRB.MAXIMIZE)
        model.optimize()
        if not model.SolCount or model.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
            raise ValueError("No verified candidate by solver cutoff")
        plan = np.array([p.net(t).getValue() for t in range(N)])
        plan[abs(plan) < 1.e-8] = 0.
        return plan, dict(da_status="optimal" if model.Status == gp.GRB.OPTIMAL else "limited",
                          low_value_eur=credit[0].getValue(), high_value_eur=credit[1].getValue(),
                          solver_seconds=model.Runtime, mip_gap=model.MIPGap)


def decide(day, x, observations, rate, env, *, budget=DA_DEADLINE, refinement=None):
    start = perf_counter()
    empty = np.zeros((N, 2))
    policy.verify_da(x, x.baseline, empty)
    try:
        branches = nodes(x, day, observations)
        if refinement is None:
            plan, info = optimize(x, branches, rate, env)
        else:
            plan, info = optimize(x, [refinement.discount(v) for v in branches], rate, env,
                                  risk_charge=refinement.risk_charge)
        tail = policy.verify_da(x, plan, empty)
        if perf_counter()-start < budget:
            return plan, dict(**info, tail_eur=tail, da_seconds=perf_counter()-start)
        reason = "deadline"
    except (ValueError, gp.GurobiError, ArithmeticError, KeyError) as error:
        reason = type(error).__name__
    return x.baseline.copy(), dict(da_status="signed fallback "+reason, tail_eur=0.,
                                   da_seconds=perf_counter()-start)


def price_bids(values, offers, alternatives):
    """Expected service cash less forgone use, with the bottom historical decile."""
    opportunities = (alternatives*offers).sum()
    scenarios = (values.revenue_paths*offers).sum(axis=(1, 2))
    count = int(np.ceil(.10*len(scenarios)))
    tail = np.sort(scenarios)[:count].mean()
    return (1.-DOWNSIDE_WEIGHT)*scenarios.mean()+DOWNSIDE_WEIGHT*tail-opportunities


def gate(day, plan, endpoints, observed, da, reserve, quantiles, close, c_template):
    """Choose one integer offer per side at the registered Q25 price.

    Only the original control's pre-clear quantities are supplied, never
    historical same-day awards or prices from the balancing auction.
    """
    v = estimates(day, observed, da, reserve, quantiles=quantiles, close=close.mean(axis=0))
    alternative = np.maximum(v.ida.max(axis=0), v.manual)
    alternative *= v.acceptance
    scores = v.service-alternative
    projected = allocate(plan, endpoints, np.maximum(v.service, 1.e-8), c_template)
    free = allocate(plan, endpoints, scores, np.full((N, 2), 20))
    choices = {"hold": np.zeros_like(projected), "protected C": projected, "linked": free}
    prices = {k: price_bids(v, orders, alternative) for k, orders in choices.items()}
    key = max(prices, key=prices.get)
    quote = np.maximum(.01, np.round(quantiles[:, :, 3], 2))
    return choices[key], quote, dict(capacity_choice=key, expected_award_mw_quarters=(v.acceptance*choices[key]).sum(),
                                     expected_capacity_eur=(v.capacity*choices[key]).sum(),
                                     projected_c_eur=prices["protected C"], linked_eur=prices["linked"])
