"""Replan one-way corrections from confirmed inventory, with an independent late fallback."""

from dataclasses import dataclass

import gurobipy as gp
import numpy as np


ETA = .95
WEAR = 5.
MIN = -5.*ETA
MAX = 5./ETA
EPS = 1e-7


def stored(ac):
    return np.where(ac >= 0., ac/ETA, ac*ETA)


def meter(dc):
    return np.where(dc >= 0., dc*ETA, dc/ETA)


@dataclass(frozen=True)
class Window:
    soc: float
    target: float
    schedule: np.ndarray

    def validate(self):
        if (self.schedule.ndim != 1 or not 1 <= len(self.schedule) <= 8
                or not np.isfinite(np.r_[self.soc, self.target, self.schedule]).all()
                or not -EPS <= self.soc <= 40.+EPS or not -EPS <= self.target <= 40.+EPS
                or np.max(abs(self.schedule)) > 5.+EPS):
            raise ValueError("Invalid confirmed meter, endpoint or schedule")
        if not len(self.schedule)*MIN-EPS <= self.soc-self.target <= len(self.schedule)*MAX+EPS:
            raise ValueError("Unreachable handoff. Escalate to the operator.")

    @property
    def error(self):
        return self.soc-self.target-float(stored(self.schedule).sum())

    def remaining(self, step):
        return Window(self.soc-float(stored(step)), self.target, self.schedule[1:])


def reach(window):
    """Intervals of initial SOC that allow exact restoration using one correction direction."""
    window.validate()
    base = stored(window.schedule)
    excess = window.error
    lower = np.full(len(base), MIN) if excess < -EPS else base
    upper = np.full(len(base), MAX) if excess > EPS else base
    low, high = np.empty(len(base)+1), np.empty(len(base)+1)
    low[-1] = high[-1] = window.target
    for t in reversed(range(len(base))):
        low[t] = max(0., low[t+1] + lower[t])
        high[t] = min(40., high[t+1] + upper[t])
    if (np.any(low > high+EPS) or window.soc < low[0]-EPS or window.soc > high[0]+EPS):
        raise ValueError("Handoff requires an unapproved reversal of the correction")
    return lower, upper, low, high


def late(window):
    """Original tracking fallback. No optimization or reliance on an unfilled order."""
    window.validate()
    steps = []
    state = window.soc
    n = len(window.schedule)
    for i, original in enumerate(stored(window.schedule)):
        left = n-i-1
        floor = max(0., window.target+left*MIN)
        ceiling = min(40., window.target+left*MAX)
        dc = np.clip(original, state-ceiling, state-floor)
        state -= dc
        steps.append(dc)
    actions = meter(np.array(steps))
    verify(window, actions)
    return actions


def verify(window, actions):
    """Check all measured energies using the AC convention."""
    window.validate()
    if (actions.shape != window.schedule.shape or not np.isfinite(actions).all()
            or np.max(abs(actions)) > 5.+EPS):
        raise ValueError("Power or telemetry check failed")
    trajectory = window.soc + np.cumsum(ETA*np.maximum(-actions, 0.)-np.maximum(actions, 0.)/ETA)
    delta = actions-window.schedule
    if (np.min(trajectory) < -EPS or np.max(trajectory) > 40.+EPS or abs(trajectory[-1]-window.target) > EPS
            or (delta.min() < -EPS and delta.max() > EPS)):
        raise ValueError("Non-monotone correction or invalid energy trajectory")


def distributed(window):
    """Split the remaining stored-energy error evenly, respecting the backward reachable set."""
    lo, hi, low, high = reach(window)
    baseline = float(stored(window.schedule[0]))
    requested = baseline + window.error/len(window.schedule)
    minimum = max(lo[0], window.soc-high[1])
    maximum = min(hi[0], window.soc-low[1])
    return float(meter(np.clip(requested, minimum, maximum)))


def backup(window):
    """Track the original program until the last feasible one-way correction."""
    lo, hi, low, high = reach(window)
    state = window.soc
    result = []
    for i, nominal in enumerate(stored(window.schedule)):
        dc = np.clip(nominal, max(lo[i], state-high[i+1]), min(hi[i], state-low[i+1]))
        state -= dc
        result.append(dc)
    actions = meter(np.array(result))
    verify(window, actions)
    return actions


def replay(window, *, policy=distributed, clock=None, timeout=.10):
    """Use a fresh state each quarter. Reject unsafe/late decisions before accepting them."""
    if not np.isfinite(timeout) or timeout <= 0:
        raise ValueError("Positive finite deadline required")
    if clock is None:
        from time import perf_counter
        clock = perf_counter
    original = window
    actions, latency, failures = [], [], []
    fallback = backup(window)
    while len(window.schedule):
        start = clock()
        try:
            proposal = float(policy(Window(window.soc, window.target, window.schedule.copy())))
            if not np.isfinite(proposal) or abs(proposal) > 5.+EPS:
                raise ValueError("Invalid power decision")
            future = window.remaining(proposal)
            rest = backup(future) if len(future.schedule) else []
            verify(original, np.array([*actions, proposal, *rest]))
            if clock()-start > timeout:
                raise TimeoutError("Late correction")
            fallback = rest
        except (TypeError, ValueError, RuntimeError, ArithmeticError, TimeoutError) as error:
            proposal = fallback[0]
            fallback = fallback[1:]
            failures.append((len(actions), type(error).__name__))
        actions.append(float(proposal))
        window = window.remaining(proposal)
        latency.append(clock()-start)
    actions = np.array(actions)
    verify(original, actions)
    return actions, latency, failures


def settlement(window, actions, rates):
    verify(window, actions)
    if rates.shape != (len(actions), 2) or not np.isfinite(rates).all():
        raise ValueError("Missing or invalid imbalance valuation")
    deviation = actions-window.schedule
    cash = np.where(deviation > 0., rates[:, 0], rates[:, 1]) @ deviation
    wear = -WEAR*np.maximum(actions, 0.).sum()
    return float(cash), float(wear)


def oracle(window, rates, env):
    """Exact conditional reference. Only unavoidable one-way restoration is allowed."""
    lower, upper, _, _ = reach(window)
    initial = backup(window)
    reference = sum(settlement(window, initial, rates))
    if abs(window.error) <= EPS:
        return initial, reference, reference
    with gp.Model(env=env) as model:
        model.Params.Threads = 1
        model.Params.TimeLimit = 1.
        model.Params.MIPGap = 0.
        model.Params.MIPGapAbs = .00001
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-9
        state = gp.LinExpr(float(window.soc))
        charge = []
        profit = gp.LinExpr()
        for i, scheduled in enumerate(window.schedule):
            d = model.addVar(lb=float(lower[i]), ub=float(upper[i]))
            d.Start = float(stored(initial[i]))
            charge.append(d)
            state = state-d
            model.addConstr(state >= 0.)
            model.addConstr(state <= 40.)
            # The signed imbalance rate is fixed by the direction of repair.
            price = rates[i, int(window.error < 0)]
            points = np.unique(np.clip([MIN, 0., MAX], lower[i], upper[i]))
            amounts = meter(points)
            value = (amounts-scheduled)*price - WEAR*np.maximum(amounts, 0.)
            if len(points) == 1:
                profit += float(value[0])
            else:
                paid = model.addVar(lb=float(value.min()), ub=float(value.max()))
                model.addGenConstrPWL(d, paid, points.tolist(), value.tolist())
                profit += paid
        model.addConstr(state == window.target)
        model.setObjective(profit, gp.GRB.MAXIMIZE)
        model.optimize()
        if model.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT) or not model.SolCount:
            raise ValueError("Unresolved conditional recovery problem")
        actions = meter(np.array([d.X for d in charge]))
        value = sum(settlement(window, actions, rates))
        if (abs(model.ObjVal-value) > .001 or model.ObjBound < max(reference, value)-.001
                or not np.isfinite(model.ObjBound)):
            raise ValueError("Recovery witness failed comparison with cash or upper bound")
        return actions, value, max(value, reference, model.ObjBound)
