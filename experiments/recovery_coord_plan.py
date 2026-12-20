"""Causal wholesale and reserve decisions with independent one-sided inventory protection."""

from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
import numpy as np

from bess_optimizer.ida1 import auction_quote_limits, price_fill_fraction
from experiments.recovery_coord_inputs import ASSUMPTIONS
from experiments.recovery_dispatch import ETA, WEAR, stored


Q = .25
LIMIT = 20.
FEE = .0407
STRESS = Q/ETA
TOL = 1e-6
CLOSE = 5
N = 96
STOP = N-CLOSE
TRANCHE = 10
IDA_MWH = 2.
CASH_LIMIT = 500.
REVISED_LIMIT = 100.
FIRST_BLOCK = 5.
REMAINDER = .25


@dataclass(frozen=True)
class Forecast:
    """Pre-auction fields only. Historical prices and later-stage predictions are absent."""
    endpoints: tuple
    baseline: np.ndarray
    median: np.ndarray
    scenarios: np.ndarray
    reserve: np.ndarray
    duty: np.ndarray


def trajectory(position, endpoints):
    opening, closing = endpoints
    if (position.shape != (N,) or not np.isfinite(position).all() or not np.isfinite(endpoints).all()
            or np.min(endpoints) < -TOL or np.max(endpoints) > 40.+TOL or abs(position).max() > 5.+TOL):
        raise ValueError("Invalid asset endpoints or schedule")
    return opening-np.cumsum(stored(position))


def margin(position, endpoints):
    """Power-independent protection before an empty five-quarter service window."""
    soc = trajectory(position, endpoints)
    bound = np.column_stack((soc[:STOP], 40.-soc[:STOP]))
    end = endpoints[1]
    bound[-1] -= [max(0., end-CLOSE*5.*ETA), max(0., 40.-end-CLOSE*5./ETA)]
    return bound


def power_room(position):
    """Do not bid a reversal across a nonzero wholesale position."""
    power = 4.*position
    up = np.where(power < -TOL, -power, LIMIT-power)
    down = np.where(power > TOL, power, LIMIT+power)
    room = np.column_stack((up, down))
    room[STOP:] = 0.
    return np.maximum(0., room)


def free(position, endpoints, offers):
    if (offers.shape != (N, 2) or not np.isfinite(offers).all() or np.min(offers) < 0.
            or np.any(offers > power_room(position)+TOL) or np.any(offers.sum(axis=1) > LIMIT+TOL)):
        raise ValueError("Service exceeds scheduled mode, power or closing limits")
    result = margin(position, endpoints)-STRESS*offers[:STOP].cumsum(axis=0)
    if np.min(result) < -TOL:
        raise ValueError("Service would depend on a future offsetting order")
    return np.maximum(0., result)


def cash(paths, position):
    return paths @ position - WEAR*np.maximum(0., position).sum()-FEE*np.maximum(0., -position).sum()


def downside(paths, plan, signed):
    loss = np.sort(cash(paths, plan)-cash(paths, signed))
    weights = np.clip(.10*len(paths)-np.arange(len(paths)), 0., 1.)
    return float(loss@weights/weights.sum())


def options(paths):
    """Proxy for the value of a future scheduled bid using only DA scenarios.

    Require the same two 20 EUR/MWh risk buffers as the protected price rule.
    This is an opportunity signal before auction, never a promise of service.
    """
    close = paths[:, -4:].mean(axis=1, keepdims=True)
    sell = paths-WEAR-np.maximum(close+20., 0.)/ETA**2-20.
    buy = (close-20.-WEAR)*ETA**2-paths-20.
    return Q*.10*np.maximum(0., np.stack((sell, buy), axis=2)).mean(axis=0)


def verify_da(forecast, plan, desired, *, budget=CASH_LIMIT):
    soc = trajectory(plan, forecast.endpoints)
    free(plan, forecast.endpoints, desired)
    tail = downside(forecast.scenarios, plan, forecast.baseline)
    if (np.max(soc) > 40.+TOL or np.min(soc) < -TOL or abs(soc[-1]-forecast.endpoints[1]) > TOL
            or not np.isfinite(tail) or tail < -budget-.01):
        raise ValueError("Wholesale plan violates the signed cash budget or handoff")
    return tail


def plan(forecast, env, seconds=2., *, revised=False):
    """Plan a two-day control adjustment with a downside budget on the signed first day."""
    start = perf_counter()
    x = forecast
    budget = REVISED_LIMIT if revised else CASH_LIMIT
    empty = np.zeros((N, 2))
    verify_da(x, x.baseline, empty)
    if (x.scenarios.shape != (32, N) or x.median.shape != (N,) or x.duty.shape != (N, 2)
            or x.reserve.shape != (N, 2) or not all(np.isfinite(v).all() for v in
                                                   (x.median, x.scenarios, x.reserve, x.duty))
            or np.min(x.duty) < 0. or np.max(x.duty) > 1. or seconds <= 0):
        raise ValueError("Invalid reserve or energy planning data")
    # Forecast reserve at a discount to the median. Value a scheduled option
    # only as an alternative use of the same MW. Neither forecast binds a bid.
    cap = .5*np.maximum(0., x.reserve-10.*Q*x.duty)
    mf = options(x.scenarios)
    mf[0] = mf[STOP-1:] = 0.
    with gp.Model(env=env) as model:
        model.Params.Threads = 1
        model.Params.TimeLimit = seconds
        model.Params.MIPGapAbs = .01
        model.Params.FeasibilityTol = 1e-9
        model.Params.IntFeasTol = 1e-9
        model.Params.MIPGap = 1e-5
        buy = model.addVars(N, ub=5.)
        sell = model.addVars(N, ub=5.)
        charging = model.addVars(N, vtype=gp.GRB.BINARY)
        discharging = model.addVars(N, vtype=gp.GRB.BINARY)
        soc = model.addVars(N, ub=40.)
        reserve = model.addVars(STOP, 2, ub=LIMIT)
        manual = model.addVars(STOP, 2, ub=TRANCHE)
        first = model.addVars(STOP, 2, ub=FIRST_BLOCK) if revised else None
        total = [gp.LinExpr(), gp.LinExpr()]
        credit = gp.LinExpr()
        price = [sell[t]-buy[t] for t in range(N)]
        for t in range(N):
            model.addConstr(charging[t]+discharging[t] <= 1)
            model.addConstr(buy[t] <= 5.*charging[t])
            model.addConstr(sell[t] <= 5.*discharging[t])
            model.addConstr(soc[t] == (soc[t-1] if t else x.endpoints[0])+ETA*buy[t]-sell[t]/ETA)
            buy[t].Start = max(0., -x.baseline[t])
            sell[t].Start = max(0., x.baseline[t])
            charging[t].Start = int(x.baseline[t] < 0.)
            discharging[t].Start = int(x.baseline[t] > 0.)
            if t >= STOP:
                continue
            model.addConstr(reserve[t, 0]+reserve[t, 1] <= LIMIT)
            model.addConstr(reserve[t, 0] <= LIMIT*(1.-charging[t])-4*price[t])
            model.addConstr(reserve[t, 1] <= LIMIT*(1.-discharging[t])+4*price[t])
            for side in (0, 1):
                model.addConstr(manual[t, side] <= reserve[t, side])
                if revised:
                    # Credit a MW once, either as scheduled service, the first
                    # high-priority capacity tranche, or discounted extra MW.
                    model.addConstr(first[t, side]+manual[t, side] <= reserve[t, side])
                    first[t, side].Start = 0.
                    credit += (cap[t, side]*(REMAINDER*reserve[t, side]+(1.-REMAINDER)*first[t, side])
                               + (mf[t, side]-REMAINDER*cap[t, side])*manual[t, side])
                else:
                    credit += (cap[t, side]*reserve[t, side] +
                               max(mf[t, side]-cap[t, side], 0.)*manual[t, side])
                total[side] += STRESS*reserve[t, side]
                reserve[t, side].Start = manual[t, side].Start = 0.
            minimum, maximum = 0., 40.
            if t == STOP-1:
                minimum = max(0., x.endpoints[1]-CLOSE*5.*ETA)
                maximum = min(40., x.endpoints[1]+CLOSE*5./ETA)
            model.addConstr(soc[t]-total[0] >= minimum)
            model.addConstr(soc[t]+total[1] <= maximum)
        model.addConstr(soc[N-1] == x.endpoints[1])
        cost = WEAR*sell.sum()+FEE*buy.sum()
        theta = model.addVar(lb=-gp.GRB.INFINITY)
        residual = model.addVars(len(x.scenarios))
        baseline = cash(x.scenarios, x.baseline)
        for k, row in enumerate(x.scenarios):
            delta = gp.quicksum(row[t]*price[t] for t in range(N))-cost-baseline[k]
            model.addConstr(residual[k] >= theta-delta)
        model.addConstr(theta-residual.sum()/(.1*len(x.scenarios)) >= -budget)
        objective = gp.quicksum(x.median[t]*price[t] for t in range(N))-cost+credit
        model.setObjective(objective, gp.GRB.MAXIMIZE)
        model.optimize()
        status = "optimal" if model.Status == gp.GRB.OPTIMAL else "limited"
        desired = empty.copy()
        if model.SolCount and model.Status in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
            selected = np.array([sell[t].X-buy[t].X for t in range(N)])
            selected[abs(selected) < 1e-8] = 0.
            desired[:STOP] = np.maximum(0., [[reserve[t, j].X for j in (0, 1)] for t in range(STOP)])
            desired[abs(desired) < 1e-7] = 0.
        else:
            status = "signed fallback"
            selected = x.baseline.copy()
        tail = verify_da(x, selected, desired, budget=budget)
        return selected, desired, dict(da_status=status, da_seconds=perf_counter()-start, tail_eur=tail)



def capacity(position, endpoints, forecast, duty, known_da, *, earlier=None):
    """Value each MW after expected call exposure and foregone mFRR opportunities."""
    if (forecast.shape != (N, 2, 9) or not np.isfinite(forecast).all() or duty.shape != (N, 2)
            or not np.isfinite(duty).all() or not np.isfinite(known_da).all()):
        raise ValueError("Invalid bid-stage price or duty inputs")
    quote = np.maximum(.01, np.round(forecast[:, :, 3], 2))
    median = forecast[:, :, 4]
    if earlier is not None:
        if earlier.shape != median.shape or not np.isfinite(earlier).all():
            raise ValueError("Invalid pre-auction reserve signal")
        median = .5*(median+earlier)
    cost = 10.*Q*duty+options(known_da[None, :])
    tiers = ((LIMIT, 1.),) if earlier is None else ((FIRST_BLOCK, 1.), (LIMIT-FIRST_BLOCK, REMAINDER))
    values = np.stack([.75*weight*median[:STOP]-cost[:STOP] for _, weight in tiers])
    slack = margin(position, endpoints)
    power = power_room(position)
    bids = np.zeros((N, 2), dtype=int)
    for k in np.argsort(-values.ravel(), kind="stable"):
        tier, rem = divmod(int(k), 2*STOP)
        t, j = divmod(rem, 2)
        if values[tier, t, j] <= 0.:
            break
        room = min(tiers[tier][0], power[t, j]-bids[t, j], LIMIT-bids[t].sum(), slack[t:, j].min()/STRESS)
        amount = max(0, int(np.floor(room+TOL)))
        bids[t, j] += amount
        slack[t:, j] -= STRESS*amount
    free(position, endpoints, bids)
    return bids, quote


def order(position, endpoints, awards, da, quantiles, paths, volume, premium, *, start):
    """Greedy independent 0.1 MW lots. Keep the closing schedule unchanged."""
    n = N-start
    if (start not in (0, 48) or quantiles.shape != (n, 9) or paths.shape != (32, n) or volume.shape != (n, 2)
            or premium.shape != (2,) or not all(np.isfinite(v).all() for v in (da, quantiles, paths, volume, premium))
            or (volume < 0.).any()):
        raise ValueError("Invalid intraday forecast")
    # AC equivalent cost of restoring an extra discharge or sale of surplus.
    close = da[-4:].mean()
    mark = np.array([WEAR+max(0., close+premium[0])/ETA**2, (close-premium[1]-WEAR)*ETA**2])
    buy, sell = auction_quote_limits(quantiles, ASSUMPTIONS)
    prices = np.column_stack((sell, buy))
    score = np.zeros_like(prices)
    for j, sign in enumerate((1., -1.)):
        edge = sign*(paths-mark[j]) - ASSUMPTIONS.fee_eur_mwh
        eligible = price_fill_fraction(sign*(paths-prices[:, j]), ASSUMPTIONS.marginal_fill)
        score[:, j] = (eligible*edge).mean(axis=0)
        score[sign*(prices[:, j]-mark[j]) < ASSUMPTIONS.fee_eur_mwh+1., j] = 0.
    pos = np.zeros(N)
    limits = np.zeros(N)
    budget = np.full(2, IDA_MWH)
    headroom = free(position, endpoints, awards)
    headroom = np.minimum(headroom, IDA_MWH)
    power = power_room(position)
    for k in np.argsort(-score.ravel(), kind="stable"):
        i, j = divmod(int(k), 2)
        if score[i, j] <= 0.:
            break
        t = i+start
        if t >= STOP or awards[t].any() or pos[t] != 0.:
            continue
        mw = min(power[t, j], volume[i, 1-j]*ASSUMPTIONS.opposing_volume_share,
                 budget[j]/STRESS, headroom[t:, j].min()/STRESS)
        size = np.floor(mw*10.+1e-7)/10.
        if size < .1:
            continue
        pos[t] = size if j == 0 else -size
        limits[t] = prices[i, j]
        headroom[t:, j] -= STRESS*size
        budget[j] -= STRESS*size
    verify_order(position, endpoints, awards, pos, start)
    return pos, limits


def verify_order(position, endpoints, awards, offered, start):
    """The all-sale and all-purchase paths enclose every independent partial fill."""
    if (offered.shape != (N,) or not np.isfinite(offered).all() or offered[:start].any() or offered[STOP:].any()
            or np.any((offered != 0.) & awards.any(axis=1)) or np.max(abs(offered)) > LIMIT
            or not np.allclose(offered*10., (offered*10.).round(), atol=TOL, rtol=0.)):
        raise ValueError("Invalid IDA order")
    for direction in (1., -1.):
        filled = direction*np.maximum(direction*offered, 0.)*Q
        if abs(filled).sum()/ETA > IDA_MWH+TOL:
            raise ValueError("IDA inventory envelope exceeded")
        free(position+filled, endpoints, awards)


def slopes(position, endpoints, awards, *, pending_ida):
    """Starting a ramp affects the preceding period. Protect both shoulders."""
    residual = free(position, endpoints, awards)
    room = power_room(position)
    if pending_ida:
        # IDA3 may change any future slot. At its gate it must satisfy the
        # exact two independent extremes tested in verify_order.
        residual[48:] = np.maximum(0., residual[48:]-IDA_MWH)
        room[48:] = 0.
    room[awards.any(axis=1)] = 0.
    spare = np.minimum.accumulate(residual[::-1], axis=0)[::-1]
    mw = np.zeros((N, 2), dtype=int)
    mw[1:STOP-1] = np.floor(np.minimum.reduce((room[:STOP-2], room[1:STOP-1], room[2:STOP]))+TOL)
    capacities = np.zeros_like(mw)
    capacities[1:STOP-1] = np.floor(spare[:STOP-2]/STRESS+TOL)
    return np.minimum(TRANCHE, mw), capacities


def nomination(board, t, issued, results, wait):
    """Only acknowledged awards free headroom. Unknown directions remain independently at risk."""
    if wait < 2:
        raise ValueError("Unknown preceding awards must remain protected")
    power, budget = board
    cutoff = max(0, t-wait+1)
    locked = results[:cutoff].sum(axis=0)+issued[cutoff:t].sum(axis=0)
    return np.minimum(power[t], np.maximum(0, budget[t]-locked))
