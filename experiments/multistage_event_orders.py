"""Causal order sizing and full pending-order protection in the event sensitivity."""
from datetime import datetime, time, timedelta
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.market import Market, MADRID
from experiments import multistage_events as events
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as decisions
from experiments import recovery_coord_verify as verify

N, STOP, STRESS = policy.N, policy.STOP, policy.STRESS
SIGN = np.array([1., -1.])


def extremes(position, orders):
    return [position+side*.25*np.maximum(0., side*orders) for side in SIGN]


def board(position, endpoints, awards, orders):
    """Protect every combination of individual fills, even after expiry."""
    upper, lower = extremes(position, orders)
    p1, b1 = policy.slopes(upper, endpoints, awards, pending_ida=False)
    p2, b2 = policy.slopes(lower, endpoints, awards, pending_ida=False)
    power = np.minimum(p1, p2)
    power[np.convolve((orders != 0.).astype(int), np.ones(3), mode="same") > 0] = 0
    return power, np.minimum(b1, b2)


def request(start, position, endpoints, awards, previous, locked, da_close, prices, sizes):
    """Decide on one hourly block using only past prices and available capacity."""
    if (start not in range(events.FIRST, STOP, 4) or prices.shape != (4,) or sizes.shape != (4, 2)
            or not np.isfinite(prices).all() or not np.isfinite(da_close) or np.any(sizes < 0)
            or not np.isfinite(sizes).all() or previous[start:].any() or locked[start-1:].any()):
        raise ValueError("Invalid as-of order state")
    result = previous.copy()
    residual = policy.free(position, endpoints, awards)
    residual -= STRESS*np.cumsum(locked, axis=0)[1:STOP+1]
    prior = np.maximum(0., previous[:, None]*SIGN)
    used = STRESS*prior.sum(axis=0)
    # The worst DC cost of either side is 1/eta per MWh. Recompute the
    # actual independent extremes so a reduced import retains its slack.
    for j, candidate in enumerate(extremes(position, previous)):
        residual[:, j] += (policy.margin(candidate, endpoints)-policy.margin(position, endpoints))[:, j]
    if residual.min() < -1e-6:
        raise ValueError("Outstanding service is not independently covered")
    mark = np.array([policy.WEAR+max(0., da_close)/policy.ETA**2, (da_close-policy.WEAR)*policy.ETA**2])
    edge = (prices[:, None]-mark)*SIGN-.1
    room = policy.power_room(position)
    for k in np.argsort(-edge.ravel(), kind="stable"):
        i, j = divmod(int(k), 2)
        t = start+i
        if edge[i, j] < 1. or t >= STOP or result[t] or awards[t].any():
            continue
        mw = min(room[t, j], sizes[i, j]/10., (policy.IDA_MWH-used[j])/STRESS,
                 residual[t:, j].min()/STRESS)
        amount = np.floor(10.*mw+1e-7)/10.
        if amount > 0.:
            result[t] = SIGN[j]*amount
            used[j] += STRESS*amount
            residual[t:, j] -= STRESS*amount
    policy.verify_order(position, endpoints, awards, result, events.FIRST)
    for candidate in extremes(position, result):
        verify.upper_path(candidate, *endpoints, awards, locked)
    return result


def settled(tape, orders, slow):
    depth = tape["slow" if slow else "fast"]
    side = (orders < 0).astype(int)
    lots = np.minimum(np.rint(10.*abs(orders)), depth[np.arange(N), side])
    fills = np.sign(orders)*lots/40.
    return fills, fills*tape["limit"]-.1*abs(fills)


def pending(calendar, now, bids, wins, delayed):
    """Only acknowledged service calls can release reserved power or energy."""
    received = calendar+pd.Timedelta(minutes=12.5 if delayed else -6.5)
    return np.where((received < now)[:, None], wins, bids)


def coordinate(day, tape, calendar, second, position, awards, known2, known3, scenario):
    """Interleave T-27 scheduled updates with :34 continuous requests.

    No print-based outcome enters a later decision. Delivery uses the terminal
    public reconstruction. This is a conservative reservation, not queue data.
    """
    delayed = scenario == "delay"
    wait = 3 if delayed else 2
    initial = datetime.combine(day-timedelta(days=1), time(22, 55), MADRID)
    ready = bool(pd.notna(known2) and known2 < initial)
    gate3 = Market.IDA3.intraday_gate(day)
    release = max(gate3, known3) if pd.notna(known3) else pd.NaT
    endpoints = tape["endpoints"]
    first, bids, wins = np.zeros((3, N, 2), dtype=int)
    quote = np.zeros((N, 2))
    orders = np.zeros(N)
    worst = batch = setup = 0.
    failures = 0
    if ready:
        start = perf_counter()
        early = policy.slopes(second, endpoints, awards, pending_ida=True)
        early_prices = decisions.manual.limits(second, tape["da_price"], "protected")
        for t in range(N):
            first[t] = policy.nomination(early, t, first, wins, N+1)
        setup = perf_counter()-start
    updated = None
    batches = {events.clock(day, k): k for k in range(events.FIRST, STOP, 4)}
    for t, stamp in enumerate(calendar):
        decision = stamp-27*events.MIN
        if ready:
            start = perf_counter()
            if pd.notna(release) and release < decision and updated is None:
                updated = (board(position, endpoints, awards, orders),
                           decisions.manual.limits(position, tape["da_price"], "protected"))
            offers, prices = updated if updated is not None else (early, early_prices)
            bids[t] = policy.nomination(offers, t, bids, wins, wait)
            quote[t] = prices[t]
            worst = max(worst, perf_counter()-start)
            depth = tape["mf_depth"][t]
            volume = tape["mf_volume"][t]
            if scenario == "half_depth":
                depth = np.minimum(volume, depth)//2
            wins[t] = decisions.manual.execution(bids[t], quote[t], tape["mf_rate"][t], volume, depth,
                                                "depth", day.toordinal(), t)
        now = decision+events.MIN
        if now not in batches or pd.isna(release) or release >= now:
            continue
        k = batches[now]
        start = perf_counter()
        locked = pending(calendar, now, bids, wins, delayed)
        proposed = request(k, position, endpoints, awards, orders, locked, tape["da_price"][-4:].mean(),
                           tape["limit"][k:k+4], tape["size"][k:k+4])
        elapsed = perf_counter()-start
        batch = max(batch, elapsed)
        if elapsed < 1.:
            if not np.array_equal(orders, proposed):
                updated = None
            orders = proposed
        else:
            failures += 1
    fills, cash = settled(tape, orders, scenario == "half_depth")
    clocks = dict(manual_ready=ready, manual_start_seconds=setup, max_update_seconds=worst,
                  batch_seconds=batch, batch_holds=failures)
    return first, bids, quote, wins, clocks, orders, fills, cash
