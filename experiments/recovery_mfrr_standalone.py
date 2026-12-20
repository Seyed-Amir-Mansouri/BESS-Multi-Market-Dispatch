"""Conditional scheduled mFRR from an idle battery. No simultaneous aFRR or wholesale cycles."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from experiments import mfrr_scheduled_replay as market
from experiments.recovery_afrr_standalone import FEE, SHIFT, WEAR, handoff, recovery_knots
from experiments.recovery_single_call import ETA, LATE


@dataclass(frozen=True)
class Case:
    program: np.ndarray
    settlement: np.ndarray
    da: np.ndarray
    opening: float
    closing: float
    ready: bool
    power: int
    budget: np.ndarray
    active: slice

    @property
    def transfer(self):
        return float(self.program @ self.da - FEE * np.maximum(0., -self.program).sum()
                     - WEAR * np.maximum(0., self.program).sum())


def case(rows, policy, power, limit):
    gate = market.clocks(rows)
    if (policy not in ("matched", "midpoint") or not 1 <= power <= 20 or int(power) != power
            or not 0 < limit <= 40 or len(rows) - gate.recovery < LATE):
        raise ValueError("Invalid service parameters or closing window")
    opening, closing = (20., 20.) if policy == "midpoint" else (rows.opening_mwh.iat[0], rows.closing_mwh.iat[0])
    program = handoff(len(rows), opening, closing)
    # The first and last half ramps must lie entirely in idle slots.
    start = int(np.count_nonzero(program)) + 1
    # Use a fixed five-slot stand-alone close on every day. The earlier
    # control's eight-slot no-award close is a market outcome, not a feature.
    end = len(rows) - LATE - 1
    margins = np.minimum([closing, 40.-closing], [LATE*5.*ETA, LATE*5./ETA])
    budget = np.floor(np.minimum(margins, limit)/SHIFT + 1e-7).astype(int)
    if start >= end or (budget < 0).any():
        raise ValueError("Invalid mFRR horizon")
    return Case(program, rows[["imbalance_up", "imbalance_down"]].to_numpy(), rows.price_eur_mwh.to_numpy(),
                opening, closing, gate.ready, power, budget if gate.ready else np.zeros(2, dtype=int), slice(start, end))


def submit(c, desired, levels, available):
    """Offer the whole approved tranche. Price a chosen part competitively and park the rest.

    Initial availability is allocated chronologically up to each independent budget.
    Refresh the front of the ladder as earlier results become final. At T-27 the
    preceding quarter's entire order remains locked. Only t-2 and older can free MW.
    """
    shape = (len(c.program), 2)
    if (desired.shape != shape or levels.shape != shape or available.shape != shape
            or not np.isfinite(levels).all() or np.max(abs(levels)) >= 2000.
            or np.any(levels[:, 0] <= levels[:, 1]) or (desired < 0).any()
            or np.any(desired != np.floor(desired)) or (available < 0).any()
            or np.any(available != np.floor(available))):
        raise ValueError("Invalid award screen or price menu")
    offered = np.zeros(shape, dtype=int)
    wins = np.zeros_like(offered)
    remaining = c.budget.copy()
    for t in range(c.active.start, c.active.stop):
        if t >= c.active.start + 2:
            remaining -= wins[t-2]
        offered[t] = np.minimum(c.power, remaining - offered[t-1])
        wins[t] = np.minimum(np.minimum(desired[t], offered[t]), available[t])
    certify(c, offered, wins)
    return offered, wins


def certify(c, offered, wins):
    """Verify all pending volumes against the previous award cutoff, independent of price."""
    if (wins.shape != (len(c.program), 2) or offered.shape != wins.shape
            or np.any(wins < 0) or np.any(wins != np.floor(wins)) or np.any(wins > offered)
            or np.any(wins.min(axis=1) > 0) or (not c.ready and offered.any())):
        raise ValueError("Invalid price or quantity selection")
    known = np.zeros_like(wins)
    known[2:] = np.cumsum(wins[:-2], axis=0)
    expected = np.minimum(c.power, c.budget - known - np.roll(offered, 1, axis=0))
    expected[:c.active.start] = expected[c.active.stop:] = 0
    if np.any(expected < 0) or not np.array_equal(offered, expected) or (wins.sum(axis=0) > c.budget).any():
        raise ValueError("Pending awards exceed the independent energy allowance")


def causal(c, prices, caps):
    """Existing protected recovery quotes frozen before the operating day."""
    limits = market.limits(c.program, c.da, "protected")
    qualifies = ((prices - limits) * market.SIGN >= 1.-1e-8)
    return submit(c, np.full_like(caps, c.power), limits, np.where(qualifies, caps, 0))


def settle(c, wins, prices):
    """Check shoulders, within-ramp extrema, PTR adjustment and the actual cost of closing."""
    if (wins.shape != (len(c.program), 2) or np.any(wins < 0) or np.any(wins > c.power)
            or wins[:c.active.start].any() or wins[c.active.stop:].any() or np.any(wins.min(axis=1) > 0)
            or np.any(wins != np.floor(wins)) or np.any(wins.sum(axis=0) > c.budget)
            or (not c.ready and wins.any()) or not np.isfinite(prices[wins > 0]).all()):
        raise ValueError("Invalid standalone scheduled assignment")
    step = wins @ market.SIGN
    zero = np.zeros_like(step)
    buy, sell, low, high = market.shape(c.program, step, zero, zero)
    imported = np.maximum(0., -c.program) + buy
    exported = np.maximum(0., c.program) + sell
    soc = c.opening + np.cumsum(ETA*imported - exported/ETA)
    before = np.r_[c.opening, soc[:-1]]
    ptr = sell - buy - .25*step
    if (np.min(before + low) < -1e-6 or np.max(before + high) > 40.000001 or
            min(imported.min(), exported.min()) < -1e-7 or abs(ptr.sum()) > 1e-7 or
            np.max(np.abs(np.diff(step))) > 2*c.power):
        raise ValueError("Ramped delivery or PTR accounting failed")
    repair = market.recover(soc[-LATE-1], c.closing, np.zeros(LATE))
    delta = ETA*np.maximum(-repair, 0.) - np.maximum(repair, 0.)/ETA
    error = soc[-LATE-1] + np.sum(delta) - c.closing
    if abs(error) > 1e-6 or np.max(abs(repair)) > 5.000001:
        raise ValueError("Final charge failed")
    energy = (np.where(wins > 0, prices, 0.) * wins * market.SIGN / 4.).sum(axis=0)
    imbalance = np.where(repair > 0, c.settlement[-LATE:, 0], c.settlement[-LATE:, 1]) @ repair
    wear = -WEAR * (sell.sum() + np.maximum(repair, 0.).sum())
    net = energy.sum()+imbalance+wear
    # Alternative analytic check. Opposite adjacent steps cancel two
    # equal triangular MWh on physical ramps relative to square delivery.
    x, y = step[:-1], step[1:]
    z = np.where(x*y < 0, -x*y / (12.*np.maximum(1., abs(x)+abs(y))), 0.).sum()
    up, down = wins.sum(axis=0)/4.
    shift = (down-z)*ETA - (up-z)/ETA
    check = energy.sum() - WEAR*(up-z) + np.interp(shift, *recovery_knots(c.settlement))
    if abs(net-check) > 1e-5 or abs(soc[-LATE-1] - c.closing - shift) > 1e-6 or not np.isfinite(net):
        raise ValueError("Analytic ramp cash disagrees with meter")
    return dict(up_mwh=up, down_mwh=down, up_eur=energy[0], down_eur=energy[1], imbalance_eur=imbalance,
                wear_eur=wear, net_eur=net, recovery_mwh=abs(repair).sum(), transfer_eur=c.transfer,
                including_transfer_eur=net+c.transfer, ptr_mwh=abs(ptr).sum(), terminal_error_mwh=abs(error),
                stressed_eur=net-10.*(up+down+abs(repair).sum()))


@lru_cache(maxsize=256)
def indices(budget, power):
    """Index the fixed state grid for the directional price-selection problem."""
    b = np.arange(power+1)
    total = np.arange(budget+1)[:, None]
    a = total - b
    # State (a,b) has a free MW-quarters and b still reserved but
    # eventually unfilled from t-1. For a >= power, all states with
    # the same a+b have the same continuation after offering power.
    source = np.where(a >= power, a*(power+1) + b, -1)
    final = np.where(a >= 0, a*(power+1) + b, -1)
    # For 0 <= a < power the next state is (b, a-x) after x MW clear.
    ix, iy, filled = np.ogrid[:min(budget, power)+1, :power+1, :power+1]
    prior_a = iy + filled
    small = np.where((prior_a < power) & (prior_a+ix <= budget), prior_a*(power+1)+ix, -1)
    return source, final, small


def directional(budget, power, price, depth):
    """Best pre-recovery cash for each quantity, keeping the previous bid pending.

    Analyze one direction at a time. Relax simultaneous price consistency and
    account for cross-direction ramps separately when combining the two tables.
    """
    if (not 0 <= budget <= 120 or not 1 <= power <= 20 or len(price) != len(depth)
            or np.any(depth < 0) or np.any(depth != np.floor(depth)) or not np.isfinite(price).all()):
        raise ValueError("Unexpected bid or price grid")
    source, final, small = indices(budget, power)
    col = np.arange(power+1)
    val = np.full((budget+1)*(power+1)+1, -np.inf)
    val[budget*(power+1)] = 0.
    parents = np.full((len(price), budget+1, power+1), -1, dtype=np.int16)
    for t, (rate, cap) in enumerate(zip(price, depth, strict=True)):
        nxt = np.full((budget+1, power+1), -np.inf)
        if budget >= power:
            origins = source[power:]
            table = val[origins]
            winner = table.argmax(axis=1)
            rows = np.arange(len(table))
            paid = np.where(power-col <= cap, rate*(power-col), -np.inf)
            nxt[:len(rows)] = table[rows, winner, None] + paid
            parents[t, :len(rows)] = origins[rows, winner, None]
        candidates = val[small[:, :, :min(int(cap), power)+1]] + rate*col[:min(int(cap), power)+1]
        best = candidates.argmax(axis=2)
        row = np.arange(len(best))[:, None]
        gain = candidates[row, col, best]
        improve = gain > nxt[:len(best)]
        nxt[:len(best)][improve] = gain[improve]
        parents[t, :len(best)][improve] = small[row, col, best][improve]
        val[:-1] = nxt.ravel()
    available = final[::-1]
    scores = val[available]
    winners = scores.argmax(axis=1)
    ends = available[np.arange(budget+1), winners]
    return scores.max(axis=1), ends, parents


def trace(table, amount):
    values, ends, parents = table
    if not np.isfinite(values[amount]):
        raise ValueError("Unavailable total requested")
    after = int(ends[amount])
    size = parents.shape[2]
    selected = np.zeros(len(parents), dtype=int)
    for t in reversed(range(len(parents))):
        previous = int(parents[t].ravel()[after])
        if previous < 0:
            raise ValueError("No previous bid state")
        selected[t] = min(size-1, previous//size) - after % size
        after = previous
    if selected.sum() != amount or np.any(selected < 0):
        raise ValueError("Invalid reconstructed award path")
    return selected



def potential(c, prices, caps):
    """Bound the net price oracle and provide an executable witness within this fill model."""
    rates = np.where(caps > 0, prices, 0.)
    if (np.max(abs(rates)) >= 1998. or not np.isfinite(rates).all() or
            np.any((caps > 0).all(axis=1) & (rates[:, 0] != rates[:, 1]))):
        raise ValueError("Unexpected scheduled price or crossing")
    offered, wins = causal(c, prices, caps)
    baseline = settle(c, wins, prices)
    record = (offered, wins, baseline)
    if not c.budget.any():
        return record, record, 0., 0.
    profit = (rates * market.SIGN - np.array([WEAR, 0.])) / 4.
    tables = [directional(int(c.budget[j]), c.power, profit[c.active, j], caps[c.active, j]) for j in (0, 1)]
    up, down = [np.arange(len(table[0])) for table in tables]
    x, y = up[:, None], down[None, :]
    # Without ramp cancellation, the two independent price choices give
    # an upper bound at fixed gross volumes. Each reversal cancels
    # z=ab/[12(a+b)] <= (a+b)/48 MWh. Each interval touches at most two.
    knots, curve = recovery_knots(c.settlement)
    shift = y*SHIFT[1]-x*SHIFT[0]
    value = tables[0][0][:, None] + tables[1][0][None, :] + np.interp(shift, knots, curve)
    maximum = max(0., WEAR + (1./ETA - ETA)*np.max(np.diff(curve)/np.diff(knots)))
    z = np.minimum((x+y)/24., np.minimum(x, y)/6.)
    bound = float(np.max(value + maximum*z))
    choices = [(0, 0), (0, np.argmax(value[0])), (np.argmax(value[:, 0]), 0),
               np.unravel_index(value.argmax(), value.shape)]
    best = record
    for i, j in dict.fromkeys(choices):
        plan = np.zeros_like(caps)
        plan[c.active, 0] = trace(tables[0], i)
        plan[c.active, 1] = trace(tables[1], j)
        conflict = (plan > 0).all(axis=1)
        if conflict.any():
            marginal = np.interp(shift[i, j]+.01, knots, curve) - np.interp(shift[i, j]-.01, knots, curve)
            weaker = np.argmin(plan[conflict] * (profit[conflict] - marginal/.02 * SHIFT*market.SIGN), axis=1)
            plan[np.flatnonzero(conflict), weaker] = 0
        # The rest of the approved MW receive a separate uncompetitive
        # level. Price selection is clairvoyant only in this reference.
        quotes = np.where(plan > 0, np.round(rates - market.SIGN*1.01, 2), market.SIGN*1999.)
        accepted = np.where((prices - quotes)*market.SIGN >= 1.-1e-8, caps, 0)
        submitted, actual = submit(c, plan, quotes, accepted)
        if (not conflict.any() and not np.array_equal(plan, actual)) or np.any(actual > caps):
            raise ValueError("Hindsight instructions failed price or gate replay")
        net = settle(c, actual, prices)
        if net["net_eur"] > best[2]["net_eur"]:
            best = submitted, actual, net
    if bound < best[2]["net_eur"] - 1e-5:
        raise ValueError("Conditional mFRR witness exceeded relaxation")
    screen = np.sum(np.max(np.maximum(0., rates[c.active]*market.SIGN)*np.minimum(c.power, caps[c.active]), axis=1))/4.
    return record, best, max(bound, best[2]["net_eur"]), float(screen)
