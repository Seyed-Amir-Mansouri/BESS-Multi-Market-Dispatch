"""Price-selection hindsight on A's fixed wholesale and aFRR obligations, under C's delivery rules."""

import numpy as np
import pandas as pd

from experiments.mfrr_scheduled_replay import (
    ETA, SIGN, TRANCHE_MW, WEAR, capacity, execution, positive_ramp, recover, settle,
)


def operating_table(program):
    """Incremental chemical energy and wear from the two half ramps and the incoming plateau."""
    grid = np.arange(-TRANCHE_MW, TRANCHE_MW + 1)
    x, y = np.meshgrid(grid, grid, indexing="ij")
    x, y = np.broadcast_arrays(x[None, :, :], y[None, :, :])
    p = program[:, None, None] * 4
    old = np.roll(p, 1, axis=0)
    mid = .5 * (x + y)
    sell = (positive_ramp(old + x, old + mid) + positive_ramp(p + mid, p + y)
            + np.maximum(p + y, 0) - np.maximum(old, 0) - 2 * np.maximum(p, 0)) / 12
    net = (x + 2 * y) / 12
    delta = (sell - net) * ETA - sell / ETA
    return delta, -WEAR * sell


def closing(a, delta, spread):
    old = a.original_export[a.start:] - a.original_import[a.start:]
    program = a.program[a.start:]
    reference = a.target + np.sum(np.where(old < 0, old * ETA, old / ETA))
    new = recover(reference + delta, a.target, old, spread)
    deviation = new - program
    imbalance = np.where(deviation > 0, a.price_up[a.start:], a.price_down[a.start:]) * deviation
    wear = WEAR * (np.maximum(new, 0.).sum() - np.maximum(old, 0.).sum())
    return float(imbalance.sum() - a.imbalance - wear)


def slopes(a):
    """Minimum and maximum marginal recovery cash per incremental MWh stored.

    Each closing SOC step is a monotone, nonexpansive clamp of the starting SOC
    (also when distributing the correction). The extra chemical MWh can only
    increase net injection and is entirely exhausted by the common closing target.
    """
    rates = np.r_[a.price_up[a.start:], a.price_down[a.start:]]
    possible = np.r_[rates / ETA, (rates - WEAR) * ETA]
    return float(possible.min()), float(possible.max())


def prune(points, minimum, maximum):
    """For identical future actions, discard only paths dominated at every closing slope."""
    if len(points) < 2:
        return points
    keep = []
    best = -np.inf
    for x in sorted(points, key=lambda x: (x[0], -x[1])):
        value = x[1] + x[0] * maximum
        if value > best:
            keep.append(x)
            best = value
    best = -np.inf
    other = []
    for x in reversed(keep):
        value = x[1] + x[0] * minimum
        if value > best:
            other.append(x)
            best = value
    return other


def options(prices, volume, depth, scenario, ordinal):
    """Every possible fill after repricing the same available MW, including a noncompetitive quote."""
    caps = np.minimum(volume, TRANCHE_MW)
    if scenario == "depth":
        caps = np.minimum(caps, depth)
    elif scenario == "adverse":
        caps[prices[:, 1] < 0, 1] = 0
    elif scenario == "outages":
        caps[(ordinal + np.arange(len(prices)) // 12) % 5 == 0] = 0
    elif scenario not in ("competitive", "half"):
        raise ValueError("Unexpected execution model")
    if np.any(np.abs(prices[caps > 0]) >= 1999.):
        raise ValueError("The assumed price menu cannot span the observed price")
    return caps.astype(int), 2 if scenario == "half" else 1


def certify(awards, early, final, gate, prices, volume, depth, scenario):
    """Re-submit hindsight through the live-size logic and ex-post fill screen."""
    ordinal = gate.timeline[0].tz_convert("Europe/Madrid").date().toordinal()
    confirmed = np.zeros(2, dtype=int)
    pending = np.zeros(2, dtype=int)
    for t, decision in enumerate(gate.decisions):
        if t >= 2:
            confirmed += awards[t-2]
        board = final if pd.notna(gate.release) and gate.release < decision else early
        pending = capacity(board, t, confirmed, pending)
        quotes = np.where(awards[t] > 0, np.round(prices[t] - SIGN * 1.01, 2), SIGN * 2000.)
        accepted = execution(pending, quotes, prices[t], volume[t], depth[t], scenario, ordinal, t)
        if not np.array_equal(accepted, awards[t]):
            raise ValueError(f"{gate.label} hindsight cannot reproduce quarter {t}")


def solve(a, early, final, gate, prices, volume, depth, scenario, *, spread):
    """DP over cumulative whole-MW calls, previous call, and locked next bid sizes.

    At a gate the previous award is pending. The next size is a function of
    earlier cumulative quantities and the current submission, never its award.
    The price oracle may change the winning direction, but not that size rule.
    """
    if not gate.ready:
        return np.zeros_like(volume), 0., 0
    n = gate.recovery
    ordinal = gate.timeline[0].tz_convert("Europe/Madrid").date().toordinal()
    caps, divisor = options(prices, volume, depth, scenario, ordinal)
    charge, wear = operating_table(a.program)
    minimum, maximum = slopes(a)
    k = TRANCHE_MW
    labels = {(0, 0, 0, 0, 0): [(0., 0., b"")]}
    peak = 1
    for t in range(n):
        later = min(t + 1, n - 1)
        board = final if pd.notna(gate.release) and gate.release < gate.decisions[later] else early
        limit_up, limit_down = map(int, board.power[later])
        ru, rd = board.slack[later] * (4 * ETA) + 1e-7
        pay_up, pay_down = prices[t] * .25
        max_up, max_down = map(int, caps[t])
        updated = {}
        for (u, d, previous, offered_up, offered_down), paths in labels.items():
            next_up = min(limit_up, max(0, int(ru - u - offered_up + d * ETA**2)))
            next_down = min(limit_down, max(0, int(rd - d - offered_down + u * ETA**2)))
            choices = [(0, 0.)]
            up, down = min(max_up, offered_up) // divisor, min(max_down, offered_down) // divisor
            if up:
                choices.append((up, up * pay_up))
            if down:
                choices.append((-down, -down * pay_down))
            for step, cash in choices:
                state = (u + max(step, 0), d + max(-step, 0), step, next_up, next_down)
                change = charge[t, previous + k, step + k]
                gain = cash + wear[t, previous + k, step + k]
                suffix = bytes([step + k])
                bucket = updated.setdefault(state, [])
                for delta, value, path in paths:
                    bucket.append((delta + change, value + gain, path + suffix))
        labels = {state: prune(bucket, minimum, maximum) for state, bucket in updated.items()}
        peak = max(peak, len(labels))
    value, path = max((value + closing(a, delta, spread), path)
                      for bucket in labels.values() for delta, value, path in bucket)
    selected = np.frombuffer(path, dtype=np.uint8).astype(int) - k
    awards = np.zeros_like(volume)
    awards[:n] = np.maximum(0., selected[:, None] * SIGN)
    certify(awards, early, final, gate, prices, volume, depth, scenario)
    actual = settle(a, awards, prices, spread=spread)
    if value < -1e-6 or abs(actual["gain_eur"] - value) > 1e-5:
        raise ValueError(f"{gate.label} conditional hindsight differs from dispatch")
    return awards, float(value), peak
