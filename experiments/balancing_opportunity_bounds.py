"""Position-independent upper bounds on incremental scheduled mFRR, never forecast earnings."""

from functools import lru_cache

import numpy as np
import pandas as pd

from experiments.mfrr_scheduled_replay import ETA, RISK_MWH, TRANCHE_MW, WEAR, clocks, tape


@lru_cache(maxsize=1)
def transitions():
    """Relax pending exposure by immediately confirming the preceding award.

    At each new upward award the cumulative up MW-quarters cannot exceed
    4*eta*budget + eta**2 * cumulative down. Between awards the right side
    can only increase. The symmetric inequality then bounds both counters.
    """
    budget = 4 * ETA * RISK_MWH + 1e-7
    maximum = int(budget / (1 - ETA**2))
    valid = [(u, d) for u in range(maximum + 1) for d in range(maximum + 1)
             if max(u, d) <= budget + ETA**2 * min(u, d)]
    index = {x: j for j, x in enumerate(valid)}
    if valid[0] != (0, 0):
        raise ValueError("Missing origin")
    edges = {}
    for step in range(1, TRANCHE_MW + 1):
        for side in (0, 1):
            delta = step if not side else 0
            pairs = [(index[u - delta, d - (step - delta)], j) for j, (u, d) in enumerate(valid)
                     if (u - delta, d - (step - delta)) in index]
            source, dest = np.asarray(pairs).T
            # At T-27 the previous award is pending. No credit for its
            # opposing volume, even though we allow perfect size selection.
            max_credit = np.array([int((budget + ETA**2 * valid[j][1-side] - valid[j][side]) / ETA**2)
                                   for j in dest])
            edges[side, step] = source, dest, np.clip(max_credit, 0, TRANCHE_MW)
    return len(valid), edges


def relaxed_gain(rates, caps, recovery, low, high, *, pending=False):
    """Bound mFRR cash, metered wear change and closing settlement jointly.

    Ramps have nonnegative weights integrating to 1/4 hour per MW. Even on
    overlapping ramps the marginal effect on export is between zero and the
    signed change in injection. For each endpoint of the recovery slope interval,
    credit the better of these two operating modes separately for every MW.
    """
    if (rates.shape != caps.shape or rates.ndim != 2 or rates.shape[1] != 2 or not 2 <= recovery <= len(caps)
            or not np.isfinite(rates[caps > 0]).all() or not np.isfinite([low, high]).all() or low > high
            or np.any((caps > TRANCHE_MW) | (caps < 0) | (caps != np.floor(caps)))):
        raise ValueError("Invalid price or maximum award")
    count, edges = transitions()
    table = np.full((count, 2), -np.inf)
    table[0] = 0.
    if pending:
        # Index k + signed award MW. Keep same-direction and smaller
        # opposite awards, via prefix maxima when considering a new call.
        k = TRANCHE_MW
        previous = np.full((2 * k + 1, count, 2), -np.inf)
        previous[k, 0] = 0.
    slopes = np.array([low, high])
    # Zero first step and no ramp into the closing window.
    for t in range(1, recovery - 1):
        if pending:
            next_table = np.full_like(previous, -np.inf)
            next_table[k] = previous.max(axis=0)
        else:
            updated = table.copy()
        for side, sign in ((0, 1), (1, -1)):
            if caps[t, side] == 0:
                continue
            unit = .25 * np.maximum(sign * (rates[t, side] - slopes * ETA),
                                    sign * (rates[t, side] - WEAR - slopes / ETA))
            if pending:
                # Upward bids admit previous steps >= -limit, downward <= limit.
                best = np.maximum.accumulate(previous[::-sign], axis=0)[k:]
            for step in range(1, int(caps[t, side]) + 1):
                source, dest, limit = edges[side, step]
                if pending:
                    next_table[k + sign * step, dest] = best[limit, source] + unit * step
                else:
                    updated[dest] = np.maximum(updated[dest], table[source] + unit * step)
        if pending:
            previous = next_table
        else:
            table = updated
    return float(previous.max() if pending else table.max())


def opportunity(rows):
    """Compute separate ceilings for the eight-quarter and five-quarter recovery windows."""
    rates, volume, depth, missing = tape(rows)
    if missing:
        raise ValueError("Unresolved scheduled pricing")
    gate = clocks(rows.assign(ida2_submitted=False, ida3_submitted=False))
    result = {"possible": gate.ready}
    for key, late in (("ordinary", 8), ("reserve", 5)):
        prices = np.r_[rows.imbalance_up.to_numpy()[-late:], rows.imbalance_down.to_numpy()[-late:]]
        slopes = np.r_[prices / ETA, (prices - WEAR) * ETA]
        for kind, raw in (("gross_depth", volume), ("residual", np.minimum(volume, depth))):
            result[f"{key}_{kind}"] = relaxed_gain(rates, np.minimum(raw, TRANCHE_MW),
                                                  len(rows) - late, slopes.min(), slopes.max())
        result[f"{key}_pending"] = relaxed_gain(rates, np.minimum(np.minimum(volume, depth), TRANCHE_MW),
                                                len(rows) - late, slopes.min(), slopes.max(), pending=True)
    return result


def opportunities(data, labels):
    results = []
    for label, rows in data.loc[data.date.isin(labels)].groupby("date"):
        result = opportunity(rows)
        if any(result[f"{b}_gross_depth"] + 1e-6 < result[f"{b}_residual"]
               or result[f"{b}_residual"] + 1e-6 < result[f"{b}_pending"] for b in ("ordinary", "reserve")):
            raise ValueError("Reducing available delivery cannot raise the ceiling")
        results.append(dict(date=label, **result))
    frame = pd.DataFrame(results).set_index("date")
    if list(frame.index) != list(labels):
        raise ValueError("Unmatched opportunity dates")
    return frame


def save():
    from pathlib import Path
    from time import perf_counter

    from bess_optimizer.auction_holdout import fingerprint
    from bess_optimizer.auction_validation import write_json
    from bess_optimizer.omie import atomic_write
    from experiments.balancing_reference_run import ROOT, comparisons, inputs, manifest, require_local_execution
    from experiments.mfrr_positions import checked
    from experiments.phase2_entry import OUTPUT as ENTRY
    import json

    require_local_execution()
    start = perf_counter()
    _, archived = comparisons()
    book = json.loads((ENTRY / "audit.json").read_bytes())
    reductions = checked(ENTRY / "reductions.csv", book["outputs"])
    spreads = reductions.loc[reductions.checked].groupby("date")[["program_best_eur", "program_fifteen_eur"]].sum()
    data = opportunities(inputs(), archived.index)
    data = data.join(spreads).fillna(0.)
    folder = ROOT / "portfolio-ceilings-v1"
    folder.mkdir(parents=True, exist_ok=True)
    daily = folder / "daily.csv"
    atomic_write(daily, data.to_csv().encode())
    sources = {**manifest(), str(Path(__file__)): fingerprint(Path(__file__))}
    write_json(folder / "audit.json", {"inputs": sources, "outputs": {"daily.csv": fingerprint(daily)},
                                       "seconds": perf_counter() - start})


if __name__ == "__main__":
    save()
