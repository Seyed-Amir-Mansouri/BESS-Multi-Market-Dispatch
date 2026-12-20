"""Attribute capacity cash on fixed C day-ahead positions, before any policy selection."""

import argparse
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.market import afrr_capacity_times
from experiments import multistage_archive as evidence
from experiments import recovery_coord_plan as policy
from experiments.recovery_coord_replay import auction


def control_bids(frame):
    return frame[["bid_up_mw", "bid_down_mw"]].to_numpy(dtype=int)


def allocate(plan, endpoints, scores, upper):
    """Greedy integer projection in descending score, protecting all directional prefixes."""
    shape = (policy.N, 2)
    if (upper.shape != shape or scores.shape != shape or not np.isfinite(scores).all()
            or not np.isfinite(upper).all() or upper.min() < 0 or upper.max() > policy.LIMIT
            or not np.array_equal(upper, np.round(upper))):
        raise ValueError("Invalid capacity projection")
    slack = policy.margin(plan, endpoints)
    bound = np.minimum(policy.power_room(plan), upper)
    result = np.zeros(shape, dtype=int)
    for k in np.argsort(-scores[:policy.STOP].ravel(), kind="stable"):
        t, j = divmod(int(k), 2)
        if scores[t, j] <= 0.:
            break
        if bound[t, j] < 1.-policy.TOL:
            continue
        mw = min(bound[t, j], policy.LIMIT-result[t].sum(), slack[t:, j].min()/policy.STRESS)
        result[t, j] = max(0, int(np.floor(mw+policy.TOL)))
        slack[t:, j] -= policy.STRESS*result[t, j]
    policy.free(plan, endpoints, result)
    return result


def compare(tape, frame):
    day = date.fromisoformat(tape["date"])
    stamp = pd.Timestamp(tape["da_known"])
    if pd.isna(stamp) or stamp >= afrr_capacity_times(day)[0]:
        if control_bids(frame).any():
            raise ValueError("Dependent control bid before confirmation")
        return []
    position = frame.da_mwh.to_numpy()
    forecast = tape["cap_forecast"]
    bids = control_bids(frame)
    trial, quotes = policy.capacity(position, tape["endpoints"], forecast, tape["duty"], tape["da_price"])
    restricted = allocate(position, tape["endpoints"], forecast[:, :, 4], bids)
    result = []
    for case, qty in (("C", bids), ("C at common quote", bids), ("projected C", restricted),
                      ("trial", trial)):
        if case == "C":
            awards = frame[["award_up_mw", "award_down_mw"]].to_numpy()
            paid = frame[["capacity_up_eur", "capacity_down_eur"]].to_numpy()
        else:
            awards, paid = auction(tape, qty, quotes)
        for j, side in enumerate(("up", "down")):
            result.append(dict(date=tape["date"], case=case, side=side,
                               offered_mw_quarters=qty[:, j].sum(), awarded_mw_quarters=awards[:, j].sum(),
                               eur=paid[:, j].sum(), slots=np.count_nonzero(qty[:, j]),
                               changed=bool((qty[:, j] != bids[:, j]).any())))
    return result


def audit(root):
    rules, days, receipts = evidence.checked_study(root)
    base, _ = evidence.controls(root, rules, days)
    trace = evidence.control_trace(root, base, days)
    rows = []
    for label, period in days.items():
        if period == "design":
            rows.extend(compare(evidence.tape(root, receipts, period, label), trace[label]))
    data = pd.DataFrame(rows)
    print(data.groupby(["case", "side"], sort=False)[["offered_mw_quarters", "awarded_mw_quarters",
                                                     "eur", "slots", "changed"]].sum().round(2).to_string())
    print("C dates affected by projection:",
          data[(data.case == "projected C") & data.changed].date.nunique(), "of", data.date.nunique())
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--daily", type=Path)
    args = parser.parse_args()
    table = audit(args.archive.resolve())
    if args.daily:
        table.to_csv(args.daily, index=False, mode="x")
