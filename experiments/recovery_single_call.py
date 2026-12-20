"""Isolate single-call reserve bottlenecks before any capacity awards or IDA trades."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments import recovery_cohort as cohort


ETA = .95
EPS = 1e-7
LATE = 5
LAG = 5  # first hypothetical adjustment one hour after the signal quarter ends
OUTPUT = cohort.OUT / "single-call-v1"
SCREENS = ("power", "mode", "fixed_path", "original", "late_buffered", "late", "earlier", "earlier_switch")


def change(flow):
    """Signed AC injection in MWh to change in stored MWh."""
    return np.maximum(-flow, 0.) * ETA - np.maximum(flow, 0.) / ETA


def screen(program, opening, target, sign):
    """Largest whole MW for each isolated quarter, never a simultaneously offerable strip.

    The stored-energy deficit (up) or excess (down) persists until repaired.
    Only the final window is adjustable in 'late'. 'earlier' also tests
    hypothetical confirmed 5 MW adjustments, with a five-quarter offset.
    These are physical screens, without an assumption of real liquidity.
    """
    program = np.asarray(program, dtype=float)
    n = len(program)
    start = n - LATE
    if (program.ndim != 1 or start < 1 or sign not in (-1, 1)
            or not np.isfinite(np.r_[program, opening, target]).all()
            or min(opening, target) < -EPS or max(opening, target) > 40. + EPS
            or np.abs(program).max() > 5. + EPS):
        raise ValueError("Invalid 20 MW / 40 MWh probe")
    soc = opening + change(program).cumsum()
    if soc.min() < -EPS or soc.max() > 40 + EPS or abs(soc[-1] - target) > 1e-6:
        raise ValueError("Expected DA schedule to be feasible on its own and close at target")
    p = program[:start, None]
    mw = np.arange(1, 21)[None, :]
    after = p + sign * .25 * mw
    power = np.abs(after) <= 5. + EPS
    mode = power & ((sign * p >= -1e-8) | (sign * after <= EPS))
    required = sign * (change(p) - change(after))
    margin = np.maximum(0., soc if sign == 1 else 40. - soc)
    # Exact reachable interval at entry to the last five quarters.
    capacity = 5. * LATE * (ETA if sign == 1 else 1. / ETA)
    at_entry = sign * (soc[start - 1] - target) + capacity
    margin[start - 1] = min(margin[start - 1], at_entry)
    late_limit = np.minimum.accumulate(margin[:start][::-1])[::-1]
    fixed_limit = np.minimum.accumulate(margin[::-1])[::-1][:start]
    # At most 5 MW of correction relative to the contracted position, with
    # nameplate and efficiency respected even when crossing zero.
    revised = np.clip(program - sign * 1.25, -5., 5.)
    correction = sign * (change(revised) - change(program))
    suffix = margin[:start].copy()
    for t in range(start - 2, -1, -1):
        suffix[t] = min(suffix[t], suffix[t+1] + correction[t+1])
    earlier_limit = np.zeros(start)
    for t in range(start):
        first = min(t + LAG, start)
        earlier_limit[t] = min(margin[t:first].min(), suffix[first - 1])
    budget = required <= 2. + EPS
    frozen = mode & (required <= fixed_limit[:, None] + EPS)
    late = mode & (required <= late_limit[:, None] + EPS)
    earlier = required <= earlier_limit[:, None] + EPS
    choices = (power, mode, frozen, frozen & budget, late & budget, late, earlier & mode, earlier & power)
    return {key: np.max(np.where(ok, mw, 0), axis=1) for key, ok in zip(SCREENS, choices, strict=True)}


def simulate(program, opening, target, t, sign, mw, earliest):
    """Independently replay a full call, then restore its deviation as soon as allowed.

    A smaller call leaves a smaller same-direction deviation. With fixed
    charge/discharge modes it is bounded by the nominal and full trajectories.
    """
    n = len(program)
    original, actual = opening, opening
    for i, qty in enumerate(program):
        original += -qty * (ETA if qty < 0 else 1. / ETA)
        meter = qty + (sign * mw / 4 if i == t else 0.)
        if i >= earliest or i >= n - LATE:
            desired = actual - original
            meter = desired * (ETA if desired >= 0 else 1. / ETA)
            if i < n - LATE:
                meter = min(qty + 1.25, max(qty - 1.25, meter))
            meter = min(5., max(-5., meter))
        if abs(meter) > 5. + EPS:
            return False
        actual += -meter * (ETA if meter < 0 else 1. / ETA)
        if not -EPS <= actual <= 40. + EPS:
            return False
    return abs(actual - target) <= 1e-6


def probes(rows):
    if (rows.status.nunique() != 1 or rows.opening_mwh.nunique() != 1 or rows.closing_mwh.nunique() != 1
            or rows.status.iat[0] not in ("position unconfirmed", "awarded", "no award")):
        raise ValueError("Unexpected control status or charge handoff")
    eligible = rows.status.iat[0] != "position unconfirmed"
    plan = rows.da_mwh.to_numpy()
    a, b = rows.opening_mwh.iat[0], rows.closing_mwh.iat[0]
    start = len(rows) - LATE
    output = []
    for side, sign in (("up", 1), ("down", -1)):
        result = screen(plan, a, b, sign)
        actual = rows[f"bid_{side}_mw"].to_numpy()
        if (np.any(actual[:start] > result["original"] + EPS) or np.any(actual[start:] > EPS)
                or (not eligible and actual.any())):
            raise ValueError("The diagnostic excluded a control bid")
        for t in range(start):
            for variant, offset in (("late", start), ("earlier", t + LAG)):
                cap = result[variant][t]
                if not simulate(plan, a, b, t, sign, int(cap), offset):
                    raise ValueError("Maximum physical call failed forward replay")
                if cap < result["mode"][t] and simulate(plan, a, b, t, sign, int(cap + 1), offset):
                    raise ValueError("Physical bound excluded a feasible larger call")
        output.append(pd.DataFrame(dict(date=rows.date.iat[0], delivery_utc=rows.delivery_utc.iloc[:start].to_numpy(),
                                        eligible=eligible, empty_close=b < 1e-6, side=side,
                                        offered=actual[:start], assigned=rows[f"award_{side}_mw"].to_numpy()[:start],
                                        **result)))
    return pd.concat(output, ignore_index=True)


def summarize(table):
    results = []
    for (eligible, side, empty), group in table.groupby(["eligible", "side", "empty_close"]):
        for size in (1, 5, 8, 10, 20):
            for key in (*SCREENS, "offered", "assigned"):
                passes = group[key].ge(size)
                results.append(dict(eligible=eligible, side=side, empty_close=empty, mw=size, screen=key,
                                    days=group.date.nunique(), quarters=len(group),
                                    active_days=group.loc[passes, "date"].nunique(), available=int(passes.sum())))
    return pd.DataFrame(results)


def run(output, recheck):
    cohort.require_local_execution()
    start = perf_counter()
    days = cohort.check_replay(recheck)
    data, _ = cohort.inputs()
    cohort.independent_meter(data)
    marks = cohort.market_marks(data)
    table = pd.concat([probes(rows) for _, rows in data.groupby("date")], ignore_index=True)
    daily = summarize(table)
    output.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, frame in (("probes.csv", table), ("summary.csv", daily)):
        target = output / name
        atomic_write(target, frame.to_csv(index=False).encode())
        digests[name] = fingerprint(target)
    sources = [cohort.PROTOCOL, Path(__file__), Path(cohort.__file__), recheck / "audit.json"]
    write_json(output / "audit.json", dict(inputs={str(p): fingerprint(p) for p in sources}, outputs=digests,
                                           days=days, quarters=len(data), markets=marks, seconds=perf_counter() - start))
    print(daily.loc[daily.eligible & daily.mw.eq(1)].groupby(["side", "screen"]).available.sum().unstack().to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recheck", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output, args.recheck)
