"""Reprice the matched development cohort. Save and validate one day at a time."""

import argparse
import gzip
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import make_solver
from bess_optimizer.omie import atomic_write
from experiments.balancing_case_report import OUTPUT as CASES
from experiments.balancing_control_trace import PARENT, ROOT, cohort, prepare, require_local_execution
from experiments.balancing_reference import portfolio, reference_days
from experiments.mfrr_positions import checked
from experiments.mfrr_scheduled_replay import inputs, tape
from experiments.phase2_comparison import ledgers
from experiments.phase2_policy import outcomes
from experiments.phase2_study import evidence


OUTPUT = ROOT / "portfolio-reference-v1"
BUDGET = 2.5


def manifest():
    sources = [Path(__file__), CASES / "audit.json", PARENT / "expanded-hindsight.csv",
               *[Path("experiments") / f"{name}.py" for name in (
                   "balancing_reference", "balancing_control_trace", "phase2_policy", "mfrr_scheduled_replay",
                   "mfrr_scheduled_hindsight", "afrr_capacity_book_replay")],
               *[Path("bess_optimizer") / f"{name}.py" for name in (
                   "five_market_benchmark", "overnight_hindsight", "dispatch", "reserve_commitment",
                   "afrr_capacity_hindsight", "reserve_activation")],
               *[ROOT / name / "audit.json" for name in ("phase2-entry-v3", "mfrr-replay-v2", "flexibility-v3")]]
    return {str(path): fingerprint(path) for path in sources}


def comparisons():
    receipt = json.loads((CASES / "audit.json").read_bytes())
    for name, value in receipt["inputs"].items():
        if fingerprint(Path(name)) != value:
            raise ValueError(f"{name} changed after comparison")
    cases = checked(CASES / "daily.csv", receipt["outputs"])
    labels = sorted(cases.date.unique())
    known = cohort().index.get_level_values("date")
    if (len(labels) != 254 or not set(labels) <= set(known)
            or len(cases) != 2540 or cases.strategy.nunique() != 10 or cases.duplicated(["strategy", "date"]).any()):
        raise ValueError("Incomplete or reserved dates in case comparison")
    original = pd.read_csv(PARENT / "expanded-hindsight.csv")
    archived = original.loc[~original.export_first].set_index("date").loc[labels]
    if not archived.index.is_unique:
        raise ValueError("Duplicate reference")
    return cases, archived


def check_day(folder, sources):
    receipt = json.loads((folder / "audit.json").read_bytes())
    if (receipt["inputs"] != sources or receipt["date"] != folder.name or receipt["budget"] != BUDGET
            or fingerprint(folder / "traces.csv.gz") != receipt["traces_sha256"]):
        raise ValueError(f"{folder.name} changed reference or dispatch")
    return receipt


def evaluate(context, rows, book, access, timely, solver):
    if (not rows.delivery_utc.equals(book.delivery_utc)
            or len(rows) not in (92, 96, 100) or not rows.delivery_utc.is_unique):
        raise ValueError("Mismatched quarter grid")
    market = tape(rows)
    records = outcomes(book)
    days = reference_days(context)
    paths, traces = {}, []
    for redispatch in (False, True):
        for reserved in (False, True):
            if reserved and (not access or (redispatch and not timely)):
                continue
            name = ("phase2" if redispatch else "base") + ("_reserve" if reserved else "_ordinary")
            start = perf_counter()
            entry, trace = portfolio(days[int(reserved)], context, records if redispatch else None, rows, market, solver)
            if trace is not None:
                traces.append(trace.assign(branch=name))
            paths[name] = dict(entry, seconds=perf_counter() - start)
    if not traces:
        raise RuntimeError("Reference did not produce any dispatch")
    return paths, pd.concat(traces, ignore_index=True)


def run(output, months):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    _, archived = comparisons()
    sources = manifest()
    labels = [day for day in archived.index if not months or day[:7] in months]
    if not labels or (months and set(months) != {day[:7] for day in labels}):
        raise ValueError("Requested months must belong to development")
    remaining = []
    for label in labels:
        folder = output / label
        if (folder / "audit.json").is_file():
            check_day(folder, sources)
        else:
            remaining.append(label)
    if not remaining:
        return
    start = perf_counter()
    private, public, _, _ = ledgers()
    data = inputs()
    frame, windows = evidence()
    solver = make_solver("gurobi")
    solver[1].options["TimeLimit"] = BUDGET
    for i, (label, context) in enumerate(prepare(remaining), 1):
        tick = perf_counter()
        rows = data.loc[data.date.eq(label)].reset_index(drop=True)
        book = frame.loc[frame.date.eq(label)].reset_index(drop=True)
        access = bool(archived.at[label, "capacity_access"])
        timely = bool(windows.at[label, "reserve_ready"])
        if (private.at[label, "reserve_ready"] != timely
                or public.at[label, "reserve_ready"] != timely
                or not private.at[label, "submit"] or tape(rows)[-1]):
            raise ValueError("Reference cannot resolve this delivery day")
        paths, traces = evaluate(context, rows, book, access, timely, solver)
        folder = output / label
        folder.mkdir(parents=True, exist_ok=True)
        trace = folder / "traces.csv.gz"
        atomic_write(trace, gzip.compress(traces.to_csv(index=False).encode(), mtime=0))
        report = dict(date=label, inputs=sources, budget=BUDGET, traces_sha256=fingerprint(trace), paths=paths,
                      access=access, timely=timely, public=bool(public.at[label, "submit"]),
                      seconds=perf_counter() - tick)
        write_json(folder / "audit.json", report)
        if i % 10 == 0 or i == len(remaining):
            print(f"{label} {i}/{len(remaining)} in {perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output, args.months)
