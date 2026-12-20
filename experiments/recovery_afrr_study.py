"""Run independent, restartable reserve-only hindsight on registered development dates."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments import recovery_afrr_standalone as standalone
from experiments import recovery_capacity_books as books
from experiments import recovery_cohort as cohort


OUT = cohort.OUT / "afrr-standalone-v1"
OBJECTIVES = ("gross", "net")


def sources():
    files = [Path(__file__), Path(standalone.__file__), books.OUTPUT / "audit.json",
             Path("experiments/recovery_single_call.py"),
             *(Path(f"bess_optimizer/{name}.py") for name in
               ("reserve_activation", "dispatch", "afrr_energy", "settlement"))]
    return {str(path): fingerprint(path) for path in files}


def run_day(rows, book, env, seconds):
    record = []
    awards = []
    for policy in standalone.POLICIES:
        day = standalone.prepare(rows, book, policy)
        marks = standalone.screens(day)
        for guard in standalone.GUARDS:
            solved = standalone.solve(day, guard, env, seconds)
            for objective in OBJECTIVES:
                offered, metrics = solved[objective]
                record.append(dict(date=day.label, policy=policy, guard=guard, objective=objective,
                                   eligible=bool(day.eligible), **marks, **metrics))
                awards.append(offered)
    return record, np.stack(awards).astype(np.int8)


def run(output, months, seconds):
    cohort.require_local_execution()
    inputs = sources()
    rows, _ = cohort.inputs()
    archive = books.load()
    available = {label[:7] for label in archive}
    if not set(months) <= available:
        raise ValueError("Unregistered month")
    output.mkdir(parents=True, exist_ok=True)
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for label, group in rows.groupby("date"):
            if months and label[:7] not in months:
                continue
            receipt = output / f"{label}.json"
            target = output / f"{label}.npz"
            if receipt.exists():
                old = json.loads(receipt.read_bytes())
                if (old["sources"] != inputs or old["budget"] != seconds
                        or old["sha256"] != fingerprint(target) or old["date"] != label):
                    raise ValueError("Incompatible checkpoint. Use a fresh directory.")
                continue
            start = perf_counter()
            results, awards = run_day(group, archive[label], env, seconds)
            buffer = BytesIO()
            np.savez_compressed(buffer, awards=awards)
            atomic_write(target, buffer.getvalue())
            write_json(receipt, dict(sources=inputs, date=label, budget=seconds, sha256=fingerprint(target),
                                     results=results, seconds=perf_counter()-start, solver=list(gp.gurobi.version())))
            if label.endswith(("-10", "-20", "-28")):
                print(f"{label} finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--months", nargs="+", default=[])
    parser.add_argument("--seconds", type=float, default=1.)
    args = parser.parse_args()
    run(args.output, args.months, args.seconds)
