"""Run the proposed decision logic on design days, retaining the complete intervention ledger."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as replay
from experiments import recovery_cohort as cohort


OUT = cohort.OUT / "coord-original-v2"


def sources(segment):
    paths = [Path(p.__file__) for p in (inputs, policy, replay, replay.repair, replay.manual)]
    paths.extend([Path(__file__), inputs.ROOT/segment/"audit.json", cohort.PROTOCOL])
    paths.extend(Path(f"bess_optimizer/{p}.py") for p in ("ida1", "afrr_energy", "afrr_public", "market", "dispatch"))
    return {str(p): fingerprint(p) for p in paths}


def run(folder, *, revised=False):
    cohort.require_local_execution()
    started = perf_counter()
    if folder.exists():
        raise FileExistsError("Use a new report directory")
    folder.mkdir(parents=True)
    records, hashes = [], {}
    locked = sources("design")
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, (day, tape) in enumerate(inputs.load_all("design"), 1):
            plan = replay.day_ahead(tape, env, revised=revised)
            data = {}
            for case in replay.TESTS:
                row, ledger = replay.replay(tape, plan, case, revised=revised)
                data.update({case+"_"+k: v for k, v in ledger.items()})
                records.append(row)
            target = folder/f"{day}.npz"
            buffer = BytesIO()
            np.savez_compressed(buffer, **data)
            atomic_write(target, buffer.getvalue())
            hashes[day] = fingerprint(target)
            if i % 40 == 0:
                print(f"{i} design days simulated", flush=True)
    if locked != sources("design") or sorted(hashes) != inputs.labels("design"):
        raise ValueError("Changed inputs or incomplete trial")
    table = pd.DataFrame(records)
    table.to_csv(folder/"daily.csv", index=False)
    write_json(folder/"audit.json", dict(sources=locked, daily=fingerprint(folder/"daily.csv"), witnesses=hashes,
                                         revised=revised, segment="design",
                                         seconds=perf_counter()-started, solver=list(gp.gurobi.version())))


def read(folder):
    audit = json.loads((folder/"audit.json").read_bytes())
    if (audit["sources"] != sources("design") or audit["daily"] != fingerprint(folder/"daily.csv")
            or sorted(audit["witnesses"]) != inputs.labels("design")):
        raise ValueError("Incorrect trial receipts")
    table = pd.read_csv(folder/"daily.csv")
    if (len(table) != 145*len(replay.TESTS) or table.duplicated(["date", "scenario"]).any()
            or set(table.scenario) != set(replay.TESTS) or sorted(table.date.unique()) != inputs.labels("design")):
        raise ValueError("Incomplete or duplicated design results")
    return table, audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--revised", action="store_true")
    args = parser.parse_args()
    run(args.output, revised=args.revised)
