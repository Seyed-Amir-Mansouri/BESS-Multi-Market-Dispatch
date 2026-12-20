"""Recompute both coordinated hindsight ranges, retaining checkable execution witnesses."""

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
from experiments import recovery_reference_market as book
from experiments import recovery_reference_model as model
from experiments import recovery_results as results
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_rolling as rolling


OUT = results.cohort.OUT/"reference-coord-v1"
BUDGET = dict(zip(rolling.BRANCHES, (500., 100.)))
SECONDS = 4.


def sources():
    files = [Path(m.__file__) for m in (model, book, results, rolling)]
    files += [Path(__file__), rolling.LOCK, rolling.OUT/"audit.json"]
    files += [p/"audit.json" for p in results.DESIGN]
    return {**results.verified_receipts(), **{str(p): fingerprint(p) for p in files}}


def population():
    rolling.check_lock()
    files, rows = {}, []
    for folder, branch in zip(results.DESIGN, BUDGET):
        table, audit = results.driver.read(folder)
        if audit["revised"] != (BUDGET[branch] == 100.):
            raise ValueError("Switched branch")
        rows.append(table.assign(branch=branch))
        for day, digest in audit["witnesses"].items():
            files[day, branch] = folder/f"{day}.npz", digest, "base_"
    table, _ = rolling.read(rolling.OUT)
    rows.append(table)
    later = json.loads((rolling.OUT/"audit.json").read_bytes())["outputs"]
    for day in table.date.unique():
        for branch in BUDGET:
            files[day, branch] = rolling.OUT/f"{day}.npz", later[day+".npz"], branch+"_base_"
    data = pd.concat(rows)
    base = data[data.scenario == "base"].set_index(["date", "branch"], verify_integrity=True)
    if set(base.index) != set(files) or len(base) != 508:
        raise ValueError("Missing or repeated control")
    return files, base


def tail(tape, ledger):
    return book.policy.downside(tape["da_paths"], ledger["da"], tape["signed"])


def frozen(tape, branch, files, table):
    key = tape["date"], branch
    path, digest, prefix = files[key]
    if fingerprint(path) != digest:
        raise ValueError("Changed causal witness")
    with np.load(path, allow_pickle=False) as archive:
        ledger = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
    row = table.loc[key]
    book.verify.check_day(tape, ledger, row)
    book.verify.same(row.tail_eur, tail(tape, ledger), "risk")
    _, _, known, _ = book.clocks(tape)
    for market in (book.Market.IDA2, book.Market.IDA3):
        menu = book.ida_menu(tape, market, known)
        name = market.value.lower()
        for t in np.flatnonzero(ledger[name]):
            x = ledger[name][t]
            if (t, int(x < 0)) not in menu or abs(x)*40. > menu[t, int(x < 0)].lots+1e-6:
                raise ValueError("Reachable order missing from sizing model")
        if ledger[name+"_bid"].any():
            known = pd.Timestamp(tape[name+"_known"])+book.DELAY
    if ((ledger["manual_calls"] > book.manual_caps(tape)).any()
            or np.any((ledger["delivered"] > 0) & ~book.energy_eligibility(tape))):
        raise ValueError("Observed service missing from relaxation")
    return row, ledger


def amounts(row, led):
    result = {k: float(row[k]) for k in [*results.FIELDS, "net_eur", "activated_mwh", "manual_mwh", "recovery_mwh"]}
    result.update({k+"_mwh": float(abs(led[k]).sum()) for k in ("da", "ida2", "ida3")})
    result.update(cap_up_mw_quarters=int(led["cap_win"][:, 0].sum()), cap_down_mw_quarters=int(led["cap_win"][:, 1].sum()))
    return result


def compare(tape, env, files, table):
    pool, metadata = {}, {}
    for branch, budget in BUDGET.items():
        started = perf_counter()
        pool[branch+"_frozen"] = frozen(tape, branch, files, table)
        info, solution = model.solve(env, tape, budget, SECONDS)
        if solution is not None:
            plan, bid, orders = solution
            pool[branch+"_sized"] = book.witness(tape, plan, bid, orders, budget)
            if orders.any():
                pool[branch+"_skip_ida"] = book.witness(tape, plan, bid, orders*0, budget)
        metadata[branch] = dict(info, elapsed=perf_counter()-started)
    rows, ledgers = [], {}
    for branch, budget in BUDGET.items():
        valid = [k for k, (_, led) in pool.items() if tail(tape, led) >= -budget-1e-6]
        chosen = max(valid, key=lambda k: pool[k][0].net_eur)
        row, led = pool[chosen]
        own = pool[branch+"_frozen"][0].net_eur
        info = metadata[branch].copy()
        # The tighter budget is a subset of the larger one.
        upper = min(meta["upper_eur"] for b, meta in metadata.items() if BUDGET[b] >= budget)
        if upper+.01 < row.net_eur or row.net_eur+.01 < own:
            raise ValueError(f"{tape['date']} {branch} invalid hindsight ordering")
        info["raw_upper_eur"] = info["upper_eur"]
        info["upper_eur"] = max(upper, row.net_eur)
        rows.append(dict(date=tape["date"], branch=branch, policy_eur=float(own), witness=chosen,
                         tail_eur=float(tail(tape, led)), **info, **amounts(row, led)))
        ledgers.update({branch+"_"+key: value for key, value in led.items()})
    return rows, ledgers


def run(folder, months):
    results.cohort.require_local_execution()
    files, table = population()
    stamp = sources()
    folder.mkdir(exist_ok=True, parents=True)
    if months and not set(months) <= {d[:7] for d, _ in files}:
        raise ValueError("Unknown development month")
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for segment in ("design", "rolling"):
            for day, tape in inputs.load_all(segment):
                if months and day[:7] not in months:
                    continue
                target, record = folder/f"{day}.npz", folder/f"{day}.json"
                if record.exists():
                    saved = json.loads(record.read_bytes())
                    if saved["sources"] != stamp or saved["sha256"] != fingerprint(target):
                        raise ValueError("Stale study checkpoint")
                    continue
                rows, arrays = compare(tape, env, files, table)
                buf = BytesIO()
                np.savez_compressed(buf, **arrays)
                atomic_write(target, buf.getvalue())
                write_json(record, dict(sources=stamp, sha256=fingerprint(target), rows=rows,
                                        solver=list(gp.gurobi.version())))
    if sources() != stamp:
        raise ValueError("Sources changed during replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--months", nargs="+")
    args = parser.parse_args()
    run(args.folder, args.months)
