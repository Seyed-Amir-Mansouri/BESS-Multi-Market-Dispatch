"""Replay the flexible wholesale schedule through the same Phase 2 execution assumptions."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import prepare, require_local_execution, ROOT
from experiments.balancing_wholesale import OUTPUT as PLANS, common_dates, load as read_plan, sources as plan_sources
from experiments.phase2_portfolio import reschedule
from experiments.phase2_study import ENTRY, load, paths, sources as policy_sources


OUTPUT = ROOT / "flexible-dispatch-v1"


def sources():
    return {**plan_sources(), **policy_sources(), str(Path(__file__)): fingerprint(Path(__file__))}


def update(base, wholesale):
    if (not base.delivery_utc.equals(wholesale.delivery_utc)
            or not np.allclose(base.cash_DA, base.price_eur_mwh * base.da_mwh, atol=1e-6, rtol=0.)):
        raise ValueError("Original wholesale calendar or tariff changed")
    return base.assign(da_mwh=wholesale.da_mwh, da_soc_mwh=wholesale.da_soc_mwh,
                       cash_DA=wholesale.da_mwh * base.price_eur_mwh)


def settle_date(rows, clock, context, folder, refs):
    start = perf_counter()
    orders, alternatives = paths(rows, clock)
    label = rows.date.iat[0]
    receipt = dict(date=label, inputs=refs, outputs={}, seconds={}, reserve_ready=bool(clock.reserve_ready))
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, table):
        file = folder / f"{name}.csv.gz"
        table.to_csv(file, index=False, compression={"method": "gzip", "compresslevel": 2, "mtime": 1})
        receipt["outputs"][file.name] = fingerprint(file)

    save("orders", orders)
    # First re-clear the wholesale-only counterfactual, with the original
    # confirmation rule. Do this even if no Phase 2 bid can be submitted.
    branches = [(np.zeros(len(rows)), 0), *alternatives.items()]
    for changes, index in branches:
        tick = perf_counter()
        issue = clock.pdvp_utc if index else clock.pdbf_issue_utc
        traces = reschedule(rows, np.asarray(changes), pd.Timestamp(issue),
                            clock.reserve_ready if index else True, context)
        receipt["seconds"][str(index)] = perf_counter() - tick
        save(index, pd.concat(traces, ignore_index=True))
    receipt["runtime"] = perf_counter() - start
    (folder / "audit.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return receipt


def day_sources(refs, plans, label):
    path = plans / (label + ".json")
    return {**refs, str(path): fingerprint(path)}


def run(plans, output, months):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    start = perf_counter()
    refs, prices = sources(), plan_sources()
    frame, dates = common_dates()
    windows = pd.read_csv(ENTRY / "timing.csv")
    windows = windows.loc[windows.lag_minutes.eq(5) & windows.access.eq("private")].set_index("date")
    selected = [k for k in dates if not months or k[:7] in months]
    if not selected or (months and set(months) != {k[:7] for k in selected}):
        raise ValueError("Invalid flexible comparison dates")
    remaining = {}
    for label in selected:
        wholesale, _ = read_plan(plans, label, prices)
        base = frame.loc[frame.date.eq(label)].reset_index(drop=True)
        if np.max(np.abs(base.da_mwh - wholesale.da_mwh)) <= 1e-7:
            # The entire downstream response is already available in case E.
            continue
        if (output / label / "audit.json").exists():
            load(output / label, day_sources(refs, plans, label))
        else:
            remaining[label] = update(base, wholesale)
    print(f"{len(remaining)} revised plans to settle on {len(selected)} dates", flush=True)
    total = 0
    if remaining:
        for i, (label, context) in enumerate(prepare(list(remaining)), 1):
            result = settle_date(remaining[label], windows.loc[label], context, output / label,
                                 day_sources(refs, plans, label))
            total += len(result["seconds"])
            if i % 20 == 0 or i == len(remaining):
                print(f"{i} revised dates through {label}, {total} paths in {perf_counter() - start:.1f} s", flush=True)
    if sources() != refs:
        raise ValueError("Flexible replay inputs changed during settlement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", type=Path, default=PLANS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--months", nargs="+")
    args = parser.parse_args()
    run(args.plans, args.output, args.months)
