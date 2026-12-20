"""Replay cases D and downstream portfolios on the development cohort only."""

import argparse
from datetime import date
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import CASH, prepare, require_local_execution, ROOT
from experiments.mfrr_positions import checked, CONTROL
from experiments.phase2_clocks import load_day
from experiments.phase2_entry import BOOK, inputs, OUTPUT as ENTRY, timing
from experiments.phase2_policy import offer, clearing, outcomes, PRICING, FILL
from experiments.phase2_portfolio import reschedule


OUTPUT = ROOT / "phase2-dispatch-v2"


def evidence():
    frame = inputs()
    receipt = json.loads((ENTRY / "audit.json").read_bytes())
    for name in (CONTROL / "quarters.csv", BOOK / "quarterly.csv"):
        if fingerprint(name) != receipt["inputs"][str(name)]:
            raise ValueError(f"{name} changed after the Phase 2 audit")
    clocks = checked(ENTRY / "timing.csv", receipt["outputs"])
    five = clocks.loc[clocks.lag_minutes.eq(5) & clocks.access.eq("private")].set_index("date")
    if len(five) != 281 or not five.index.is_unique or five.checked.sum() != 273:
        raise ValueError("Missing or repeated Phase 2 eligibility records")
    for label, group in frame.groupby("date"):
        day = date.fromisoformat(label)
        report = load_day(ROOT / "programs", day)
        if any(report[k] != v for k, v in receipt["messages"][label].items()):
            raise ValueError(f"{label} changed operator receipt")
        trial = next(item for item in timing(day, report, group.da_known_at.iat[0])
                     if item["lag_minutes"] == 5 and item["access"] == "private")
        row = five.loc[label]
        if (trial["submit"] != row.submit or trial["reserve_ready"] != row.reserve_ready
                or trial["pdvp_utc"] != pd.Timestamp(row.pdvp_utc)
                or row.checked != group.phase2_status.eq("checked").all()):
            raise ValueError(f"{label} eligibility check does not reproduce")
    if not five.loc[five.checked, "submit"].all():
        raise ValueError("Counterfactual early confirmation requires valid initial schedules")
    return frame, five.loc[five.checked]


def paths(rows, window):
    """Deduplicate identical revised schedules. Preserve the cash of each distinct ladder."""
    orders, indices = [], {}
    records = outcomes(rows)
    for pricing in PRICING:
        started = perf_counter()
        bids = offer(rows.da_mwh.to_numpy(), rows.opening_mwh.iat[0], rows.closing_mwh.iat[0],
                     rows.price_eur_mwh.to_numpy(), pricing)
        elapsed = perf_counter() - started
        for model in FILL:
            started = perf_counter()
            result = clearing(rows, bids, records, model)
            qty = tuple(result.phase2_mwh)
            index = indices.setdefault(qty, len(indices) + 1) if any(qty) or not window.reserve_ready else 0
            elapsed_exec = perf_counter() - started
            orders.append(result.assign(delivery_utc=rows.delivery_utc.to_numpy(), pricing=pricing,
                                        model=model, path=index, bid_seconds=elapsed, fill_seconds=elapsed_exec))
    return pd.concat(orders, ignore_index=True), indices


def check_control(control, traces):
    for frame in traces:
        for field in [*CASH, "net_eur", "award_up_mw", "award_down_mw", "scheduled_mwh", "soc_mwh",
                      "delivered_up_mwh", "delivered_down_mwh"]:
            if not np.allclose(frame[field], control[field], atol=1e-5, rtol=0.):
                raise ValueError(f"{control.date.iat[0]} {field} control does not reproduce")


def run_date(rows, window, context, folder, sources):
    started = perf_counter()
    orders, indices = paths(rows, window)
    label = rows.date.iat[0]
    output = dict(date=label, inputs=sources, outputs={}, seconds={}, reserve_ready=bool(window.reserve_ready))
    if label.endswith("-01") or not window.reserve_ready:
        # Force an independent replay with the original power program, even
        # on late dates. This reconstructs A in the absence of Phase 2.
        trace = reschedule(rows, np.zeros(len(rows)), pd.Timestamp(window.pdbf_issue_utc), True, context)
        check_control(rows, trace)
        output["reproduced_control"] = True
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, table):
        file = folder / f"{name}.csv.gz"
        table.to_csv(file, index=False, compression={"method": "gzip", "compresslevel": 2, "mtime": 1})
        output["outputs"][file.name] = fingerprint(file)

    save("orders", orders)
    for values, index in indices.items():
        t = perf_counter()
        traces = reschedule(rows, np.asarray(values), pd.Timestamp(window.pdvp_utc), window.reserve_ready, context)
        output["seconds"][str(index)] = perf_counter() - t
        save(index, pd.concat(traces, ignore_index=True))
    output["runtime"] = perf_counter() - started
    (folder / "audit.json").write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return output


def sources():
    files = [Path(__file__).with_name(k + ".py") for k in (
        "phase2_study", "phase2_policy", "phase2_entry", "phase2_evidence", "phase2_portfolio",
        "balancing_control_trace", "afrr_capacity_book_replay")]
    return {str(path): fingerprint(path) for path in
            [*files, ENTRY / "audit.json", BOOK / "evidence.json", CONTROL / "audit.json"]}


def load(folder, refs):
    report = json.loads((folder / "audit.json").read_bytes())
    if (report["date"] != folder.name or report["inputs"] != refs
            or set(report["outputs"]) != {"orders.csv.gz", *(k + ".csv.gz" for k in report["seconds"])}
            or any(fingerprint(folder / k) != v for k, v in report["outputs"].items())):
        raise ValueError(f"Inconsistent source or output for {folder}")
    return report


def run(output, months):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    started = perf_counter()
    frame, dates = evidence()
    refs = sources()
    selected = [k for k in dates.index if not months or k[:7] in months]
    if not selected or (months and set(months) != {k[:7] for k in selected}):
        raise ValueError("Expected development months with checked days")
    todo = []
    for label in selected:
        folder = output / label
        if (folder / "audit.json").exists():
            load(folder, refs)
        else:
            todo.append(label)
    print(f"{len(todo)} dates to settle out of {len(selected)}", flush=True)
    total = 0
    if todo:
        for n, (label, context) in enumerate(prepare(todo), 1):
            rows = frame.loc[frame.date.eq(label)].reset_index(drop=True)
            result = run_date(rows, dates.loc[label], context, output / label, refs)
            total += len(result["seconds"])
            if n % 20 == 0 or n == len(todo):
                print(f"{n} dates through {label}, {total} paths in {perf_counter() - started:.1f} s", flush=True)
    if sources() != refs:
        raise ValueError("Study sources changed during replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--months", nargs="+")
    args = parser.parse_args()
    run(args.output, args.months)
