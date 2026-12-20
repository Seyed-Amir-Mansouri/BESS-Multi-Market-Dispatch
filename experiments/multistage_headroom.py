"""Independent 1 MW physical probes. Never feed ex-post valuations back into decisions."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.market import afrr_capacity_times

from experiments import multistage_archive as evidence
from experiments import multistage_event_bounds as event
from experiments import multistage_event_report as report
from experiments import multistage_rolling as rolling
from experiments import recovery_coord_plan as policy
from experiments import recovery_reference_market as book

STOP = policy.STOP


def spare(plan, endpoints, reserve, manual):
    """Single extra full quarter in each direction without relying on another call."""
    power = np.minimum(policy.power_room(plan)[:STOP]-reserve[:STOP],
                       20.-reserve[:STOP].sum(axis=1, keepdims=True))
    protected = np.convolve(manual.any(axis=1).astype(int), np.ones(3), mode="same")[:STOP] > 0
    power[protected] = 0.
    room = policy.free(plan, endpoints, reserve)-policy.STRESS*manual.cumsum(axis=0)[1:STOP+1]
    if room.min() < -1e-6:
        raise ValueError("Invalid service portfolio")
    slack = np.minimum.accumulate(room[::-1], axis=0)[::-1]
    return power >= 1.-1e-6, slack >= policy.STRESS-1e-6


def record(rows, label, stage, plan, endpoints, reserve, manual, value=None, access=True):
    power, energy = spare(plan, endpoints, reserve, manual)
    for j, side in enumerate(("up", "down")):
        p = power[:, j]
        e = energy[:, j]
        row = dict(date=label, stage=stage, side=side, access=access, quarters=len(p),
                   power_only=int((~p & e).sum()), energy_only=int((p & ~e).sum()),
                   both_blocked=int((~p & ~e).sum()), feasible=int((p & e).sum()))
        if value is not None:
            for name, mask in (("possible", p & e), ("power", ~p & e), ("inventory", p & ~e),
                               ("both", ~p & ~e)):
                # One best hypothetical quarter per date and category. No
                # simultaneous bids or trading decision based on these prices.
                row[name+"_best_eur"] = max(0., value[mask, j].max(initial=0.))
        rows.append(row)


def matrix(root):
    receipts, base, _, _, _, inputs_meta, labels = event.checked(root)
    if report.sources() != json.loads(report.LOCK.read_bytes()):
        raise ValueError("Unregistered event study")
    trace = evidence.control_programs(root, base, base.loc["C"].index)
    registration = rolling.check_lock()
    meta = json.loads((report.runner.OUT/"audit.json").read_bytes())
    receipts_by_folder = {}
    rows, capacity = [], []
    for label, split in zip(base.loc["C"].index, base.loc["C"].period):
        tape = evidence.tape(root, receipts, split, label)
        access = book.clocks(tape)[1]
        endpoints = tape["endpoints"]
        name = label+".npz"
        folder = event.ROLLING if split == "rolling" else event.ROLLING.parent/"refined-design-v1"
        if folder not in receipts_by_folder:
            digest = (json.loads(event.events.MANIFEST.read_bytes())["rolling"] if split == "rolling"
                      else registration["design_sha256"]["refined-design-v1/audit.json"])
            receipts_by_folder[folder] = json.loads(evidence.verified(folder/"audit.json", digest).read_bytes())
        witness = evidence.verified(folder/name, receipts_by_folder[folder]["outputs"][name])
        prefix = ("refined" if split == "rolling" else "linked")+"_base_"
        with np.load(witness, allow_pickle=False) as archive:
            da, bid, win, f2, final, calls = (archive[prefix+k] for k in
                                               ("da", "cap_bid", "cap_win", "ida2", "position", "manual_calls"))
            cash = archive[prefix+"capacity"]
            for j, side in enumerate(("up", "down")):
                capacity.append(dict(period=split, side=side, offered=bid[:, j].sum(), won=win[:, j].sum(),
                                     cash_eur=cash[:, j].sum()))
        zero = np.zeros_like(win)
        if access:
            _, _, payment = book.capacity_menu(tape)
            for stage, position in (("signed", tape["signed"]), ("C-DA", trace[label]), ("refined-DA", da)):
                record(rows, label, stage, position, endpoints, zero, zero, payment[:, :, 1])
            i, j = np.indices(bid[:STOP].shape)
            delta = payment[i, j, np.minimum(20, bid[:STOP]+1)]-payment[i, j, bid[:STOP]]
            record(rows, label, "offered", da, endpoints, bid, zero, delta)
            record(rows, label, "awarded", da, endpoints, win, zero)
            record(rows, label, "IDA2", da+f2, endpoints, win, zero)
            record(rows, label, "IDA3", final, endpoints, win, zero)
            record(rows, label, "mFRR", final, endpoints, win, calls)
        if label in labels:
            path = evidence.verified(report.runner.OUT/name, meta["outputs"][name])
            with np.load(path, allow_pickle=False) as data:
                for case in event.CASES:
                    key = "refined_base_"+case+"_"
                    first = data[key+"ida1"]
                    end = data[key+"position"]
                    service = data[key+"cap_win"]
                    actual = data[key+"manual_calls"]
                    ready = access
                    if data[key+"ida1_bid"].any():
                        source = evidence.verified(event.events.DIR/name, inputs_meta["outputs"][name])
                        with np.load(source, allow_pickle=False) as inputs:
                            issue = pd.Timestamp(inputs["ida1_known"].item())+book.DELAY
                            ready = bool(pd.notna(issue) and issue < afrr_capacity_times(date.fromisoformat(label))[0])
                    record(rows, label, case+"-before-capacity", da+first, endpoints, zero, zero, access=ready)
                    record(rows, label, case+"-delivered", end, endpoints, service, actual)
    df = pd.DataFrame(rows)
    if (df.stage.eq("refined-DA").sum() != 412 or len(df) != 2*(206*8+len(labels)*8)
            or not df[["power_only", "energy_only", "both_blocked", "feasible"]].sum(axis=1).eq(STOP).all()):
        raise ValueError("Invalid physical attribution")
    amounts = pd.DataFrame(capacity).groupby(["period", "side"], sort=False).sum().reset_index()
    evidence.close(amounts.cash_eur.sum(), 134222.08)
    return df, amounts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    frame, amounts = matrix(args.archive.resolve())
    cols = list(frame.columns[4:])
    table = frame.groupby(["stage", "side", "access"], sort=False)[cols].sum(min_count=1).reset_index()
    table["days"] = table.quarters//STOP
    if args.output:
        table.to_csv(args.output, index=False, mode="x", float_format="%.12g")
        amounts.to_csv(args.output.with_name(args.output.stem+"-cash.csv"), index=False, mode="x",
                       float_format="%.12g")
    else:
        pd.testing.assert_frame_equal(pd.read_csv("docs/multistage-headroom.csv"), table, check_dtype=False)
        pd.testing.assert_frame_equal(pd.read_csv("docs/multistage-headroom-cash.csv"), amounts, check_dtype=False)
    print(table.loc[table.stage.isin(["signed", "C-DA", "refined-DA", "offered", "awarded", "IDA2",
                                    "IDA3", "mFRR"])].round(2).to_string(index=False))
