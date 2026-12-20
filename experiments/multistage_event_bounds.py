"""Reprice the full-portfolio outer bound when additional fills become possible."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import Market
from experiments import multistage_archive as evidence
from experiments import multistage_events as events
from experiments import multistage_rolling as rolling
from experiments import recovery_reference_market as book
from experiments import recovery_reference_model as model

ROLLING = Path("runs/multistage/rolling-v1")
OUT = Path("runs/multistage/event-bounds-v1")
CASES = {"core": (False, False), "IDA1": (True, False),
         "continuous": (False, True), "both": (True, True)}


def checked(root):
    rules, days, receipts = evidence.checked_study(root)
    manifest = json.loads(events.MANIFEST.read_bytes())
    raw = json.loads(evidence.verified(ROLLING/"audit.json", manifest["rolling"]).read_bytes())
    if raw["lock"] != rolling.check_lock() or raw["days"] != [d for d in days if days[d] == "rolling"]:
        raise ValueError("Archived policies changed")
    meta = json.loads((events.DIR/"audit.json").read_bytes())
    if (meta["source"] != fingerprint(events.MANIFEST)
            or meta["script"] != fingerprint(Path(events.__file__))):
        raise ValueError("Event preparation changed")
    valid = pd.read_csv(evidence.verified(events.DIR/"coverage.csv", meta["outputs"]["coverage.csv"]))
    if list(valid.date) != manifest["dates"] or not set(valid.date) <= set(raw["days"]):
        raise ValueError("Unexpected event panel")
    labels = list(valid[valid.eligible].date)
    if {d+".npz" for d in labels} | {"coverage.csv"} != set(meta["outputs"]):
        raise ValueError("Event artifact membership differs")
    base, ref = evidence.controls(root, rules, days)
    df = pd.read_csv(evidence.verified(ROLLING/"daily.csv", raw["outputs"]["daily.csv"]))
    return receipts, base, ref.loc["coord-original"], raw, df, meta, labels


def read_day(root, label, receipts, meta):
    tape = evidence.tape(root, receipts, "rolling", label)
    name = label+".npz"
    with np.load(evidence.verified(events.DIR/name, meta["outputs"][name]), allow_pickle=False) as data:
        for key, x in data.items():
            if key in tape:
                raise ValueError("New input would overwrite a core field")
            tape[key] = x.item() if not x.ndim else x
    return tape


def menus(tape):
    first = book.ida_menu(tape, Market.IDA1, pd.Timestamp(tape["da_known"]))
    flow = {}
    if pd.notna(pd.Timestamp(tape["da_known"])):
        sizes = np.minimum(tape["size"], tape["fast"])
        for t, j in np.argwhere(sizes > 0):
            p = tape["limit"][t]
            flow[t, j] = book.Lot(j, min(76, sizes[t, j]), 1, p, p)
    return first, flow


def bound(env, tape, first, flow, seconds=3.):
    """Only the maximization dual bound is evidence. No relaxed incumbent is scored."""
    start = perf_counter()
    with gp.Model(env=env) as m:
        m.Params.Threads = 1
        m.Params.TimeLimit = seconds
        m.Params.MIPGap = .003
        m.Params.FeasibilityTol = 1e-9
        m.Params.IntFeasTol = 1e-9
        schedule, cash = model.ahead(m, tape, 500.)
        if first:
            empty = {(t, j): 0. for t in range(model.STOP) for j in (0, 1)}
            schedule, _, c1 = model.auction(m, tape, schedule, empty, empty, first)
            cash += c1
        _, awards, risk, reserve = model.capacity(m, tape, schedule)
        final, _, adjustment = model.intraday(m, tape, schedule, awards, risk)
        if flow:
            final, _, extra = model.auction(m, tape, final, awards, risk, flow)
            cash += extra
        state, services = model.delivery(m, tape, final, awards, risk)
        closing = model.close(m, tape, final, state)
        m.setObjective(cash+reserve+adjustment+services+closing, gp.GRB.MAXIMIZE)
        m.optimize()
        if (m.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT)
                or abs(m.ObjBound) >= model.INF or not np.isfinite(m.ObjBound)):
            raise ValueError(f"{tape['date']} missing finite upper bound, status {m.Status}")
        return m.ObjBound, perf_counter()-start


def calculate(root, target):
    receipts, _, ref, _, df, meta, labels = checked(root)
    target.mkdir(parents=True, exist_ok=False)
    rows = []
    baseline = df[df.scenario.eq("base")].groupby("date").net_eur.max()
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, label in enumerate(labels):
            tape = read_day(root, label, receipts, meta)
            first, flow = menus(tape)
            low = max(baseline[label], ref.loc[label, "net_eur"])
            cache = {(False, False): ref.loc[label, "upper_eur"]}
            for name, (ida, continuous) in CASES.items():
                key = bool(ida and first), bool(continuous and flow)
                elapsed = 0.
                if key not in cache:
                    cache[key], elapsed = bound(env, tape, first if ida else {}, flow if continuous else {})
                if cache[key] < low-.01:
                    raise ValueError("Relaxation excludes a known feasible core plan")
                rows.append(dict(date=label, case=name, core_lower_eur=low, outer_eur=max(low, cache[key]),
                                 extra_ida1_choices=len(first) if ida else 0,
                                 extra_continuous_choices=len(flow) if continuous else 0,
                                 solve_seconds=elapsed))
            if (i+1) % 5 == 0:
                print(i+1, "days checked", flush=True)
    file = target/"bounds.csv"
    pd.DataFrame(rows).to_csv(file, index=False)
    audit = dict(data=fingerprint(events.DIR/"audit.json"), script=fingerprint(Path(__file__)),
                 bounds=fingerprint(file))
    (target/"audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", default=OUT, type=Path)
    args = parser.parse_args()
    calculate(args.archive.resolve(), args.target)
