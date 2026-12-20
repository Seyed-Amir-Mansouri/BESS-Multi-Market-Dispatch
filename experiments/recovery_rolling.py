"""Chronological checks for frozen recovery decisions. No fitting or parameter selection."""

import argparse
import hashlib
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
from experiments import recovery_cohort as cohort
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_coord_replay as decisions
from experiments import recovery_coord_verify as verify
from experiments import recovery_dispatch_study as restoration


LOCK = Path("docs/recovery-rolling-lock.json")
OUT = cohort.OUT / "rolling-v1"
BRANCHES = ("coord-original", "coord-revised")


def check_lock():
    rule = json.loads(LOCK.read_bytes())
    if (rule["study"] != cohort.protocol()["study"] or rule["segment"] != "rolling"
            or rule["months"] != cohort.protocol()["development"]["rolling_checks"]
            or rule["candidate_for_checks"] != "distributed recovery on A"
            or tuple(rule["rejected_design_policies"]) != BRANCHES or tuple(rule["scenarios"]) != decisions.TESTS):
        raise ValueError("Unexpected rolling eligibility")
    sources = rule["sha256_utf8_lf"]
    required = {Path(module.__file__).name for module in
                (inputs, cohort, restoration, decisions, decisions.policy, decisions.repair, verify)}
    if not required <= {Path(name).name for name in sources}:
        raise ValueError("Missing policy lock")
    for path, digest in sources.items():
        raw = Path(path).read_text(encoding="utf-8").encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"{path} differs from the frozen design")
    return rule


def sources():
    files = [Path(__file__), LOCK, inputs.ROOT/"rolling"/"audit.json", inputs.ROOT/"design"/"audit.json"]
    return {str(p): fingerprint(p) for p in files}


def run(folder):
    cohort.require_local_execution()
    started = perf_counter()
    check_lock()
    files = sources()
    series, _ = cohort.inputs()
    if folder.exists():
        raise FileExistsError("Use a fresh output directory")
    folder.mkdir(parents=True)
    daily, recover, corrections = [], [], []
    outputs = {}
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, (day, tape) in enumerate(inputs.load_all("rolling"), 1):
            block = series.loc[series.date.eq(day)]
            data, trace = restoration.evaluate(block, env)
            recover.append(data)
            corrections.append(trace)
            arrays = {}
            for name in BRANCHES:
                revised = name == "coord-revised"
                plan = decisions.day_ahead(tape, env, revised=revised)
                for scenario in decisions.TESTS:
                    result, ledger = decisions.replay(tape, plan, scenario, revised=revised)
                    if revised and result["tail_eur"] < -100.01:
                        raise ValueError("Revised downside budget exceeded")
                    daily.append(dict(branch=name, **result))
                    arrays.update({name+"_"+scenario+"_"+k: v for k, v in ledger.items()})
            buf = BytesIO()
            np.savez_compressed(buf, **arrays)
            target = folder/f"{day}.npz"
            atomic_write(target, buf.getvalue())
            outputs[target.name] = fingerprint(target)
            if i % 30 == 0:
                print(f"{i} later dates complete", flush=True)
    if files != sources():
        raise ValueError("Changed inputs")
    check_lock()
    for name, table in [("daily", pd.DataFrame(daily)), ("recovery", pd.DataFrame(recover)),
                        ("corrections", pd.concat(corrections))]:
        target = folder/f"{name}.csv"
        table.to_csv(target, index=False)
        outputs[target.name] = fingerprint(target)
    write_json(folder/"audit.json", dict(sources=files, outputs=outputs, seconds=perf_counter()-started,
                                         solver=list(gp.gurobi.version())))
    validate(folder)


def read(folder):
    check_lock()
    report = json.loads((folder/"audit.json").read_bytes())
    days = inputs.labels("rolling")
    expected = {"daily.csv", "recovery.csv", "corrections.csv"} | {d+".npz" for d in days}
    if (report["sources"] != sources() or expected != set(report["outputs"])
            or any(fingerprint(folder/name) != digest for name, digest in report["outputs"].items())):
        raise ValueError("Incomplete or changed rolling artifacts")
    table = pd.read_csv(folder/"daily.csv")
    recovery = pd.read_csv(folder/"recovery.csv")
    index = pd.MultiIndex.from_product([days, BRANCHES, decisions.TESTS])
    if (not index.equals(pd.MultiIndex.from_frame(table[["date", "branch", "scenario"]]))
            or days != recovery.date.tolist() or not np.isfinite(table.net_eur).all()):
        raise ValueError("Rolling date, branch or scenario mismatch")
    return table, recovery


def validate(folder):
    table, recovery = read(folder)
    series, _ = cohort.inputs()
    stored = pd.read_csv(folder/"corrections.csv", parse_dates=["delivery_utc"])
    for day, tape in inputs.load_all("rolling"):
        sample = table[table.date.eq(day)]
        with np.load(folder/f"{day}.npz", allow_pickle=False) as archive:
            for _, row in sample.iterrows():
                prefix = row.branch+"_"+row.scenario+"_"
                ledger = {k[len(prefix):]: archive[k] for k in archive.files if k.startswith(prefix)}
                verify.check_day(tape, ledger, row)
        # Revalue each recovery-only trajectory without the control's
        # conversion, sign or dispatch helpers.
        base = series.loc[series.date.eq(day)]
        tail = base[base.recovery_period]
        actual = stored.loc[stored.date.eq(day)]
        result = recovery.loc[recovery.date.eq(day)].iloc[0]
        if not pd.DatetimeIndex(actual.delivery_utc).equals(pd.DatetimeIndex(tail.delivery_utc)):
            raise ValueError("Missing or repeated correction")
        verify.same(result.baseline_eur, base.net_eur.sum(), "A")
        verify.same(actual.original, tail.exported_mwh-tail.imported_mwh, "old meter")
        fixed = base.net_eur.sum()-tail.cash_Imbalance.sum()+tail.wear_eur.sum()
        for field in ("revised", "oracle"):
            x = actual[field].to_numpy()
            state = base.soc_mwh.iloc[-len(tail)-1] + np.cumsum(.95*np.maximum(-x, 0.)-np.maximum(x, 0.)/.95)
            verify.same(state[-1], base.closing_mwh.iat[0], "recovery closing")
            deviation = x-tail.scheduled_mwh.to_numpy()
            if (max(abs(x)) > 5.000001 or state.min() < -1e-6 or state.max() > 40.000001
                    or (deviation.min() < -1e-6 and deviation.max() > 1e-6)):
                raise ValueError("Invalid one-way correction")
            cash = np.where(deviation > 0., tail.imbalance_up, tail.imbalance_down) @ deviation
            net = fixed+cash-5.*np.maximum(0., x).sum()
            verify.same(result.net_eur if field == "revised" else result.feasible_eur, net, field, .001)
    write_json(folder/"verified.json", dict(report=fingerprint(folder/"audit.json"), code=fingerprint(Path(__file__)),
                                            schedules=len(table), corrections=len(recovery)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    validate(args.folder) if args.verify_only else run(args.folder)
