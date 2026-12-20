"""Frozen chronological checks of the core. Never select or fit a policy here."""

import argparse
from datetime import date
import hashlib
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments import multistage_archive as evidence
from experiments import multistage_refinement as refinement
from experiments import multistage_replay as runner
from experiments import multistage_results as report
from experiments import multistage_selector as selector

LOCK = Path("docs/multistage-rolling-lock.json")
CASES = {"selector": ["base"], "protected-C": list(runner.decisions.TESTS), "fixed-DA": ["base"],
         "refined-fixed-DA": ["base"], "linked": list(runner.decisions.TESTS), "refined": list(runner.decisions.TESTS)}


def sources():
    files = [Path("experiments")/name for name in refinement.source_lock() if name.endswith(".py")]
    files += [Path(__file__), Path(report.__file__), evidence.PROTOCOL,
              Path("docs/recovery-rolling-lock.json"), Path("docs/recovery-portfolio-dates.csv"),
              Path("docs/multistage-refinement.md"), Path("experiments/recovery_reference_market.py"),
              Path("experiments/recovery_reference_model.py"), Path("bess_optimizer/auction_history.py")]
    return {p.relative_to(Path.cwd()).as_posix() if p.is_absolute() else p.as_posix():
            hashlib.sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest() for p in files}


def check_lock():
    registration = json.loads(LOCK.read_bytes())
    if (registration["study"] != "mainland-spain-multistage-1" or registration["cases"] != CASES
            or registration["rolling"] != ["2026-05-01", "2026-09-21"] or registration["days"] != 109
            or registration["allow_selection"] is not False
            or registration["sha256_lf"] != sources()):
        raise ValueError("Unregistered rolling rules or source changes")
    return registration


def run_day(tape, control, obs, rate, env, feature_seconds):
    day = date.fromisoformat(tape["date"])
    x = selector.pre_auction(tape)
    baseline = control.da_mwh.to_numpy()
    empty = np.zeros(runner.DIRECTIONS)
    tail = runner.policy.verify_da(x, baseline, empty)
    fixed = (baseline, dict(da_status="archived C", tail_eur=tail, da_seconds=0.))
    plans = {"protected-C": fixed, "fixed-DA": fixed, "refined-fixed-DA": fixed}
    original, choice = selector.decide(x, rate, env)
    for name, model in (("linked", None), ("refined", refinement)):
        plans[name] = runner.linked.decide(day, x, obs, rate, env, refinement=model)
    # Archived C sizes are consumed only at the capacity decision.
    template = runner.offers.control_bids(control)
    rows, arrays = [], {}
    for branch, scenarios in CASES.items():
        for case in scenarios:
            if branch == "selector":
                result, ledger = runner.decisions.replay(tape, original, case)
                result.update(choice, replay_seconds=result["end_to_end_seconds"])
                runner.validate(tape, result, ledger)
            else:
                gate = refinement.gate if branch.startswith("refined") else runner.linked.gate
                mode = "protected-C" if branch == "protected-C" else "linked"
                result, ledger = runner.execute(tape, obs, plans[branch], template, case, mode, gate=gate)
            result.update(branch=branch, feature_seconds=feature_seconds, latest_history=str(obs.dates[-1]),
                          historical_days=len(obs.dates), confirmation_rate=rate)
            if case == "base":
                report.match_domain(tape, ledger, pd.Series(result))
            rows.append(result)
            arrays.update({branch+"_"+case+"_"+k: v for k, v in ledger.items()})
    return rows, arrays


def run(root, target):
    started = perf_counter()
    registration = check_lock()
    if target.exists():
        raise ValueError("Refusing to overwrite rolling evidence")
    rules, days, receipts = evidence.checked_study(root)
    base, _ = evidence.controls(root, rules, days)
    trace = evidence.control_trace(root, base, days)
    labels = [day for day, period in days.items() if period == "rolling"]
    first, last = map(date.fromisoformat, (labels[0], labels[-1]))
    earlier = runner.history.history_files(root, last)
    confirmed = selector.receipt_history(root, first, last)
    target.mkdir(parents=True)
    daily, hashes = [], {}
    setup = perf_counter()-started
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, label in enumerate(labels, 1):
            t0 = perf_counter()
            day = date.fromisoformat(label)
            tape = evidence.tape(root, receipts, "rolling", label)
            obs = runner.history.trailing(earlier, day)
            rate = selector.timely_rate(day, confirmed)
            metrics, arrays = run_day(tape, trace[label], obs, rate, env, perf_counter()-t0)
            daily.extend(metrics)
            buf = BytesIO()
            np.savez_compressed(buf, **arrays)
            file = target / (label+".npz")
            file.write_bytes(buf.getvalue())
            hashes[file.name] = fingerprint(file)
            if i % 20 == 0:
                print(f"{i} later dates verified", flush=True)
    if check_lock() != registration:
        raise ValueError("Changed rules during rolling checks")
    frame = pd.DataFrame(daily)
    for _, group in frame.groupby(["branch", "scenario"]):
        evidence.check_daily(group, labels)
    frame.to_csv(target/"daily.csv", index=False, mode="x")
    hashes["daily.csv"] = fingerprint(target/"daily.csv")
    audit = dict(study=rules["study"], split="rolling", lock=registration, outputs=hashes, days=labels,
                 setup_seconds=setup, elapsed_seconds=perf_counter()-started)
    (target/"audit.json").write_text(json.dumps(audit, indent=2))
    print(frame[frame.scenario == "base"].groupby("branch").net_eur.agg(["size", "sum"]).round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    options = parser.parse_args()
    run(options.archive.resolve(), options.target)
