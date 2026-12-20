"""Measure failure costs on every fixed-trade closing window and prepare an empty forward register."""

import argparse
from dataclasses import replace
from datetime import timedelta
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_cohort as cohort
from experiments import recovery_dispatch as repair
from experiments import recovery_results as results
from experiments import recovery_review as review
from experiments import recovery_rolling as rolling


OUT = cohort.OUT/"safeguards-v1"
FAULTS = ("normal", "offline", "interrupted")
ASSET = "study-20MW"
AGE = timedelta(seconds=5)
TIMEOUT = .10


def blank_register():
    """Only build the index. Do not query or open any evaluation data."""
    rules = cohort.protocol()["prospective"]
    days = pd.date_range(*rules["dates"], freq="D").strftime("%Y-%m-%d")
    if len(days) != 91 or rules["candidate_limit"] != 1:
        raise ValueError("Invalid prospective calendar")
    return pd.DataFrame(dict(date=days, state="unobserved", candidate="", manifest_digest="",
                             decisions_digest="", outcomes_digest="", reason=""))


def unavailable(_):
    raise RuntimeError("Injected planner failure")


def closing(window, first, fault):
    """Synthesize timely evidence for this reliability test only, never for admission."""
    if fault not in FAULTS:
        raise ValueError("Unregistered failure case")
    state = window
    decisions, elapsed, backups = [], [], 0
    for i in range(len(window.schedule)):
        slot = first+timedelta(minutes=15*i)
        now = slot-timedelta(seconds=2)
        snapshot = review.Snapshot(ASSET, slot, now, now, now, True, True, True, state)
        params = dict(asset=ASSET, as_of=now, delivery=slot, max_age=AGE, budget=TIMEOUT)
        inject = fault == "offline" or (fault == "interrupted" and i > 0)
        if fault == "normal":
            for invalid in (replace(snapshot, final_position=False), replace(snapshot, meter_at=now-2*AGE),
                            replace(snapshot, obligations_clear=False), replace(snapshot, correction_permitted=False)):
                blocked = review.review(invalid, **params)
                if blocked.status != "hold" or blocked.mwh is not None:
                    raise ValueError("Unverified instruction escaped")
        start = perf_counter()
        choice = review.review(snapshot, **params, policy=unavailable if inject else repair.distributed)
        elapsed.append(perf_counter()-start)
        if choice.mwh is None or choice.status != ("fallback" if inject else "review"):
            raise ValueError(f"{slot} unexpected review status {choice.status}")
        backups += int(choice.status == "fallback")
        decisions.append(choice.mwh)
        state = state.remaining(choice.mwh)
    steps = np.array(decisions)
    repair.verify(window, steps)
    return steps, dict(count=len(steps), fallbacks=backups, peak_mw=4.*abs(steps-window.schedule).max(),
                       error_mwh=abs(state.soc-state.target), seconds=sum(elapsed), worst_seconds=max(elapsed))


def audited_inputs():
    rolling.check_lock()
    record = json.loads((results.OUT/"audit.json").read_bytes())
    if (record["sources"] != results.verified_receipts() or record["code"] != fingerprint(Path(results.__file__))
            or any(fingerprint(results.OUT/p) != digest for p, digest in record["outputs"].items())):
        raise ValueError("Changed portfolio inputs")
    quarters, _ = cohort.inputs()
    evidence = pd.read_csv(results.OUT/"confirmations.csv")
    evidence = evidence[evidence.branch == "A"].set_index("date")
    daily = pd.read_csv(results.OUT/"restoration.csv").set_index("date")
    for frame in (evidence, daily):
        cohort.verify_development(frame.index, cohort.protocol()["development"])
    return quarters, evidence, daily


def run(output):
    cohort.require_local_execution()
    quarters, evidence, daily = audited_inputs()
    receipts = [cohort.PROTOCOL, rolling.LOCK, results.OUT/"audit.json", Path(__file__),
                Path(review.__file__), Path(repair.__file__)]
    source = {str(p): fingerprint(p) for p in receipts}
    rows = []
    for day, q in quarters.groupby("date"):
        ref = daily.loc[day]
        i = int(np.flatnonzero(q.recovery_period.to_numpy())[0])
        tail = q.iloc[i:]
        if (len(tail) not in (5, 8) or not tail.recovery_period.all()
                or tail[["award_up_mw", "award_down_mw", "delivered_up_mwh", "delivered_down_mwh"]].abs().sum().sum() > 1e-6):
            raise ValueError("Unconfirmed close")
        w = repair.Window(q.soc_mwh.iat[i-1], q.closing_mwh.iat[0], tail.scheduled_mwh.to_numpy())
        fixed = ref.baseline_eur-tail.cash_Imbalance.sum()+tail.wear_eur.sum()
        for fault in FAULTS:
            steps, audit = closing(w, tail.delivery_utc.iat[0].to_pydatetime(), fault)
            prices = tail[["imbalance_up", "imbalance_down"]].to_numpy()
            net = fixed+sum(repair.settlement(w, steps, prices))
            if fault != "interrupted":
                expected = ref.baseline_eur if fault == "offline" else ref.net_eur
                if abs(expected-net) > .0001:
                    raise ValueError("Unexpected fallback economics")
            item = evidence.loc[day]
            rows.append(dict(date=day, segment=item.period, fault=fault, net=net,
                             delta=net-ref.baseline_eur, cost_vs_normal=ref.net_eur-net,
                             public_late=bool(item.unconfirmed), public_delay=bool(item.delayed_unconfirmed), **audit))
    report = pd.DataFrame(rows)
    if len(report) != 3*254 or report.error_mwh.max() > 1e-6:
        raise ValueError("Incomplete failure evidence")
    output.mkdir(parents=True, exist_ok=False)
    report.to_csv(output/"failures.csv", index=False)
    blank_register().to_csv(output/"forward-register.csv", index=False)
    write_json(output/"audit.json", dict(sources=source, synthetic_evidence=True, authorized_for_dispatch=False,
                                         outputs={p.name: fingerprint(p) for p in output.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
