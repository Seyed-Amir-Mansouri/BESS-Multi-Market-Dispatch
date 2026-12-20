"""Stress outstanding mFRR offers, loss of bid updates and a failed DA optimizer."""

import argparse
from datetime import date
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_reference_study as study
from experiments import recovery_coord_replay as engine
from experiments import recovery_coord_verify as audit
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_coord_plan as policy
from experiments import recovery_cohort as cohort


OUT = cohort.OUT/"pending-v1"


def check_tail(tape, led, *, delay=False):
    """Check all pending offers at every update with later standing bids untouched."""
    initial, edits, settled = (led[k] for k in ("manual_initial", "manual_bid", "manual_calls"))
    if not initial.any() and not edits.any():
        return 0
    q = np.arange(96)[:, None]
    wait = 3 if delay else 2
    # Row t is the state immediately after replacing bid t. Later bids
    # retain the initial sizes. Missing results through t stay fully at risk.
    exposure = np.where((q.T > q)[:, :, None], initial, np.where((q.T <= q-wait)[:, :, None], settled, edits))
    if (exposure.min() < 0 or exposure.max() > 10 or exposure[:, 0].any() or exposure[:, 90:].any()
            or np.any(settled > edits)):
        raise ValueError("Invalid pending bids")
    day = date.fromisoformat(tape["date"])
    calendar = pd.DatetimeIndex(engine.Market.DAY_AHEAD.periods(day))
    known = (pd.Timestamp(tape["ida3_known"])+pd.Timedelta(minutes=20 if delay else 5) if led["ida3_bid"].any()
             else engine.Market.IDA3.intraday_gate(day))
    ready = calendar-pd.Timedelta(minutes=27) > known if pd.notna(known) else np.zeros(96, dtype=bool)
    position = led["da"]+led["ida2"]
    award = led["cap_win"]
    for valid, extra in [(ready, led["ida3"]), (~ready, np.maximum(led["ida3_bid"], 0.)*.25),
                         (~ready, np.minimum(led["ida3_bid"], 0.)*.25)]:
        if not valid.any():
            continue
        program = position+extra
        residual = policy.free(program, tape["endpoints"], award)
        active = exposure[valid]
        required = np.cumsum(active, axis=1)[:, 1:92, :]/3.8
        if np.max(required-residual) > 1e-6:
            raise ValueError("Earlier offers plus standing future bids exhaust energy")
        power = policy.power_room(program)
        power[award.any(axis=1)] = 0.
        room = np.minimum.reduce((power[:-2], power[1:-1], power[2:]))
        if (active[:, 1:-1] > room+1e-6).any():
            raise ValueError("Pending ramps overlap reserve or power limits")
    return len(exposure)


def frozen_offers(tape, led, reference):
    """Fail to send any subsequent edits. Dispatch and settlement receipts still work."""
    initial = led["manual_initial"]
    quotes = engine.manual.limits(led["da"]+led["ida2"], tape["da_price"], "protected")
    day = date.fromisoformat(tape["date"])
    accepted = np.zeros_like(initial)
    for t in np.flatnonzero(initial.any(axis=1)):
        accepted[t] = engine.manual.execution(initial[t], quotes[t], tape["mf_rate"][t], tape["mf_volume"][t],
                                              tape["mf_depth"][t], "depth", day.toordinal(), t)
    meter, _ = engine.meter(tape, led["position"], led["cap_win"], led["energy_quote"], accepted)
    result = dict(led, **meter, manual_price=quotes, manual_calls=accepted, manual_bid=initial.copy())
    row = reference.copy()
    for field in ("scheduled_cash", "imbalance_cash", "costs"):
        row[field] = float(result[field].sum())
    row.net_eur = float(row[study.results.FIELDS].sum())
    row.manual_mwh = float(accepted.sum()/4.)
    row.recovery_mwh = float(abs(meter["deviation"]).sum())
    audit.check_day(tape, result, row)
    return row


def decision(tape, env, revised):
    started = perf_counter()
    proposal = engine.day_ahead(tape, env, revised=revised)
    row, led = engine.replay(tape, proposal, "base", revised=revised)
    audit.check_day(tape, led, pd.Series(row))
    states = check_tail(tape, led)
    return row, states, perf_counter()-started


def run(output):
    cohort.require_local_execution()
    files, table = study.population()
    stamp = study.sources()
    records = []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for segment in ("design", "rolling"):
            iterator = iter(inputs.load_all(segment))
            while True:
                start = perf_counter()
                try:
                    day, tape = next(iterator)
                except StopIteration:
                    break
                loading = perf_counter()-start
                for branch in study.BUDGET:
                    ref, ledger = study.frozen(tape, branch, files, table)
                    count = check_tail(tape, ledger)
                    unchanged = frozen_offers(tape, ledger, ref)
                    revised = branch == "coord-revised"
                    normal, _, duration = decision(tape, env, revised)
                    audit.same(normal["net_eur"], ref.net_eur, "rerun net", .02)
                    # Inject a DA solver failure only. Later gates remain available.
                    with patch.object(policy, "plan", side_effect=gp.GurobiError(10001, "Injected fault")):
                        fallback, _, outage = decision(tape, env, revised)
                    if not fallback["da_status"].startswith("signed fallback"):
                        raise ValueError("Optimizer fault did not activate signed dispatch")
                    records.append(dict(date=day, segment=segment, branch=branch, net_eur=ref.net_eur,
                                        standing_checks=count, locked_eur=unchanged.net_eur,
                                        locked_mwh=unchanged.manual_mwh, lost_update_eur=ref.net_eur-unchanged.net_eur,
                                        signed_eur=fallback["net_eur"], lost_optimizer_eur=ref.net_eur-fallback["net_eur"],
                                        input_seconds=loading, normal_seconds=duration, outage_seconds=outage,
                                        total_seconds=loading+duration, da_status=normal["da_status"]))
    table = pd.DataFrame(records)
    if len(table) != 508 or study.sources() != stamp:
        raise ValueError("Invalid source or missing outcome")
    output.mkdir(exist_ok=False, parents=True)
    table.to_csv(output/"daily.csv", index=False)
    write_json(output/"audit.json", dict(sources=stamp, code=fingerprint(Path(__file__)),
                                         daily=fingerprint(output/"daily.csv"), solver=list(gp.gurobi.version())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
