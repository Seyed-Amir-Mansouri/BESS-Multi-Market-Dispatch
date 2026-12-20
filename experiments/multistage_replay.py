"""Replay and independently settle the linked portfolio and matched controls."""

import argparse
from datetime import date, timedelta
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import Market, afrr_capacity_times, afrr_backup_deadline
from experiments import multistage_archive as evidence
from experiments import multistage_capacity as offers
from experiments import multistage_history as history
from experiments import multistage_link as linked
from experiments import multistage_selector as first
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as decisions
from experiments import recovery_coord_verify as verify

BRANCHES = ("protected-C", "fixed-DA", "linked")
DIRECTIONS = (policy.N, 2)


def capacity(day, tape, observed, plan, template, received, branch, *, gate=linked.gate):
    """No contingent order without the public proxy for a confirmed DA position."""
    bids = np.zeros(DIRECTIONS, dtype=int)
    quote = np.zeros(DIRECTIONS)
    start = perf_counter()
    if pd.isna(received) or received >= afrr_capacity_times(day)[0]:
        return bids, quote, dict(capacity_choice="unconfirmed", capacity_seconds=0.)
    try:
        cap = tape["cap_forecast"]
        if not np.isfinite(tape["close_mark"]).all() or tape["close_mark"].shape != (5, 2):
            raise ValueError("Missing replenishment marks")
        if branch == "protected-C":
            bid = offers.allocate(plan, tape["endpoints"], cap[:, :, 4], template)
            px = np.maximum(.01, np.round(cap[:, :, 3], 2))
            info = dict(capacity_choice="projected")
        else:
            bid, px, info = gate(day, plan, tape["endpoints"], observed, tape["da_price"],
                                 tape["pre_capacity"], cap, tape["close_mark"], template)
        policy.free(plan, tape["endpoints"], bid)
        if not np.isfinite(px).all() or (px <= 0.).any():
            raise ValueError("Invalid capacity offer")
        if perf_counter()-start < 1.:
            bids, quote = bid, px
        else:
            info = dict(capacity_choice="deadline")
    except (ValueError, KeyError, ArithmeticError):
        info = dict(capacity_choice="invalid, held")
    return bids, quote, dict(**info, capacity_seconds=perf_counter()-start)


def mandatory(tape, timeline, plan, awards, received, published):
    if not awards.any():
        return np.zeros(DIRECTIONS)
    day = date.fromisoformat(tape["date"])
    battery = Battery(initial_soc_mwh=tape["endpoints"][0], terminal_soc_mwh=tape["endpoints"][1])
    costs = TradingCosts(wear_eur_mwh_discharged=5.)
    levels, _ = backup_offers(day, timeline, plan, awards, battery, costs, tape["close_mark"],
                              EnergyPriceLimits(-1000., 1000.), award_received_at=published,
                              position_known_at=received, decision_at=afrr_backup_deadline(day)-timedelta(minutes=5))
    both = (awards > 0).all(axis=1)
    crossed = both & (levels[:, 0] <= levels[:, 1])
    mid = np.round(levels[crossed].mean(axis=1), 2)
    levels[crossed, 0] = np.minimum(1000., mid+.01)
    levels[crossed, 1] = np.maximum(-1000., mid-.01)
    if not np.isfinite(levels[awards > 0]).all() or np.any(levels[both, 0] <= levels[both, 1]):
        raise ValueError("Invalid mandatory energy bid")
    return levels


def execute(tape, observed, prepared, template, scenario, branch, *, gate=linked.gate):
    if scenario not in decisions.TESTS or branch not in BRANCHES:
        raise ValueError("Unregistered comparison")
    start = perf_counter()
    day = date.fromisoformat(tape["date"])
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    plan, meta = prepared
    delay = pd.Timedelta(minutes=20 if scenario == "delay" else 5)
    stamp = pd.Timestamp(tape["da_known"])
    received = stamp+delay if scenario == "delay" else stamp
    cutoff, award_time = afrr_capacity_times(day)
    ready = bool(pd.notna(received) and received < cutoff)
    bid, px, info = capacity(day, tape, observed, plan, template, received, branch, gate=gate)
    awards, paid = decisions.auction(tape, bid, px)
    policy.free(plan, tape["endpoints"], awards)
    now = perf_counter()
    energy = mandatory(tape, timeline, plan, awards, received, award_time+delay)
    backup_time = perf_counter()-now
    aware = max(received, award_time+delay) if ready else received
    reduce = scenario == "half_depth"
    b2, q2, f2, c2, stamp2, state2, time2 = decisions.intraday(
        tape, Market.IDA2, plan, awards, aware, delay, reduce=reduce)
    after2 = plan+f2
    b3, q3, f3, c3, stamp3, state3, time3 = decisions.intraday(
        tape, Market.IDA3, after2, awards, stamp2, delay, reduce=reduce)
    position = after2+f3
    known2 = stamp2 if b2.any() else stamp+delay
    initial, manual, quote, calls, clocks = decisions.scheduled(
        tape, timeline, after2, position, awards, known2, stamp3, scenario)
    led, delivery = decisions.meter(tape, position, awards, energy, calls)
    led.update(da=plan, cap_bid=bid, cap_quote=px, cap_win=awards, capacity=paid, energy_quote=energy,
               ida2_bid=b2, ida2_price=q2, ida2=f2, ida3_bid=b3, ida3_price=q3, ida3=f3,
               position=position, manual_initial=initial, manual_bid=manual, manual_price=quote,
               manual_calls=calls, da_cash=plan*tape["da_price"], ida2_cash=c2, ida3_cash=c3)
    cash = {k: float(led[k].sum()) for k in evidence.CASH}
    row = dict(date=tape["date"], branch=branch, scenario=scenario, eligible=ready,
               **cash, net_eur=sum(cash.values()), **meta, **info, **clocks, **delivery,
               backup_seconds=backup_time, ida2_seconds=time2, ida3_seconds=time3,
               ida2_status=state2, ida3_status=state3, da_mwh=abs(plan).sum(), ida2_mwh=abs(f2).sum(),
               ida3_mwh=abs(f3).sum(), cap_up_mw_quarters=awards[:, 0].sum(),
               cap_down_mw_quarters=awards[:, 1].sum(), offered_mw_quarters=bid.sum(),
               activated_mwh=led["delivered"].sum(), manual_mwh=calls.sum()*.25,
               recovery_mwh=abs(led["deviation"]).sum(),
               replay_seconds=perf_counter()-start+meta["da_seconds"])
    validate(tape, row, led)
    return row, led


def validate(tape, row, led):
    """Independent historical clearing, timing, one-sided fills, ramps and meter."""
    day = date.fromisoformat(tape["date"])
    delay = pd.Timedelta(minutes=20 if row["scenario"] == "delay" else 5)
    receipt = pd.Timestamp(tape["da_known"])
    if row["scenario"] == "delay":
        receipt += delay
    cap, published = afrr_capacity_times(day)
    if pd.isna(receipt) or receipt >= cap:
        if led["cap_bid"].any():
            raise ValueError("Capacity committed before position confirmation")
    else:
        verify.same(led["cap_quote"][led["cap_bid"] > 0],
                    np.maximum(.01, np.round(tape["cap_forecast"][:, :, 3], 2))[led["cap_bid"] > 0],
                    "capacity quote")
        receipt = max(receipt, published+delay)
    policy.free(led["da"], tape["endpoints"], led["cap_bid"])
    position = led["da"].copy()
    for name, market, start in (("ida2", Market.IDA2, 0), ("ida3", Market.IDA3, 48)):
        request = led[name+"_bid"]
        if request.any():
            if pd.isna(receipt) or receipt >= market.intraday_gate(day) or not tape[name+"_enabled"]:
                raise ValueError("Auction order before receipt")
            policy.verify_order(position, tape["endpoints"], led["cap_win"], request, start)
            direction = request[:, None]*np.array([1., -1.])
            if (direction > policy.power_room(position)+1.e-6).any():
                raise ValueError("Order reverses the signed power mode")
            receipt = pd.Timestamp(tape[name+"_known"])+delay
        position += led[name]
    if not np.isfinite(row["net_eur"]) or row["terminal_error"] > 1.e-6:
        raise ValueError("Failed meter or cash reconciliation")
    verify.check_day(tape, led, pd.Series(row))


def source_lock():
    paths = [Path(m.__file__) for m in (evidence, history, linked, first, offers, policy, decisions, verify)]
    paths += [Path(__file__), evidence.PROTOCOL]
    return {p.name: fingerprint(p) for p in paths}


def design(root, target, *, refinement=None):
    started = perf_counter()
    if target.exists():
        raise ValueError("Use a new local study directory")
    capture = source_lock if refinement is None else refinement.source_lock
    sources = capture()
    rules, days, receipts = evidence.checked_study(root)
    base, _ = evidence.controls(root, rules, days)
    trace = evidence.control_trace(root, base, days)
    labels = [day for day, period in days.items() if period == "design"]
    first_day, last_day = date.fromisoformat(labels[0]), date.fromisoformat(labels[-1])
    earlier = history.history_files(root, last_day)
    confirmations = first.receipt_history(root, first_day, last_day)
    target.mkdir(parents=True)
    daily, hashes = [], {}
    setup = perf_counter()-started
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for i, label in enumerate(labels, 1):
            t0 = perf_counter()
            day = date.fromisoformat(label)
            tape = evidence.tape(root, receipts, "design", label)
            control = trace[label]
            obs = history.trailing(earlier, day)
            rate = first.timely_rate(day, confirmations)
            feature_seconds = perf_counter()-t0
            x = first.pre_auction(tape)
            candidate = linked.decide(day, x, obs, rate, env, refinement=refinement)
            old_da = control.da_mwh.to_numpy()
            tail = policy.verify_da(x, old_da, np.zeros(DIRECTIONS))
            fixed = (old_da, dict(da_status="archived C", tail_eur=tail, da_seconds=0.))
            template = offers.control_bids(control)
            arrays = {}
            for branch in BRANCHES:
                selected = candidate if branch == "linked" else fixed
                for scenario in (("base",) if branch == "fixed-DA" else decisions.TESTS):
                    gate = linked.gate if refinement is None else refinement.gate
                    row, led = execute(tape, obs, selected, template, scenario, branch, gate=gate)
                    daily.append(dict(**row, latest_history=str(obs.dates[-1]), historical_days=len(obs.dates),
                                      confirmation_rate=rate, feature_seconds=feature_seconds))
                    arrays.update({branch+"_"+scenario+"_"+k: v for k, v in led.items()})
            buf = BytesIO()
            np.savez_compressed(buf, **arrays)
            file = target / (label+".npz")
            file.write_bytes(buf.getvalue())
            hashes[file.name] = fingerprint(file)
            if i % 30 == 0:
                print(f"{i} design days verified", flush=True)
    if capture() != sources:
        raise ValueError("Source changed during replay")
    df = pd.DataFrame(daily)
    df.to_csv(target/"daily.csv", index=False, mode="x")
    hashes["daily.csv"] = fingerprint(target/"daily.csv")
    audit = dict(study=rules["study"], split="design", refinement=refinement is not None,
                 sources=sources, outputs=hashes, days=labels,
                 setup_seconds=setup, elapsed_seconds=perf_counter()-started)
    (target/"audit.json").write_text(json.dumps(audit, indent=2))
    print(df.groupby(["branch", "scenario"]).net_eur.agg(["size", "sum"]).round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path)
    options = parser.parse_args()
    design(options.archive.resolve(), options.target)
