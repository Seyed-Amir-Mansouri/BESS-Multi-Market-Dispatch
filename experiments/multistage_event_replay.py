"""Matched post-DA permissions. Never infer actual continuous access from prints."""
import argparse
from datetime import date
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_archive as evidence
from experiments import multistage_event_bounds as bounds
from experiments import multistage_event_orders as flow
from experiments import multistage_events as events
from experiments import multistage_refinement as refinement
from experiments import multistage_replay as runner
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as decisions
from experiments import recovery_coord_verify as verify
from experiments import recovery_reference_market as book

OUT = Path("runs/multistage/event-replay-v4")
CASH = evidence.CASH+["ida1_cash", "continuous_cash"]
POLICIES = ("protected-C", "refined")
TESTS = ("base", "half_depth", "delay")
N = policy.N


def auction_check(tape, led, market, position, awards, known, delay, thin):
    key = market.value.lower()
    start = 48 if market == Market.IDA3 else 0
    order = led[key+"_bid"]
    if order.any():
        deadline = market.intraday_gate(date.fromisoformat(tape["date"]))
        if pd.isna(known) or known >= deadline or not tape[key+"_enabled"]:
            raise ValueError("Auction placed without previous position")
        policy.verify_order(position, tape["endpoints"], awards, order, start)
        if (order[:, None]*flow.SIGN > policy.power_room(position)+1e-6).any():
            raise ValueError("Auction reverses mode")
        for candidate in flow.extremes(position, order):
            verify.upper_path(candidate, *tape["endpoints"], awards, np.zeros_like(awards))
        menu = book.ida_menu(tape, market, known)
        for t in np.flatnonzero(led[key]):
            item = menu[t, int(order[t] < 0)]
            verify.same(led[key+"_price"][t], item.quote, "auction quote")
            if abs(led[key][t])*40. > item.lots+1e-6:
                raise ValueError("Infeasible auction size")
        known = pd.Timestamp(tape[key+"_known"])+delay
    request = order[start:]
    price = tape[key+"_price"]
    spread = np.sign(request)*(price-led[key+"_price"][start:])
    fraction = np.where(spread > 1e-8, 1., np.where(abs(spread) <= 1e-8, .5, 0.))
    depth = tape[key+"_depth"]*(.005 if thin else .01)
    mw = np.minimum(abs(request)*fraction, np.where(request > 0, depth[:, 0], depth[:, 1]))
    fill = np.sign(request)*np.floor(10.*mw+1e-7)/40.
    verify.same(led[key], np.r_[np.zeros(start), fill], "auction lots")
    payment = np.where(fill != 0., fill*price, 0.)-.10*abs(fill)
    verify.same(led[key+"_cash"], np.r_[np.zeros(start), payment], "auction costs")
    return position+led[key], known


def validate(tape, row, led):
    day = date.fromisoformat(tape["date"])
    calendar = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    thin = row["scenario"] == "half_depth"
    delayed = row["scenario"] == "delay"
    delay = pd.Timedelta(minutes=20 if delayed else 5)
    stamp = pd.Timestamp(tape["da_known"])
    known = stamp+delay if delayed else stamp
    zero = np.zeros_like(led["cap_bid"])
    plan = led["da"]
    verify.same(plan*tape["da_price"], led["da_cash"], "DA cash")
    verify.same(policy.trajectory(plan, tape["endpoints"])[-1], tape["endpoints"][1], "DA close")
    if policy.downside(tape["da_paths"], plan, tape["signed"]) < -500.01:
        raise ValueError("Ineligible day-ahead plan")
    first, known = auction_check(tape, led, Market.IDA1, plan, zero, known, delay, thin)
    cutoff, published = afrr_capacity_times(day)
    ready = bool(pd.notna(known) and known < cutoff)
    bid, awards = led["cap_bid"], led["cap_win"]
    if ready != row["eligible"] or (not ready and bid.any()):
        raise ValueError("Capacity without a confirmed position")
    verify.upper_path(first, *tape["endpoints"], bid, zero)
    policy.free(first, tape["endpoints"], bid)
    _, alloc, paid = book.capacity_menu(tape)
    idx = np.indices(bid[:policy.STOP].shape)
    verify.same(alloc[idx[0], idx[1], bid[:policy.STOP]], awards[:policy.STOP], "capacity awards")
    verify.same(paid[idx[0], idx[1], bid[:policy.STOP]], led["capacity"][:policy.STOP], "capacity cash")
    verify.same(led["cap_quote"][bid > 0],
                np.maximum(.01, np.round(tape["cap_forecast"][:, :, 3], 2))[bid > 0], "capacity quotes")
    if awards.any():
        verify.same(book.energy_quotes(tape, calendar, first, awards)[awards > 0],
                    led["energy_quote"][awards > 0], "mandatory prices")
    aware = max(known, published+delay) if ready else known
    second, k2 = auction_check(tape, led, Market.IDA2, first, awards, aware, delay, thin)
    third, k3 = auction_check(tape, led, Market.IDA3, second, awards, k2, delay, thin)
    if not led["ida2_bid"].any():
        k2 = known if led["ida1_bid"].any() else stamp+delay
    initial = events.midnight(day)-65*events.MIN
    if (pd.isna(k2) or k2 >= initial) and (led["manual_bid"].any() or led["manual_initial"].any()):
        raise ValueError("Scheduled service without receipt")
    # A morning pending call must be covered without any later continuous
    # order. Its subsequent rejection may free headroom for a new order.
    verify.check_pending(tape, dict(led, da=first, position=third), row["scenario"])
    verify.upper_path(led["position"], *tape["endpoints"], awards, led["manual_calls"])
    orders = led["continuous_bid"]
    policy.verify_order(third, tape["endpoints"], awards, orders, events.FIRST)
    if (orders[:, None]*flow.SIGN > policy.power_room(third)+1e-6).any():
        raise ValueError("Continuous mode change")
    if orders.any() and not bounds.CASES[row["case"]][1]:
        raise ValueError("Unexpected continuous order")
    if led["ida1_bid"].any() and not bounds.CASES[row["case"]][0]:
        raise ValueError("Unexpected IDA1 order")
    for t in np.flatnonzero(orders):
        at = events.clock(day, t)
        if pd.isna(k3) or k3 >= at or at <= Market.IDA3.intraday_gate(day):
            raise ValueError("Unknown IDA3 schedule")
        if led["manual_bid"][t-1:t+2].any() or abs(orders[t])*10. > tape["size"][t, int(orders[t] < 0)]+1e-6:
            raise ValueError("Unprotected continuous order")
    # Verify all one-sided orders with every pending mFRR portfolio at its decision time.
    batches = {k: events.clock(day, k) for k in range(events.FIRST, policy.STOP, 4)}
    for k, at in batches.items():
        if not orders[k:k+4].any():
            continue
        notified = calendar+pd.Timedelta(minutes=12.5 if delayed else -6.5)
        pending = np.where((notified < at)[:, None], led["manual_calls"], led["manual_bid"])
        pending[calendar-27*events.MIN > at] = 0
        previous = orders.copy()
        previous[k+4:] = 0.
        for candidate in flow.extremes(third, previous):
            verify.upper_path(candidate, *tape["endpoints"], awards, pending)
    for t in np.flatnonzero(led["manual_bid"].any(axis=1)):
        at = calendar[t]-27*events.MIN
        if at <= batches[events.FIRST]:
            continue
        pending = flow.pending(calendar, at, led["manual_bid"], led["manual_calls"], delayed).copy()
        pending[t+1:] = 0
        prior = orders.copy()
        for k, now in batches.items():
            if now >= at:
                prior[k:k+4] = 0.
        for candidate in flow.extremes(third, prior):
            verify.upper_path(candidate, *tape["endpoints"], awards, pending)
    size = tape["slow" if thin else "fast"]
    lots = np.where(orders > 0, size[:, 0], size[:, 1])
    filled = np.sign(orders)*np.minimum(.25*abs(orders), lots/40.)
    verify.same(led["continuous"], filled, "continuous fill")
    verify.same(led["continuous_cash"], filled*tape["limit"]-.1*abs(filled), "continuous cash")
    verify.same(led["position"], third+filled, "settled schedule")
    # Keep market payments separate. Check the original meter subtotal and
    # then reconcile the complete ledger, including both optional venues.
    partial = pd.Series(row)
    partial["net_eur"] = sum(row[k] for k in evidence.CASH)
    verify.check_meter(tape, led, partial)
    verify.same(row["net_eur"], sum(led[k].sum() for k in CASH), "portfolio cash", .01)
    if (np.any(led["manual_calls"] > book.manual_caps(tape))
            or ((led["delivered"] > 0) & ~book.energy_eligibility(tape)).any()):
        raise ValueError("Outside service bound")


def replay(tape, observed, plan, template, scenario, branch, case):
    start = perf_counter()
    first, active = bounds.CASES[case]
    day = date.fromisoformat(tape["date"])
    calendar = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    thin = scenario == "half_depth"
    delay = pd.Timedelta(minutes=20 if scenario == "delay" else 5)
    stamp = pd.Timestamp(tape["da_known"])
    received = stamp+delay if scenario == "delay" else stamp
    empty = np.zeros((N, 2), dtype=int)
    if first:
        b1, q1, f1, c1, received, s1, time1 = decisions.intraday(
            tape, Market.IDA1, plan, empty, received, delay, reduce=thin)
    else:
        b1, q1, f1, c1 = np.zeros((4, N))
        s1, time1 = "disabled", 0.
    position = plan+f1
    cutoff, published = afrr_capacity_times(day)
    ready = bool(pd.notna(received) and received < cutoff)
    mode = "linked" if branch == "refined" else "protected-C"
    bid, px, info = runner.capacity(day, tape, observed, position, template, received, mode, gate=refinement.gate)
    awards, paid = decisions.auction(tape, bid, px)
    before = perf_counter()
    levels = runner.mandatory(tape, calendar, position, awards, received, published+delay)
    backup_time = perf_counter()-before
    aware = max(received, published+delay) if ready else received
    b2, q2, f2, c2, stamp2, s2, time2 = decisions.intraday(
        tape, Market.IDA2, position, awards, aware, delay, reduce=thin)
    second = position+f2
    b3, q3, f3, c3, stamp3, s3, time3 = decisions.intraday(
        tape, Market.IDA3, second, awards, stamp2, delay, reduce=thin)
    third = second+f3
    known2 = stamp2 if b2.any() else (received if b1.any() else stamp+delay)
    args = tape, calendar, second, third, awards, known2, stamp3, scenario
    if active:
        initial, manual, quote, calls, clocks, order, extra, cash = flow.coordinate(day, *args)
    else:
        initial, manual, quote, calls, clocks = decisions.scheduled(*args)
        clocks.update(batch_seconds=0., batch_holds=0)
        order, extra, cash = np.zeros((3, N))
    final = third+extra
    led, delivery = decisions.meter(tape, final, awards, levels, calls)
    led.update(da=plan, cap_bid=bid, cap_quote=px, cap_win=awards, capacity=paid, energy_quote=levels,
               ida1_bid=b1, ida1_price=q1, ida1=f1, ida1_cash=c1, ida2_bid=b2, ida2_price=q2, ida2=f2,
               ida3_bid=b3, ida3_price=q3, ida3=f3, continuous_bid=order, continuous=extra, continuous_cash=cash,
               position=final, manual_initial=initial, manual_bid=manual, manual_price=quote, manual_calls=calls,
               da_cash=plan*tape["da_price"], ida2_cash=c2, ida3_cash=c3)
    amounts = {k: float(led[k].sum()) for k in CASH}
    volumes = {k+"_mwh": abs(led[k]).sum() for k in ("da", "ida1", "ida2", "ida3", "continuous")}
    row = dict(date=tape["date"], branch=branch, scenario=scenario, case=case, eligible=ready,
               **amounts, **volumes, net_eur=sum(amounts.values()), **clocks, **delivery, **info,
               backup_seconds=backup_time, ida1_seconds=time1, ida2_seconds=time2, ida3_seconds=time3,
               ida1_status=s1, ida2_status=s2, ida3_status=s3, continuous_order_mwh=.25*abs(order).sum(),
               ida1_order_mwh=.25*abs(b1).sum(), cap_up_mw_quarters=awards[:, 0].sum(),
               cap_down_mw_quarters=awards[:, 1].sum(), activated_mwh=led["delivered"].sum(),
               manual_mwh=calls.sum()*.25, recovery_mwh=abs(led["deviation"]).sum(),
               post_da_seconds=perf_counter()-start)
    validate(tape, row, led)
    return row, led


def run(root, target):
    started = perf_counter()
    receipts, base, _, raw, df, meta, labels = bounds.checked(root)
    trace = evidence.control_trace(root, base, labels)
    earlier = runner.history.history_files(root, date.fromisoformat(labels[-1]))
    target.mkdir(parents=True, exist_ok=False)
    daily, hashes = [], {}
    for i, label in enumerate(labels):
        tape = bounds.read_day(root, label, receipts, meta)
        template = runner.offers.control_bids(trace[label])
        observed = runner.history.trailing(earlier, date.fromisoformat(label))
        name = label+".npz"
        file = evidence.verified(bounds.ROLLING/name, raw["outputs"][name])
        arrays = {}
        with np.load(file, allow_pickle=False) as x:
            for branch in POLICIES:
                plan = x[branch+"_base_da"]
                for scenario in TESTS:
                    prefix = branch+"_"+scenario+"_"
                    old = df[df.date.eq(label) & df.branch.eq(branch) & df.scenario.eq(scenario)].iloc[0]
                    for case in bounds.CASES:
                        row, led = replay(tape, observed, plan, template, scenario, branch, case)
                        if case == "core":
                            for key in x.files:
                                if key.startswith(prefix):
                                    value = led[key[len(prefix):]]
                                    if not np.allclose(value, x[key], rtol=0., atol=1e-6, equal_nan=True):
                                        raise ValueError(f"{label} changed frozen {key}")
                            verify.same(row["net_eur"], old.net_eur, "frozen core")
                        row["archived_da_seconds"] = old.da_seconds
                        daily.append(row)
                        arrays.update({prefix+case+"_"+k: v for k, v in led.items()})
        np.savez_compressed(target/name, **arrays)
        hashes[name] = fingerprint(target/name)
        if (i+1) % 5 == 0:
            print(i+1, "dates replayed", flush=True)
    pd.DataFrame(daily).to_csv(target/"daily.csv", index=False)
    hashes["daily.csv"] = fingerprint(target/"daily.csv")
    audit = dict(outputs=hashes, script=fingerprint(Path(__file__)), orders=fingerprint(Path(flow.__file__)),
                 data=fingerprint(events.DIR/"audit.json"), elapsed=perf_counter()-started)
    (target/"audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", default=OUT, type=Path)
    args = parser.parse_args()
    run(args.archive.resolve(), args.target)
