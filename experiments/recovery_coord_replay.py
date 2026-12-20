"""Chronological research replay. No production settings, live orders or promotion."""

from datetime import date, datetime, time, timedelta
from time import perf_counter

import numpy as np
import pandas as pd
import gurobipy as gp

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, effective_price_profile
from bess_optimizer.afrr_public import merit_order, whole_capacity_award
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import clear_bids
from bess_optimizer.market import MADRID, Market, afrr_backup_deadline, afrr_capacity_times
from experiments import mfrr_scheduled_replay as manual
from experiments import recovery_coord_plan as policy
from experiments import recovery_dispatch as repair
from experiments.recovery_coord_plan import ASSUMPTIONS, N, STOP, STRESS, TOL


TESTS = ("base", "half_depth", "delay", "no_manual")
SIGN = np.array([1., -1.])


def auction(tape, bids, quote):
    awards = np.zeros_like(bids)
    cash = np.zeros_like(quote)
    for t, j in np.argwhere(bids > 0):
        index = 2*t+j
        a, b = tape["boundaries"][index:index+2]
        won, paid = merit_order(tape["quotes"][a:b], tape["offered"][a:b], tape["procurement"][t, j],
                                quote=quote[t, j], offer_mw=bids[t, j])
        awards[t, j] = whole_capacity_award(won)
        cash[t, j] = awards[t, j]*paid
    if np.any(awards > bids) or not np.isfinite(cash).all() or np.any((awards > 0) & (cash < awards*quote-TOL)):
        raise ValueError("Invalid capacity award")
    return awards, cash


def intraday(tape, market, position, awards, known, delay, *, reduce):
    name = market.value.lower()+"_"
    cutoff = market.intraday_gate(date.fromisoformat(tape["date"]))
    start = 48 if market == Market.IDA3 else 0
    now = perf_counter()
    if pd.isna(known) or not known < cutoff or not tape[name+"enabled"]:
        return (np.zeros(N),)*4 + (known, "no position", perf_counter()-now)
    try:
        offered, limits = policy.order(position, tape["endpoints"], awards, tape["da_price"],
                                       *(tape[name+k] for k in ("quantiles", "paths", "liquidity", "premium")), start=start)
    except (ValueError, KeyError, ArithmeticError):
        return (np.zeros(N),)*4 + (known, "invalid, held", perf_counter()-now)
    latency = perf_counter()-now
    if latency > 1.:
        return (np.zeros(N),)*4 + (known, "expired", latency)
    fills = np.zeros(N)
    issue = known
    cash = np.zeros(N)
    if offered.any():
        issue = pd.Timestamp(tape[name+"known"])+delay
        if pd.notna(issue) and issue <= cutoff:
            raise ValueError("Unexpected intraday receipt before its auction")
        depth = tape[name+"depth"]*(.5 if reduce else 1.)
        rates = tape[name+"price"]
        fills[start:] = clear_bids(offered[start:], limits[start:], rates, depth[:, 0], depth[:, 1], .25, ASSUMPTIONS)
        cash[start:] = fills[start:]*np.where(fills[start:] != 0., rates, 0.)-ASSUMPTIONS.fee_eur_mwh*abs(fills[start:])
    if not np.isfinite(cash).all() or (abs(fills)*4 > abs(offered)+TOL).any() or (fills*offered < 0.).any():
        raise ValueError("Invalid IDA result")
    policy.free(position+fills, tape["endpoints"], awards)
    return offered, limits, fills, cash, issue, "submitted" if offered.any() else "no order", latency


def scheduled(tape, timeline, second, final, awards, known2, known3, scenario):
    """Offer initial MW and update prospectively, waiting for the actual auction releases."""
    day = date.fromisoformat(tape["date"])
    initial = datetime.combine(day-timedelta(days=1), time(22, 55), MADRID)
    ready = pd.notna(known2) and known2 < initial and scenario != "no_manual"
    first, bids, wins = np.zeros((3, N, 2), dtype=int)
    quote = np.zeros((N, 2))
    if not ready:
        return first, bids, quote, wins, dict(manual_ready=False, manual_start_seconds=0., max_update_seconds=0.)
    start = perf_counter()
    early = policy.slopes(second, tape["endpoints"], awards, pending_ida=True)
    early_prices = manual.limits(second, tape["da_price"], "protected")
    for t in range(N):
        first[t] = policy.nomination(early, t, first, wins, N+1)
    if np.any(first.cumsum(axis=0)[1:STOP-1] > early[1][1:STOP-1]):
        raise ValueError("Initial standing mFRR portfolio exceeds energy")
    setup = perf_counter()-start
    worst = 0.
    updated = None
    gate3 = Market.IDA3.intraday_gate(day)
    # Publication is not a forecast of the auction result. A no-order
    # decision becomes known only at its gate.
    release = max(gate3, known3) if pd.notna(known3) else pd.NaT
    wait = 3 if scenario == "delay" else 2
    for t, stamp in enumerate(timeline):
        decision = stamp-pd.Timedelta(minutes=27)
        start = perf_counter()
        if pd.notna(release) and release < decision and updated is None:
            updated = (policy.slopes(final, tape["endpoints"], awards, pending_ida=False),
                       manual.limits(final, tape["da_price"], "protected"))
            if (updated[0][1] < early[1]).any():
                raise ValueError("Independent IDA3 envelope was exceeded")
        board, prices = updated if updated is not None else (early, early_prices)
        bids[t] = policy.nomination(board, t, bids, wins, wait)
        quote[t] = prices[t]
        worst = max(worst, perf_counter()-start)
        # Ex-post only. Later decisions use only the results through t-wait.
        depth = tape["mf_depth"][t]
        volume = tape["mf_volume"][t]
        if scenario == "half_depth":
            depth = np.minimum(volume, depth)//2
        wins[t] = manual.execution(bids[t], quote[t], tape["mf_rate"][t], volume, depth, "depth",
                                   day.toordinal(), t)
    return first, bids, quote, wins, dict(manual_ready=True, manual_start_seconds=setup, max_update_seconds=worst)


def verify_combined(position, endpoints, awards, assigned):
    """Check all independent calls, including both shoulders and every full directional prefix."""
    remaining = policy.free(position, endpoints, awards)
    if ((assigned < 0).any() or (assigned.min(axis=1) > 0).any() or assigned[0].any()
            or assigned[STOP-1:].any() or np.any(assigned > policy.TRANCHE)):
        raise ValueError("Invalid scheduled mFRR assignment")
    # Count the entire ramp as early as its preceding shoulder. No
    # cancellation across sides or reliance on future replenishment.
    spent = STRESS*np.cumsum(assigned, axis=0)[1:STOP+1]
    if np.min(remaining-spent) < -TOL:
        raise ValueError("No independent energy coverage for calls")
    for t in np.flatnonzero(assigned.any(axis=1)):
        if awards[t-1:t+2].any() or np.any(assigned[t] > policy.power_room(position)[t-1:t+2]+TOL):
            raise ValueError("Scheduled ramp overlaps protected reserve")


def meter(tape, position, awards, prices, assigned, *, fallback=False):
    """Settle accepted services once. Rebuild SOC before each closing decision."""
    initial, target = tape["endpoints"]
    verify_combined(position, tape["endpoints"], awards, assigned)
    profile, _ = effective_price_profile((tape["activation"], tape["energy"]), prices)
    if ((profile.sum(axis=1) > 1.+TOL).any() or profile.min() < 0. or not np.isfinite(profile).all()):
        raise ValueError("Invalid mandatory activation")
    delivered = .25*profile*awards
    step = assigned @ SIGN
    imports, exports, low, high = manual.shape(position, step, awards[:, 0], awards[:, 1])
    ptr = exports-imports-.25*step
    buy = imports + np.maximum(0., -position)
    sell = exports + np.maximum(0., position)
    active = awards.any(axis=1)
    # No scheduled ramps on aFRR slots. Integrate both call directions in
    # their actual power mode, including reductions of existing purchases.
    shifted = position[:, None]+.25*awards*SIGN
    for sign, target_array in ((-1., buy), (1., sell)):
        baseline = np.maximum(0., sign*position)
        changed = np.maximum(0., sign*shifted)
        target_array[active] = (baseline*(1.-profile.sum(axis=1))+(changed*profile).sum(axis=1))[active]
    if ((buy+sell).max() > 5.+TOL or min(buy.min(), sell.min()) < -TOL or abs(ptr.sum()) > TOL):
        raise ValueError("Overloaded delivery")
    soc = initial+np.cumsum(.95*buy-sell/.95)
    before = np.r_[initial, soc[:-1]]
    # These are extrema for both possible orders of activation.
    low[active] = -sell[active]/.95
    high[active] = .95*buy[active]
    if ((before+low)[:STOP].min() < -TOL or (before+high)[:STOP].max() > 40.+TOL):
        raise ValueError("Energy exhausted within a ramp or call")
    window = repair.Window(soc[STOP-1], target, position[STOP:])
    corrected, latency, failures = repair.replay(window)
    if fallback:
        corrected = repair.backup(window)
    buy[STOP:], sell[STOP:] = np.maximum(-corrected, 0.), np.maximum(corrected, 0.)
    soc = initial+np.cumsum(.95*buy-sell/.95)
    deviation = sell-buy-position-delivered@SIGN-.25*step-ptr
    if (abs(deviation[:STOP]).sum() > TOL or abs(soc[-1]-target) > TOL
            or soc.min() < -TOL or soc.max() > 40.+TOL):
        raise ValueError("Unserved obligation, energy or handoff failure")
    deviation[abs(deviation) < 1e-9] = 0.
    imbalance = np.where(deviation > 0, tape["imbalance"][:, 0], tape["imbalance"][:, 1])*deviation
    activated = (delivered*tape["energy"])@SIGN
    mf = (np.where(assigned > 0, tape["mf_rate"], 0.)*assigned*.25)@SIGN
    costs = -5.*sell-.0407*np.maximum(0., -position)
    return dict(imported=buy, exported=sell, soc=soc, deviation=deviation, ptr=ptr, delivered=delivered,
                imbalance_cash=imbalance, energy_cash=activated, scheduled_cash=mf, costs=costs), dict(
                    max_repair_seconds=max(latency), repair_fallbacks=len(failures), terminal_error=abs(soc[-1]-target))



def day_ahead(tape, env, *, revised=False):
    start = perf_counter()
    # Verify an already signed plan independently before trying any new
    # solve. An invalid physical fallback must stop the replay.
    baseline = tape["signed"].copy()
    path = policy.trajectory(baseline, tape["endpoints"])
    if path.min() < -TOL or path.max() > 40.+TOL or abs(path[-1]-tape["endpoints"][1]) > TOL:
        raise ValueError("Invalid signed plan. Operator review required.")
    try:
        plan = policy.plan(policy.Forecast(tape["endpoints"], baseline, tape["da_median"], tape["da_paths"],
                                           tape["pre_capacity"], tape["duty"]), env, revised=revised)
        if perf_counter()-start <= 3.:
            return plan
        reason = "deadline"
    except (gp.GurobiError, ValueError, ArithmeticError, KeyError) as error:
        reason = type(error).__name__
    return baseline, np.zeros((N, 2)), dict(da_status="signed fallback "+reason,
                                           da_seconds=perf_counter()-start, tail_eur=0.)


def replay(tape, prepared, scenario, *, revised=False):
    if scenario not in TESTS:
        raise ValueError("Invalid execution scenario")
    started = perf_counter()
    day = date.fromisoformat(tape["date"])
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    da, desired, meta = prepared
    delay = pd.Timedelta(minutes=20 if scenario == "delay" else 5)
    stamp = pd.Timestamp(tape["da_known"])
    received = stamp+(delay if scenario == "delay" else pd.Timedelta(0))
    gate, award_time = afrr_capacity_times(day)
    ready = bool(pd.notna(received) and received < gate)
    if scenario != "delay" and ready != (tape["status"] != "position unconfirmed"):
        raise ValueError("Changed capacity eligibility")
    cap_start = perf_counter()
    bids, quote = np.zeros((N, 2), dtype=int), np.zeros((N, 2))
    cap_status = "unconfirmed"
    if ready:
        try:
            if not np.isfinite(tape["close_mark"]).all() or tape["close_mark"].shape != (5, 2):
                raise ValueError("Missing recovery inputs")
            proposal = policy.capacity(da, tape["endpoints"], tape["cap_forecast"], tape["duty"], tape["da_price"],
                                       earlier=tape["pre_capacity"] if revised else None)
            cap_status = "deadline"
            if perf_counter()-cap_start <= 1.:
                bids, quote = proposal
                cap_status = "submitted" if bids.any() else "no order"
        except (ValueError, ArithmeticError, KeyError):
            cap_status = "invalid, held"
    cap_seconds = perf_counter()-cap_start
    awards, paid = auction(tape, bids, quote)
    policy.free(da, tape["endpoints"], awards)
    now = perf_counter()
    levels = np.zeros_like(quote)
    if awards.any():
        battery = Battery(initial_soc_mwh=tape["endpoints"][0], terminal_soc_mwh=tape["endpoints"][1])
        costs = TradingCosts(wear_eur_mwh_discharged=5.)
        levels, _ = backup_offers(day, timeline, da, awards, battery, costs, tape["close_mark"],
                                  EnergyPriceLimits(-1000., 1000.), award_received_at=award_time+delay,
                                  position_known_at=received, decision_at=afrr_backup_deadline(day)-timedelta(minutes=5))
        both = (awards > 0).all(axis=1)
        crossed = both & (levels[:, 0] <= levels[:, 1])
        mid = np.round(levels[crossed].mean(axis=1), 2)
        levels[crossed, 0] = np.minimum(1000., mid+.01)
        levels[crossed, 1] = np.maximum(-1000., mid-.01)
        if not np.isfinite(levels[awards > 0]).all() or np.any(levels[both, 0] <= levels[both, 1]):
            raise ValueError("Missing or crossed mandatory energy quote")
    backup_seconds = perf_counter()-now
    # IDA2 must know the DA and capacity outcomes. Additional mFRR
    # participation always waits for the full wholesale receipt delay.
    aware = max(received, award_time+delay) if ready else received
    reduce = scenario == "half_depth"
    b2, q2, f2, c2, stamp2, state2, time2 = intraday(tape, Market.IDA2, da, awards, aware, delay, reduce=reduce)
    after2 = da+f2
    b3, q3, f3, c3, stamp3, state3, time3 = intraday(tape, Market.IDA3, after2, awards, stamp2, delay, reduce=reduce)
    position = after2+f3
    known2 = stamp2 if b2.any() else stamp+delay
    first, manual_bids, manual_quote, calls, clocks = scheduled(tape, timeline, after2, position, awards,
                                                             known2, stamp3, scenario)
    led, delivery = meter(tape, position, awards, levels, calls)
    led.update(da=da, desired=desired, cap_bid=bids, cap_quote=quote, cap_win=awards, capacity=paid, energy_quote=levels,
               ida2_bid=b2, ida2_price=q2, ida2=f2, ida3_bid=b3, ida3_price=q3, ida3=f3,
               position=position, manual_initial=first, manual_bid=manual_bids, manual_price=manual_quote,
               manual_calls=calls, da_cash=da*tape["da_price"], ida2_cash=c2, ida3_cash=c3)
    cash = {k: float(led[k].sum()) for k in ("da_cash", "ida2_cash", "ida3_cash", "capacity", "energy_cash",
                                           "scheduled_cash", "imbalance_cash", "costs")}
    net = sum(cash.values())
    if not np.isfinite(net):
        raise ValueError("Nonfinite service revenue")
    metrics = dict(date=tape["date"], scenario=scenario, eligible=ready, capacity_status=cap_status,
                   **cash, net_eur=net, **meta, **clocks, **delivery,
                   capacity_seconds=cap_seconds, backup_seconds=backup_seconds, ida2_seconds=time2, ida3_seconds=time3,
                   ida2_status=state2, ida3_status=state3, da_mwh=abs(da).sum(), ida2_mwh=abs(f2).sum(),
                   ida3_mwh=abs(f3).sum(), cap_up_mw_quarters=awards[:, 0].sum(), cap_down_mw_quarters=awards[:, 1].sum(),
                   activated_mwh=led["delivered"].sum(), manual_mwh=calls.sum()*.25, recovery_mwh=abs(led["deviation"]).sum(),
                   end_to_end_seconds=perf_counter()-started+meta["da_seconds"])
    return metrics, led
