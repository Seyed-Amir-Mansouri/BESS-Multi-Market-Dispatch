"""Independent meter, risk envelope and counterfactual execution checks for a coordinated replay."""

import argparse
from datetime import date, datetime, time, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market, MADRID
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_coord_study as driver


def same(x, y, field, tol=1e-6):
    if not np.allclose(x, y, rtol=0., atol=tol):
        raise ValueError(f"{field} differs from independent check")


def upper_path(program, initial, final, reserve, manual):
    """Prove that any subset of directional calls can reach the closing window.

    No opposite call offsets a directional requirement. Bound the total amplitude
    of a scheduled step from the beginning of its first shoulder, before delivery.
    """
    if np.max(abs(program)) > 5.000001 or np.min(reserve) < 0 or np.min(manual) < 0:
        raise ValueError("Invalid service or program")
    before = initial + np.cumsum(.95*np.maximum(0., -program)-np.maximum(program, 0.)/.95)
    upper = np.minimum(40., np.r_[np.full(90, 40.), final+25./.95])
    lower = np.maximum(0., np.r_[np.zeros(90), final-23.75])
    amounts = (np.cumsum(reserve[:91], axis=0)+np.cumsum(manual, axis=0)[1:92])/(4.*.95)
    if (np.max(before[:91]+amounts[:, 1]-upper) > 1e-6
            or np.min(before[:91]-amounts[:, 0]-lower) < -1e-6):
        raise ValueError("Independent service call cannot reach the closing target")
    bounds = np.column_stack((20.-program*4, 20.+program*4))
    if (np.max(reserve-bounds) > 1e-6 or np.max(reserve.sum(axis=1)) > 20 or reserve[91:].any()
            or manual[0].any() or manual[90:].any() or manual.max() > 10):
        raise ValueError("Power or protected delivery window failed")
    for t in np.flatnonzero(manual.any(axis=1)):
        if np.max(manual[t]-bounds[t-1:t+2]) > 1e-6 or reserve[t-1:t+2].any():
            raise ValueError("Ramps overlap a reserve or exceed nameplate")


def check_auction(tape, led, scenario):
    da = led["da"]
    initial, final = tape["endpoints"]
    dc = .95*np.maximum(0., -da)-np.maximum(da, 0.)/.95
    state = initial+dc.cumsum()
    same(state[-1], final, "DA handoff")
    if np.min(state) < -1e-6 or np.max(state) > 40.000001:
        raise ValueError("DA state outside limits")
    ref = tape["signed"]
    change = tape["da_paths"] @ (da-ref)
    change -= 5.*(np.maximum(da, 0.)-np.maximum(ref, 0.)).sum()
    change -= .0407*(np.maximum(-da, 0.)-np.maximum(-ref, 0.)).sum()
    worst = np.sort(change)
    if (worst[:3].sum()+.2*worst[3])/3.2 < -500.01:
        raise ValueError("DA scenario risk exceeded")
    reserve = led["cap_win"]
    zero = np.zeros_like(reserve)
    upper_path(da, initial, final, led["cap_bid"], zero)
    if (np.any(reserve > led["cap_bid"]) or np.any(reserve < 0) or not np.isfinite(led["energy_quote"][reserve > 0]).all()
            or np.any(led["capacity"][reserve == 0])):
        raise ValueError("Capacity or energy commitment failed")
    for t, j in np.argwhere(led["cap_bid"] > 0):
        index = t*2+j
        part = slice(*tape["boundaries"][index:index+2])
        book = tape["quotes"][part]
        volumes = tape["offered"][part]
        unit = led["cap_quote"][t, j]
        size = led["cap_bid"][t, j]
        bought = tape["procurement"][t, j]
        allocation = size*np.clip((bought-volumes[book < unit].sum())/(volumes[book == unit].sum()+size), 0., 1.)
        accepted = np.floor(allocation+.5)
        new = np.r_[book, unit]
        order = np.argsort(new)
        marginal = np.searchsorted(np.cumsum(np.r_[volumes, size][order]), bought-1e-7)
        same(reserve[t, j], accepted, "capacity allocation")
        same(led["capacity"][t, j], accepted*new[order[marginal]], "re-clearing")
    program = da.copy()
    for name, start in (("ida2", 0), ("ida3", 48)):
        request = led[name+"_bid"]
        if (request[:start].any() or request[91:].any() or np.any(request[reserve.any(axis=1)] != 0.)
                or np.max(abs(request)) > 20.):
            raise ValueError("Unprotected intraday order")
        for subset in (np.maximum(request, 0.), np.minimum(request, 0.)):
            if np.sum(abs(subset)) > 4.*.95*2.+1e-6:
                raise ValueError("Intraday risk budget")
            upper_path(program+.25*subset, initial, final, reserve, zero)
        prices = tape[name+"_price"]
        depth = tape[name+"_depth"]*(.005 if scenario == "half_depth" else .01)
        orders = request[start:]
        spread = np.sign(orders)*(prices-led[name+"_price"][start:])
        fraction = np.where(spread > 1e-8, 1., np.where(abs(spread) <= 1e-8, .5, 0.))
        mw = np.minimum(abs(orders)*fraction, np.nan_to_num(np.where(orders > 0, depth[:, 0], depth[:, 1])))
        fill = np.sign(orders)*np.floor(10.*mw+1e-7)/40.
        same(led[name], np.r_[np.zeros(start), fill], "intraday fill")
        payment = np.where(fill != 0., fill*prices, 0.)-.10*abs(fill)
        same(led[name+"_cash"], np.r_[np.zeros(start), payment], "intraday costs")
        program += led[name]
    same(program, led["position"], "final energy position")
    same(da*tape["da_price"], led["da_cash"], "DA cash")


def check_pending(tape, led, scenario):
    submitted, accepted = led["manual_bid"], led["manual_calls"]
    program = led["position"]
    reserve = led["cap_win"]
    initial, final = tape["endpoints"]
    if np.any(accepted > submitted) or (submitted < 0.).any() or (accepted.min(axis=1) > 0).any():
        raise ValueError("mFRR size or side")
    if scenario == "no_manual" and (submitted.any() or led["manual_initial"].any()):
        raise ValueError("Unexpected mFRR activity")
    rate, quote = tape["mf_rate"], led["manual_price"]
    cap = np.minimum(tape["mf_volume"], tape["mf_depth"])
    if scenario == "half_depth":
        cap = cap//2
    favorable = (rate-quote)*[1., -1.] >= 1.-1e-8
    same(accepted, np.where(favorable, np.minimum(cap, submitted), 0), "mFRR price or depth")
    before3 = led["da"]+led["ida2"]
    delay = 20 if scenario == "delay" else 5
    time2 = pd.Timestamp(tape["ida2_known"] if led["ida2_bid"].any() else tape["da_known"])
    day = date.fromisoformat(tape["date"])
    eligible = datetime.combine(day-timedelta(days=1), time(22, 55), MADRID)
    if ((pd.isna(time2) or time2+timedelta(minutes=delay) >= eligible)
            and (submitted.any() or led["manual_initial"].any())):
        raise ValueError("mFRR without a confirmed position")
    upper_path(before3, initial, final, reserve, led["manual_initial"])
    calendar = Market.DAY_AHEAD.periods(day)
    release = (pd.Timestamp(tape["ida3_known"])+timedelta(minutes=delay) if led["ida3_bid"].any()
               else Market.IDA3.intraday_gate(day))
    # Worst independent positions while IDA3, previous mFRR or both are pending.
    upper_path(program, initial, final, reserve, accepted)
    for t in np.flatnonzero(submitted.any(axis=1)):
        decision = calendar[t]-timedelta(minutes=27)
        hypothetical = np.zeros_like(accepted)
        for k in range(t+1):
            notice = calendar[k]-timedelta(minutes=7.5)+timedelta(minutes=20 if scenario == "delay" else 1)
            hypothetical[k] = accepted[k] if notice < decision else submitted[k]
        if pd.notna(release) and release < decision:
            upper_path(program, initial, final, reserve, hypothetical)
        else:
            for alternative in (np.minimum(0., led["ida3_bid"]), np.maximum(0., led["ida3_bid"])):
                upper_path(before3+.25*alternative, initial, final, reserve, hypothetical)


def area(left, right):
    """Integral in MWh over a positive part of one linear five-minute segment."""
    if min(left, right) >= 0.:
        return (left+right)/24.
    return max(0., left, right)**2/(24.*abs(left-right)) if max(left, right) > 0. else 0.


def check_meter(tape, led, row):
    schedule = led["position"]
    levels = led["energy_quote"]
    energy = tape["energy"]
    called = (energy-levels)*[1., -1.] >= 0.
    fractions = np.where(called, tape["activation"], 0.)
    delivery = fractions * led["cap_win"] / 4.
    same(delivery, led["delivered"], "full requested activation")
    same(delivery[:, 0]*energy[:, 0]-delivery[:, 1]*energy[:, 1], led["energy_cash"], "activation payment")
    steps = led["manual_calls"] @ [1., -1.]
    same(np.sum(np.nan_to_num(tape["mf_rate"])*led["manual_calls"]*[.25, -.25], axis=1),
         led["scheduled_cash"], "scheduled payment")
    actual = np.zeros((91, 2))
    for t, p in enumerate(4.*schedule[:91]):
        if led["cap_win"][t].any():
            powers = p+led["cap_win"][t]*np.array([1., -1.])
            for j, sign in enumerate((-1., 1.)):
                actual[t, j] = (fractions[t] @ np.maximum(0., sign*powers)
                                + (1.-fractions[t].sum())*max(0., sign*p))/4.
        else:
            a = p+(steps[t-1]+steps[t])/2.
            b = p+steps[t]
            c = p+(steps[t]+steps[t+1])/2.
            for j, sign in enumerate((-1., 1.)):
                actual[t, j] = area(sign*a, sign*b)+max(0., sign*b)/12.+area(sign*c, sign*b)
    buy, sell = led["imported"], led["exported"]
    same(actual, np.column_stack((buy, sell))[:91], "independent ramp and activation meter")
    opening, closing = tape["endpoints"]
    soc = opening+np.cumsum(.95*buy-sell/.95)
    same(soc, led["soc"], "inventory path")
    same(soc[-1], closing, "closing inventory")
    if np.min(soc) < -1e-6 or np.max(soc) > 40.000001 or (buy+sell).max() > 5.000001 or min(buy.min(), sell.min()) < -1e-6:
        raise ValueError("Physical violation")
    ptr = (np.roll(steps, 1)+np.roll(steps, -1)-2.*steps)/48.
    same(led["ptr"], ptr, "PTR adjustment")
    error = sell-buy-schedule-delivery[:, 0]+delivery[:, 1]-steps/4.-ptr
    same(error[:91], 0., "unserved energy")
    same(led["deviation"], error, "residual")
    if error.min() < -1e-6 and error.max() > 1e-6:
        raise ValueError("Gratuitous direction change during restoration")
    same(error*np.where(error > 0., tape["imbalance"][:, 0], tape["imbalance"][:, 1]),
         led["imbalance_cash"], "signed imbalance cost", 1e-5)
    same(-5.*sell-.0407*np.maximum(0., -schedule), led["costs"], "wear and fees")
    total = 0.
    for field in ("da_cash", "ida2_cash", "ida3_cash", "capacity", "energy_cash", "scheduled_cash",
                  "imbalance_cash", "costs"):
        same(row[field], led[field].sum(), field)
        total += row[field]
    same(total, row.net_eur, "net profit")
    same(delivery.sum(), row.activated_mwh, "aFRR turnover")
    same(abs(steps).sum()/4., row.manual_mwh, "mFRR turnover")
    same(abs(error).sum(), row.recovery_mwh, "recovery turnover")


def check_day(tape, led, row):
    check_auction(tape, led, row.scenario)
    check_pending(tape, led, row.scenario)
    check_meter(tape, led, row)


def verify(folder):
    table, audit = driver.read(folder)
    for day, tape in inputs.load_all("design"):
        witness = folder/f"{day}.npz"
        if fingerprint(witness) != audit["witnesses"][day]:
            raise ValueError("Schedule changed")
        with np.load(witness, allow_pickle=False) as archive:
            for _, row in table.loc[table.date.eq(day)].iterrows():
                prefix = row.scenario+"_"
                led = {key[len(prefix):]: archive[key] for key in archive.files if key.startswith(prefix)}
                check_day(tape, led, row)
                if audit["revised"] and row.tail_eur < -100.01:
                    raise ValueError("Revised downside limit exceeded")
    write_json(folder/"verified.json", dict(report=fingerprint(folder/"audit.json"), code=fingerprint(Path(__file__)),
                                            schedules=len(table), days=table.date.nunique()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=driver.OUT)
    verify(parser.parse_args().folder)
