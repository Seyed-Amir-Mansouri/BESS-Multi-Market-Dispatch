"""Price and volume menus shared by the perfect-information sizing problem and replay."""

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta

import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, price_offers
from bess_optimizer.afrr_public import whole_capacity_award
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market import Market, MADRID, afrr_capacity_times, afrr_backup_deadline
from experiments import mfrr_scheduled_replay as manual
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as replay
from experiments import recovery_coord_verify as verify


N, STOP, ASSUMPTIONS = policy.N, policy.STOP, policy.ASSUMPTIONS
DELAY = timedelta(minutes=5)
LIMITS = EnergyPriceLimits(-1000., 1000.)
COSTS = TradingCosts(wear_eur_mwh_discharged=5.)


@dataclass(frozen=True)
class Lot:
    side: int             # 0 = sell, 1 = buy
    lots: int             # maximum executed tenths of MW
    ratio: int            # submission per executed lot
    price: float          # execution, EUR/MWh
    quote: float


def clocks(tape):
    day = date.fromisoformat(tape["date"])
    received = pd.Timestamp(tape["da_known"])
    gate, award = afrr_capacity_times(day)
    ready = bool(pd.notna(received) and received < gate)
    if ready != (tape["status"] != "position unconfirmed"):
        raise ValueError("Access to the capacity auction changed")
    aware = max(received, award+DELAY) if ready else received
    deadline = datetime.combine(day-timedelta(days=1), time(22, 55), MADRID)
    early = bool(pd.notna(received) and received+DELAY < deadline)
    return day, ready, aware, early


def ida_menu(tape, market, aware):
    """Minimal submission for each reachable 0.1 MW fill at the registered quote."""
    prefix = market.value.lower()+"_"
    day = date.fromisoformat(tape["date"])
    if (pd.isna(aware) or aware >= market.intraday_gate(day) or not tape[prefix+"enabled"]):
        return {}
    first = 48 if market == Market.IDA3 else 0
    bid, ask = auction_quote_limits(tape[prefix+"quantiles"], ASSUMPTIONS)
    prices = tape[prefix+"price"]
    observed = np.nan_to_num(tape[prefix+"depth"], nan=0.)*.01
    historical = tape[prefix+"liquidity"][:, ::-1]*.01
    result = {}
    for i, t in enumerate(range(first, STOP)):
        if not np.isfinite(prices[i]):
            continue
        for j, quote in enumerate((ask[i], bid[i])):
            advantage = (prices[i]-quote)*(1-2*j)
            if advantage < -1e-8:
                continue
            ratio = 2 if advantage <= 1e-8 else 1
            largest = min(7.6, historical[i, j])
            lots = min(int(np.floor(largest*10.+1e-7))//ratio, int(np.floor(observed[i, j]*10.+1e-7)))
            if lots > 0:
                # The buffer is marketable. Both alternatives can fill, but
                # the exchange submission must choose a single direction.
                result[t, j] = Lot(j, lots, ratio, prices[i], quote)
    return result


def capacity_menu(tape):
    """Round and re-clear every whole-MW offer on the actual historical ladder."""
    quote = np.maximum(.01, np.round(tape["cap_forecast"][:, :, 3], 2))
    filled, payment = np.zeros((2, STOP, 2, 21))
    sizes = np.arange(1, 21)
    if clocks(tape)[1]:
        for t, j in np.ndindex(STOP, 2):
            k = 2*t+j
            part = slice(*tape["boundaries"][k:k+2])
            prices, volumes = tape["quotes"][part], tape["offered"][part]
            target, px = tape["procurement"][t, j], quote[t, j]
            below = volumes[prices < px].sum()
            tie = volumes[prices == px].sum()
            if target <= below:
                continue
            qty = whole_capacity_award(sizes*np.clip((target-below)/(sizes+tie), 0., 1.))
            order = np.argsort(prices)
            cumul = np.cumsum(volumes[order])
            idx = np.searchsorted(cumul, target-sizes-1e-7)
            rate = np.where(target > below+tie+sizes+1e-7, prices[order][idx], px)
            filled[t, j, 1:] = qty
            payment[t, j, 1:] = qty*rate
    if np.any(np.diff(filled, axis=2) < 0) or not np.isfinite(payment).all():
        raise ValueError("Invalid size response")
    return quote, filled, payment


def manual_caps(tape):
    """Relax pending orders and mode, retaining depth and the most favorable feasible hurdle."""
    cap = np.minimum(np.minimum(tape["mf_depth"], tape["mf_volume"]), policy.TRANCHE)
    if not clocks(tape)[3]:
        cap[:] = 0
    cap[0] = cap[STOP-1:] = 0
    choices = [manual.limits(np.full(N, sign), tape["da_price"], "protected") for sign in (-1., 0., 1.)]
    eligible = np.any([(tape["mf_rate"]-q)*manual.SIGN >= 1.-1e-8 for q in choices], axis=0)
    return np.where(eligible, cap, 0).astype(int)


def energy_eligibility(tape):
    """Union of charge, discharge and idle modes at the mandatory price floor.

    Returning a permissive mask in near-ties also covers cent rounding and
    a noncrossing repair on a quarter with offers in both directions.
    """
    modes = []
    for sign in (-1., 0., 1.):
        price, _, _ = price_offers(np.array([sign]), np.ones((1, 2)), Battery(), COSTS, tape["close_mark"], LIMITS)
        modes.append(price[0])
    prices = np.array(modes)
    lo, hi = prices[:, 0].min(), prices[:, 1].max()
    # The crossing repair only raises an upward quote and lowers a downward one.
    return np.column_stack((tape["energy"][:, 0] >= lo-.011, tape["energy"][:, 1] <= hi+.011))


def energy_quotes(tape, timeline, da, awards):
    day, ready, _, _ = clocks(tape)
    if not awards.any():
        return np.zeros_like(awards, dtype=float)
    if not ready:
        raise ValueError("Capacity award before confirmation")
    initial, target = tape["endpoints"]
    battery = Battery(initial_soc_mwh=initial, terminal_soc_mwh=target)
    levels, _ = backup_offers(day, timeline, da, awards, battery, COSTS, tape["close_mark"], LIMITS,
                              award_received_at=afrr_capacity_times(day)[1]+DELAY,
                              position_known_at=pd.Timestamp(tape["da_known"]),
                              decision_at=afrr_backup_deadline(day)-DELAY)
    crossed = (awards > 0).all(axis=1) & (levels[:, 0] <= levels[:, 1])
    mid = np.round(levels[crossed].mean(axis=1), 2)
    levels[crossed, 0] = np.minimum(1000., mid+.01)
    levels[crossed, 1] = np.maximum(-1000., mid-.01)
    return levels


def execute_ida(tape, market, position, awards, decision, known):
    first = 48 if market == Market.IDA3 else 0
    name = market.value.lower()+"_"
    menu = ida_menu(tape, market, known)
    bid, limit = np.zeros((2, N))
    for t, amount in enumerate(decision):
        if not amount:
            continue
        key = (t, int(amount < 0))
        if key not in menu or not 1 <= abs(amount) <= menu[key].lots or amount != int(amount):
            raise ValueError("Unavailable or oversized IDA order")
        item = menu[key]
        bid[t] = amount*item.ratio/10.
        limit[t] = item.quote
    policy.verify_order(position, tape["endpoints"], awards, bid, first)
    if np.max(abs(bid[:, None]) * (bid[:, None]*manual.SIGN > 0) - policy.power_room(position)) > 1e-6:
        raise ValueError("IDA crosses the programmed mode")
    outcome = np.zeros(N)
    depth = tape[name+"depth"]
    prices = tape[name+"price"]
    outcome[first:] = clear_bids(bid[first:], limit[first:], prices, depth[:, 0], depth[:, 1], .25, ASSUMPTIONS)
    verify.same(outcome*40., decision, "executed lots")
    payment = np.zeros(N)
    payment[first:] = np.where(outcome[first:] != 0, prices, 0.)*outcome[first:]-.1*abs(outcome[first:])
    issue = pd.Timestamp(tape[name+"known"])+DELAY if bid.any() else known
    return bid, limit, outcome, payment, issue


def witness(tape, da, requested, orders, budget, *, with_manual=True):
    """Public book, all gates, ramps, mandatory energy and actual recovery procedure."""
    day, _, aware, _ = clocks(tape)
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    f = policy.Forecast(tape["endpoints"], tape["signed"], tape["da_median"], tape["da_paths"],
                        tape["pre_capacity"], tape["duty"])
    policy.verify_da(f, da, requested, budget=budget)
    quote = np.maximum(.01, np.round(tape["cap_forecast"][:, :, 3], 2))
    awards, paid = replay.auction(tape, requested, quote)
    energy = energy_quotes(tape, timeline, da, awards)
    b2, q2, f2, c2, stamp = execute_ida(tape, Market.IDA2, da, awards, orders[0], aware)
    b3, q3, f3, c3, issue = execute_ida(tape, Market.IDA3, da+f2, awards, orders[1], stamp)
    known = stamp if b2.any() else pd.Timestamp(tape["da_known"])+DELAY
    position = da+f2+f3
    scenario = "base" if with_manual else "no_manual"
    first, bid, price, assigned, _ = replay.scheduled(tape, timeline, da+f2, position, awards, known, issue, scenario)
    led, _ = replay.meter(tape, position, awards, energy, assigned)
    led.update(da=da, cap_bid=requested, cap_quote=quote, cap_win=awards, capacity=paid, energy_quote=energy,
               ida2_bid=b2, ida2_price=q2, ida2=f2, ida3_bid=b3, ida3_price=q3, ida3=f3,
               position=position, manual_initial=first, manual_bid=bid, manual_price=price, manual_calls=assigned,
               da_cash=da*tape["da_price"], ida2_cash=c2, ida3_cash=c3)
    cash = {k: float(led[k].sum()) for k in ("da_cash", "ida2_cash", "ida3_cash", "capacity", "energy_cash",
                                           "scheduled_cash", "imbalance_cash", "costs")}
    row = pd.Series(dict(**cash, net_eur=sum(cash.values()), scenario=scenario, activated_mwh=led["delivered"].sum(),
                         manual_mwh=.25*assigned.sum(), recovery_mwh=abs(led["deviation"]).sum()))
    verify.check_day(tape, led, row)
    return row, led
