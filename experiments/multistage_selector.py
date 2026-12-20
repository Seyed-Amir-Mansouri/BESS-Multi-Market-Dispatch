"""First design trial. Compare two DA plans with identical later execution."""

import argparse
from datetime import date, timedelta
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_prices
from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_archive as evidence
from experiments import recovery_coord_plan as policy
from experiments import recovery_coord_replay as decisions
from experiments import recovery_coord_verify as verify


def receipt_history(root, first, last):
    """Use public DA positions for all prior calendar days, including no confirmations."""
    raw = pd.read_csv(root / "runs/two_day_results/inputs/omie.csv", low_memory=False)
    mask = raw.market.eq("DA") & raw.delivery_date.between(
        (first-timedelta(days=29)).isoformat(), (last-timedelta(days=2)).isoformat())
    frame = raw.loc[mask].copy()
    frame["date"] = pd.to_datetime(frame.delivery_date)
    frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True)
    return confirmed_prices(frame).groupby(frame.delivery_date).max().to_dict()


def timely_rate(day, history):
    # Include the 28 dates through D-2. D-1 delivery is still in progress at noon.
    # An absent, early or late receipt cannot earn reserve credit.
    total = 0
    for lag in range(2, 30):
        past = day-timedelta(days=lag)
        stamp = history.get(past.isoformat(), pd.NaT)
        if pd.notna(stamp) and Market.DAY_AHEAD.auction_gate(past) < stamp < afrr_capacity_times(past)[0]:
            total += 1
    return total / 28.


def pre_auction(tape):
    """Do not pass the outcome tape to the selector."""
    return policy.Forecast(tape["endpoints"], tape["signed"], tape["da_median"],
                           tape["da_paths"], tape["pre_capacity"], tape["duty"])


def service_value(x, plan):
    """Value feasible integer MW using pre-DA prices and a conservative restoration mark.

    Keep the earlier 50% award haircut. Treat DA medians as indicative activation
    and final-hour prices. Debit adverse spreads and wear, never credit profitable
    activation. Re-clear actual bids only later in the execution replay.
    """
    close = x.median[-4:].mean()
    adverse = np.column_stack((policy.WEAR+max(0., close)/policy.ETA**2-x.median,
                               x.median-(close-policy.WEAR)*policy.ETA**2))
    margin = .5*(x.reserve-policy.Q*x.duty*np.maximum(0., adverse))
    power = policy.power_room(plan)
    slack = policy.margin(plan, x.endpoints)
    orders = np.zeros_like(power)
    for k in np.argsort(-margin[:policy.STOP].ravel(), kind="stable"):
        t, j = divmod(int(k), 2)
        if margin[t, j] <= 0.:
            break
        room = min(power[t, j], policy.LIMIT-orders[t].sum(), slack[t:, j].min()/policy.STRESS)
        amount = max(0, int(np.floor(room+policy.TOL)))
        orders[t, j] = amount
        slack[t:, j] -= amount*policy.STRESS
    policy.free(plan, x.endpoints, orders)
    return float((margin*orders).sum())


def choose(x, candidate, rate):
    """Require the incremental service value to cover the DA adverse-decile loss."""
    if not 0 <= rate <= 1:
        raise ValueError("Invalid historical confirmation rate")
    plan, reserve, _ = candidate
    tail = policy.verify_da(x, plan, reserve)
    credit = rate*(service_value(x, plan)-service_value(x, x.baseline))
    return dict(use_adjustment=bool(rate > 0 and credit+tail > 0. and credit > 0.),
                prior_confirmation_rate=rate, incremental_credit_eur=credit, adjustment_tail_eur=tail)


def decide(x, rate, env):
    started = perf_counter()
    zero = np.zeros((policy.N, 2))
    policy.verify_da(x, x.baseline, zero)
    choice = dict(use_adjustment=False, prior_confirmation_rate=rate, incremental_credit_eur=0.,
                  adjustment_tail_eur=0.)
    reason = "no prior confirmations"
    if rate > 0:
        try:
            proposal = policy.plan(x, env)
            reason = proposal[2]["da_status"]
            choice = choose(x, proposal, rate)
            if perf_counter()-started > 3.:
                reason = "deadline"
                choice["use_adjustment"] = False
            if choice["use_adjustment"]:
                return (*proposal[:2], dict(da_status=reason, tail_eur=choice["adjustment_tail_eur"],
                                            da_seconds=perf_counter()-started)), choice
            if reason in ("optimal", "limited"):
                reason = "signed by score"
        except (ValueError, ArithmeticError, gp.GurobiError) as error:
            reason = "signed fallback "+type(error).__name__
    return (x.baseline, zero, dict(da_status=reason, tail_eur=0., da_seconds=perf_counter()-started)), choice


def summarize(daily, base):
    control = base.loc["C"].loc[daily.date].reset_index()
    if not daily.date.equals(control.date):
        raise ValueError("Unpaired design dates")
    evidence.check_daily(daily, control.date.tolist())
    gain = daily.net_eur - control.net_eur
    by_month = gain.groupby(daily.date.str[:7]).sum()
    n = int(np.ceil(.10*len(daily)))
    reference = float(control.net_eur.sum())
    print(f"Design days {len(daily)}. Adjusted {daily.use_adjustment.sum()}.")
    print(f"Net EUR {daily.net_eur.sum():,.2f} vs C {reference:,.2f}. "
          f"Gain {gain.sum():+,.2f} ({100*gain.sum()/reference:+.2f}%).")
    print(f"Mean worst {n}: {daily.net_eur.nsmallest(n).mean():,.2f} "
          f"vs {control.net_eur.nsmallest(n).mean():,.2f}. Worst {daily.net_eur.min():,.2f}.")
    print(f"Positive months {(by_month>0).sum()}/{len(by_month)}. "
          f"Excluding best month {gain.sum()-by_month.max():+,.2f}.")
    signed = daily.same_execution_signed_eur
    print(f"Signed DA with identical later execution {signed.sum():,.2f}. "
          f"DA selector effect {daily.net_eur.sum()-signed.sum():+,.2f}.")
    fixed = daily.same_execution_c_eur
    print(f"C's DA with identical later execution {fixed.sum():,.2f}. "
          f"Later rule effect {(fixed-control.net_eur).sum():+,.2f}. "
          f"DA effect versus C with trial execution {(daily.net_eur-fixed).sum():+,.2f}.")
    print(daily.da_status.value_counts().to_dict())


def design(root):
    rules, days, receipts = evidence.checked_study(root)
    base, _ = evidence.controls(root, rules, days)
    programs = evidence.control_programs(root, base, days)
    labels = [label for label, period in days.items() if period == "design"]
    history = receipt_history(root, date.fromisoformat(labels[0]), date.fromisoformat(labels[-1]))
    rows = []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for label in labels:
            tape = evidence.tape(root, receipts, "design", label)
            rate = timely_rate(date.fromisoformat(label), history)
            prepared, choice = decide(pre_auction(tape), rate, env)
            metrics, ledger = decisions.replay(tape, prepared, "base")
            verify.check_day(tape, ledger, pd.Series(metrics))
            # C has different bidding rules after DA. Isolate the selector by
            # also holding those later rules fixed and only changing DA.
            identical = metrics
            if choice["use_adjustment"]:
                signed = (tape["signed"], np.zeros((policy.N, 2)),
                          dict(da_status="signed", da_seconds=0., tail_eur=0.))
                identical, control_ledger = decisions.replay(tape, signed, "base")
                verify.check_day(tape, control_ledger, pd.Series(identical))
            c_da = programs[label]
            tail = policy.verify_da(pre_auction(tape), c_da, np.zeros((policy.N, 2)))
            fixed = (c_da, np.zeros((policy.N, 2)), dict(da_status="C", da_seconds=0., tail_eur=tail))
            c_result, c_ledger = decisions.replay(tape, fixed, "base")
            verify.check_day(tape, c_ledger, pd.Series(c_result))
            evidence.close(c_result["da_cash"], base.loc[("C", label), "da_cash"], 1.e-5)
            rows.append(dict(**metrics, **choice, same_execution_signed_eur=identical["net_eur"],
                             same_execution_c_eur=c_result["net_eur"],
                             c_da_trial_capacity_eur=c_result["capacity"],
                             c_da_trial_energy_eur=c_result["energy_cash"],
                             same_execution_capacity_eur=identical["capacity"],
                             same_execution_energy_eur=identical["energy_cash"]))
    daily = pd.DataFrame(rows)
    summarize(daily, base)
    return daily


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--daily", type=Path, help="Optional unused local CSV path")
    args = parser.parse_args()
    if args.daily and args.daily.exists():
        parser.error("Choose an unused output path")
    results = design(args.archive.resolve())
    if args.daily:
        results.to_csv(args.daily, index=False, mode="x")
