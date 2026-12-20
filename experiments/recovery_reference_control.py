"""Portfolio bounds when only the timing of the control's restoration changes."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_cohort as cohort
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_dispatch as repair
from experiments import recovery_dispatch_study as baseline
from experiments import recovery_reference_market as book
from experiments import recovery_reference_model as model


ETA = .95
ROOT = cohort.ROOT/"portfolio-reference-v1"
OUT = cohort.OUT/"reference-recovery-v1"


def exposure(fraction, duty, own_margin, other_margin):
    """Bound a directional closing error in stored MWh under the original guard.

    Let v be signed nominal end minus target, positive towards this side.
    Each full call and the duty-weighted sum of all calls are separately
    bounded by own_margin - v. After normalizing to one, the largest
    realized sum is a fractional knapsack. Maximize over the two endpoints
    of the admissible v interval and drop all countervailing activation.
    """
    if (fraction.shape != duty.shape or not np.isfinite([fraction, duty]).all()
            or np.min([fraction, duty]) < 0. or np.max([fraction, duty]) > 1.
            or min(own_margin, other_margin) < 0.):
        raise ValueError("Invalid activation limits")
    ratio = np.divide(fraction, duty, out=np.full_like(fraction, np.inf, dtype=float), where=duty > 0.)
    best, budget = 0., 1.
    for t in np.argsort(-ratio):
        size = min(1., budget/duty[t]) if duty[t] else 1.
        best += fraction[t]*size
        budget = max(0., budget-duty[t]*size)
    return max(own_margin, (own_margin+other_margin)*best-other_margin)


def extra(tape):
    """Maximum uplift from relaxing the five-slot late clamp to one-way timing."""
    if not book.clocks(tape)[1]:
        return 0.
    target = np.clip(tape["endpoints"][1], 0., 40.)
    rates = tape["imbalance"][-5:]
    if not np.isfinite(rates).all():
        raise ValueError("Invalid settlement")
    margins = [min(2., target), min(2., 40.-target)]
    result = []
    for side in (0, 1):
        mwh = exposure(tape["activation"][:91, side], tape["duty"][:91, side],
                       margins[side], margins[1-side])
        # A downward activation causes an upward correction and conversely.
        price = rates[:, 1-side]
        slopes = np.r_[price/ETA, (price-5.)*ETA]
        result.append(mwh*np.ptp(slopes))
    return max(result)


def perfect_da(env, tape):
    initial, target = tape["endpoints"]
    with gp.Model(env=env) as mip:
        mip.Params.Threads = 1
        mip.Params.MIPGap = 0.
        mip.Params.MIPGapAbs = .001
        mip.Params.TimeLimit = 1.
        mip.Params.FeasibilityTol = 1e-9
        mip.Params.IntFeasTol = 1e-9
        p = model.program(mip, initial)
        mip.addConstr(p.soc[-1] == target)
        money = gp.quicksum(float(px)*p.net(t) for t, px in enumerate(tape["da_price"]))
        mip.setObjective(money-5.*gp.quicksum(p.sell)-.0407*gp.quicksum(p.buy), gp.GRB.MAXIMIZE)
        mip.optimize()
        if not mip.SolCount or mip.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
            raise ValueError("Missing feasible day-ahead dispatch")
        plan = np.array([p.net(t).getValue() for t in range(96)])
        plan[abs(plan) < 1e-8] = 0.
        soc = book.policy.trajectory(plan, tape["endpoints"])
        value = float(book.policy.cash(tape["da_price"], plan))
        if (min(soc) < -1e-6 or max(soc) > 40.000001 or abs(soc[-1]-target) > 1e-6
                or abs(value-mip.ObjVal) > 1e-4):
            raise ValueError("Day-ahead charge or cash mismatch")
        return plan, value


def protected(tape, plan):
    """Conservative lower witness. No IDA, at most seven MW-quarters per direction."""
    quote, filled, payments = book.capacity_menu(tape)
    risk = book.policy.margin(plan, tape["endpoints"])
    # Preserve every nominal SOC through the full day, including the tail.
    soc = book.policy.trajectory(plan, tape["endpoints"])
    risk[-1] = np.minimum(risk[-1], [soc[91:].min(), 40.-soc[91:].max()])
    power = book.policy.power_room(plan)
    bids = np.zeros((96, 2), dtype=int)
    for j in (0, 1):
        spare = np.minimum.accumulate(risk[::-1, j])[::-1]
        sizes = np.floor(np.minimum.reduce((power[:91, j], spare*4.*ETA, np.full(91, 7.)))+1e-7).astype(int)
        # Keep the original posted q25 quote, excluding floor corrections.
        allowed = np.round(tape["cap_forecast"][:91, j, 3], 2) == quote[:91, j]
        scores = np.where((np.arange(8) <= sizes[:, None]) & allowed[:, None], payments[:, j, :8], 0.)
        scores[bids[:91].any(axis=1)] = 0.
        if scores.max() > 0.:
            t, size = np.unravel_index(scores.argmax(), scores.shape)
            bids[t, j] = size
    awards, paid = book.replay.auction(tape, bids, quote)
    t, j = np.indices((91, 2))
    book.verify.same(awards[:91], filled[t, j, bids[:91]], "awards")
    book.verify.same(paid[:91], payments[t, j, bids[:91]], "price")
    # Independent all-up and all-down trajectories enclose no-call and partial cases.
    for side, sign in ((0, 1.), (1, -1.)):
        extreme = book.policy.trajectory(plan+sign*bids[:, side]*.25, tape["endpoints"])
        if (extreme.min() < -1e-6 or extreme.max() > 40.000001 or
                abs(extreme[-1]-tape["endpoints"][1]) > 2.000001):
            raise ValueError("Original single or repeated call protection failed")
    book.policy.free(plan, tape["endpoints"], bids)
    return quote, bids, awards, paid


def portfolio(env, tape, plan):
    day = book.clocks(tape)[0]
    timeline = pd.DatetimeIndex(book.Market.DAY_AHEAD.periods(day))
    quote, bid, awards, paid = protected(tape, plan)
    energy = book.energy_quotes(tape, timeline, plan, awards)
    zero = np.zeros_like(awards)
    led, _ = book.replay.meter(tape, plan, awards, energy, zero)
    blank = np.zeros(96)
    led.update(da=plan, cap_bid=bid, cap_quote=quote, cap_win=awards, capacity=paid, energy_quote=energy,
               ida2_bid=blank, ida2_price=blank, ida2=blank, ida3_bid=blank, ida3_price=blank, ida3=blank,
               position=plan, manual_initial=zero, manual_bid=zero, manual_price=zero, manual_calls=zero,
               da_cash=plan*tape["da_price"], ida2_cash=blank, ida3_cash=blank)
    money = {k: float(led[k].sum()) for k in ("da_cash", "capacity", "energy_cash", "imbalance_cash", "costs")}
    row = pd.Series(dict(**money, scenario="no_manual", net_eur=sum(money.values()), activated_mwh=led["delivered"].sum(),
                         manual_mwh=0., recovery_mwh=abs(led["deviation"]).sum(), ida2_cash=0., ida3_cash=0., scheduled_cash=0.))
    # No DA cash budget applies to this benchmark. Use the independent
    # meter only, without imposing the coordinated trial's scenario limit.
    book.verify.check_meter(tape, led, row)
    window = repair.Window(led["soc"][90], tape["endpoints"][1], plan[91:])
    prices = tape["imbalance"][91:]
    old = repair.late(window)
    best, value, _ = repair.oracle(window, prices, env)
    fixed = row.net_eur-sum(repair.settlement(window, led["exported"][91:]-led["imported"][91:], prices))
    details = pd.DataFrame(dict(date=tape["date"], da_mwh=plan, bid_up=bid[:, 0], bid_down=bid[:, 1],
                                award_up=awards[:, 0], award_down=awards[:, 1], late_mwh=np.r_[np.zeros(91), old],
                                hindsight_mwh=np.r_[np.zeros(91), best]))
    return fixed+sum(repair.settlement(window, old, prices)), fixed+value, details


def run(output):
    cohort.require_local_execution()
    started = perf_counter()
    rows, prior = cohort.inputs()
    frozen = prior[prior.strategy == "A"].set_index("date")
    groups = dict(tuple(rows.groupby("date")))
    proofs, ledgers = [], []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for segment in ("design", "rolling"):
            for day, tape in inputs.load_all(segment):
                old = frozen.loc[day]
                previous = groups[day]
                recovery, _ = baseline.evaluate(previous, env)
                book.verify.same(old.net_eur, recovery["baseline_eur"], "old net")
                if bool(old.reserve_access) != book.clocks(tape)[1]:
                    raise ValueError("Access mismatch")
                plan, value = perfect_da(env, tape)
                late, oracle, trace = portfolio(env, tape, plan)
                ledgers.append(trace)
                adjustment = extra(tape)
                for branch, policy, control, attempt, increment in (
                        ("A", old.net_eur, old.net_eur, late, 0.),
                        ("restore", recovery["net_eur"], recovery["feasible_eur"], oracle, adjustment)):
                    choices = {"control trades": control, "DA only": value, "DA and capacity": attempt}
                    winner = max(choices, key=choices.get)
                    lower, upper = choices[winner], old.upper_eur+increment
                    if not np.isfinite([lower, upper]).all() or upper < lower-.02 or lower < policy-.02:
                        raise ValueError(f"{day} invalid portfolio bounds")
                    proofs.append(dict(date=day, segment=segment, branch=branch, strategy_eur=policy,
                                       lower_eur=lower, upper_eur=upper, witness=winner, da_only_eur=value,
                                       da_capacity_eur=attempt, fixed_trades_eur=control, timing_allowance_eur=increment))
    table = pd.DataFrame(proofs)
    for branch in ("A", "restore"):
        cohort.verify_development(table.loc[table.branch == branch, "date"], cohort.protocol()["development"])
    output.mkdir(parents=True, exist_ok=False)
    table.to_csv(output/"daily.csv", index=False)
    pd.concat(ledgers).to_csv(output/"witnesses.csv.gz", index=False)
    paths = [Path(m.__file__) for m in (cohort, baseline, repair, book, model, inputs)]
    paths += [Path(__file__), cohort.PROTOCOL, inputs.ROOT/"design"/"audit.json", inputs.ROOT/"rolling"/"audit.json"]
    write_json(output/"audit.json", dict(sources={str(p): fingerprint(p) for p in paths},
                                         outputs={p.name: fingerprint(p) for p in output.iterdir()},
                                         solver=list(gp.gurobi.version()), seconds=perf_counter()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
