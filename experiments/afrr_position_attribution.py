"""Measure portfolio hindsight with observed auction positions held fixed."""

from dataclasses import replace
from time import perf_counter

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.five_market_benchmark import LOT_MWH, solve_benchmark_model
from bess_optimizer.market import Market
from bess_optimizer.overnight_hindsight import linked_model, verify_linked_delivery
from experiments.market_scope_replay import CASH


TOLERANCE_EUR = .02
FIXED_DA = "fixed_day_ahead"
FIXED_DA_IDA1 = "fixed_day_ahead_and_ida1"
FREE = "free_portfolio"


def pin_positions(block, batches, da_export, da_import, ida1=None):
    for t, (sell, buy) in enumerate(zip(da_export, da_import, strict=True)):
        block.da.discharge[t].fix(float(sell))
        block.da.charge[t].fix(float(buy))
    if ida1 is None:
        return
    batches_at_ida1 = [index for index, batch in enumerate(batches) if batch.market == Market.IDA1]
    lots = ida1 / LOT_MWH
    if not np.allclose(lots, np.rint(lots), rtol=0., atol=1e-6):
        raise ValueError("An observed IDA1 fill is outside the hindsight lot grid")
    if not batches_at_ida1 and not np.any(abs(lots) > 1e-6):
        return
    if len(batches_at_ida1) != 1:
        raise ValueError("The observed IDA1 position requires exactly one available auction batch")
    auction = block.batch[batches_at_ida1[0]]
    if any(t not in auction.contract for t in np.flatnonzero(abs(lots) > 1e-6)):
        raise ValueError("The observed IDA1 position contains an unavailable hindsight contract")
    for t in auction.contract:
        buy, sell = max(0, -round(lots[t])), max(0, round(lots[t]))
        if buy > auction.buy[t].ub or sell > auction.sell[t].ub:
            raise ValueError("An observed IDA1 fill exceeds the hindsight executable volume")
        auction.buy[t].fix(buy)
        auction.sell[t].fix(sell)


def solve_pinned(day, battery, costs, fee, solver, da_export, da_import, ida1, upper):
    model = linked_model([day], (0., battery.usable_mwh), battery, costs, fee, 2., solver)
    block = model.day[0]
    pin_positions(block, day.batches, da_export, da_import, ida1)
    solution = solve_benchmark_model(model, solver, known_upper_eur=upper)
    if solution.feasible_eur is None:
        return None, min(upper, solution.upper_eur)
    verify_linked_delivery(model, [day], battery, costs, fee)
    if not np.isclose(pyo.value(block.soc[len(day.prices) - 1]), day.closing_mwh, atol=1e-6, rtol=0.):
        raise ValueError("The pinned hindsight schedule changed its closing charge")
    if solution.feasible_eur > upper + TOLERANCE_EUR:
        raise ValueError("The free portfolio upper bound excludes a verified pinned schedule")
    cash = {f"cash_{market}": float(pyo.value(value)) for market, value in block.market_cash.items()}
    if set(cash) != set(CASH) or abs(sum(cash.values()) - solution.feasible_eur) > TOLERANCE_EUR:
        raise ValueError("The pinned portfolio does not reconcile market cash and net profit")
    return cash, min(upper, solution.upper_eur)


def pinned_reference(plain, reserved, free, head, ida1, battery, costs, fee, solver):
    da_export, da_import = head.exported_mwh.to_numpy(), head.imported_mwh.to_numpy()
    orders = {record["export_first"]: record for record in free}
    row_by_stage = {}
    for stage, locked in ((FIXED_DA, None), (FIXED_DA_IDA1, ida1)):
        started = perf_counter()
        normal, ordinary_bound = solve_pinned(plain, battery, costs, fee, solver, da_export, da_import, locked,
                                              min(row["upper_eur"] for row in free))
        for order, record in orders.items():
            upper = record["upper_eur"]
            candidates = [(normal, ordinary_bound)]
            if record["capacity_access"]:
                activated = replace(reserved, joint_reserve=replace(reserved.joint_reserve, export_first=order))
                candidates.append(solve_pinned(activated, battery, costs, fee, solver, da_export, da_import, locked, upper))
            witnesses = [cash for cash, _ in candidates if cash is not None]
            if not witnesses:
                raise ValueError(f"{plain.date.date()}: no independently audited pinned hindsight schedule")
            cash = max(witnesses, key=lambda value: sum(value.values()))
            bound = max(value for _, value in candidates)
            row_by_stage[stage, order] = {"date": record["date"], "stage": stage, "export_first": order, **cash,
                                          "feasible_eur": sum(cash.values()), "upper_eur": bound,
                                          "seconds": perf_counter() - started}

    for order, record in orders.items():
        fixed_ida1 = row_by_stage[FIXED_DA_IDA1, order]
        fixed_da = row_by_stage[FIXED_DA, order]
        free_row = {**record, "stage": FREE}
        for less, more in ((fixed_ida1, fixed_da), (fixed_da, free_row)):
            if less["feasible_eur"] > more["upper_eur"] + TOLERANCE_EUR:
                raise ValueError(f"{plain.date.date()}: the verified stages fail the nesting of the auction action sets")
            if less["feasible_eur"] > more["feasible_eur"]:
                more.update({key: less[key] for key in ("feasible_eur", *CASH)})
        fixed_ida1["upper_eur"] = min(fixed_ida1["upper_eur"], fixed_da["upper_eur"])
        row_by_stage[FREE, order] = free_row
    return list(row_by_stage.values())


def paired_values(rows):
    keys = ["date", "export_first"]
    lower = rows.pivot(index=keys, columns="stage", values="feasible_eur")
    upper = rows.pivot(index=keys, columns="stage", values="upper_eur")
    transitions = {"free_day_ahead": (FIXED_DA, FREE), "free_ida1": (FIXED_DA_IDA1, FIXED_DA),
                   "free_both": (FIXED_DA_IDA1, FREE)}
    results = []
    for name, (locked, free) in transitions.items():
        known = (lower[free] - upper[locked]).clip(lower=0.)
        bound = (upper[free] - lower[locked]).clip(lower=0.)
        results.append(pd.DataFrame({"transition": name, "minimum_increment_eur": known, "maximum_increment_eur": bound}))
    return pd.concat(results).reset_index()
