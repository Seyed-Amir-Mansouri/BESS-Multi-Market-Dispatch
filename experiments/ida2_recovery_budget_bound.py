"""Attribute late-auction hindsight to trading without extra charge recovery."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import make_solver
from bess_optimizer.five_market_benchmark import LOT_MWH, build_benchmark, solve_benchmark_model
from bess_optimizer.ida1 import dispatch_after_fills
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_activation import clamp_recovery_soc
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_locked_foresight import fixed_batches, pin_orders
from experiments.ida2_robust_bound import partial_fill_bounds


CASES = {
    "ida2_only_fixed_adjustments": (True, "fixed", "ida2_only"),
    "ida2_only_reference_volume": (True, "budget", "ida2_only"),
    "both_auctions_reference_volume": (False, "budget", "both_free"),
}
METHOD_CASES = {
    "ida2_only_same_recovery_method": (True, "method", "ida2_only"),
    "both_auctions_same_recovery_method": (False, "method", "both_free"),
}
SECONDS = 4.
TOL = 1e-7


def keep_recovery(model, deviation, fixed):
    """Keep the original corrective volume in each direction and optionally each quarter."""
    deviation = np.where(np.abs(deviation) <= TOL, 0., deviation)
    if not np.isfinite(deviation).all():
        raise ValueError("The reference recovery volumes must be finite")
    late = list(model.over)
    outside = np.ones(len(deviation), dtype=bool)
    outside[late] = False
    if (deviation[outside] != 0.).any():
        raise ValueError("Reference recovery occurs outside the approved window")
    positive = np.maximum(0., deviation)
    negative = np.maximum(0., -deviation)
    if fixed:
        for t in late:
            model.over[t].fix(positive[t])
            model.under[t].fix(negative[t])
    else:
        for line, volume in ((model.over, positive), (model.under, negative)):
            budget = volume.sum()
            if budget <= TOL:
                for t in late:
                    line[t].fix(0.)
            elif late:
                model.add_component(f"{line.local_name}_reference_budget",
                                    pyo.Constraint(expr=pyo.quicksum(line.values()) <= budget + TOL))


def keep_recovery_method(model, dispatch, battery):
    """Constrain metered charge to the latest feasible ordinary recovery schedule."""
    last = len(dispatch) - 1
    late = list(model.over)
    if not late:
        return
    stages = list(model.batch.values())
    original = battery.initial_soc_mwh + np.cumsum(charge_change(dispatch, battery))
    model.recovery_below = pyo.Var(late, domain=pyo.Binary)
    model.recovery_above = pyo.Var(late, domain=pyo.Binary)
    model.recovery_method = pyo.ConstraintList()
    max_change = max(battery.import_mw * battery.charge_efficiency, battery.export_mw / battery.discharge_efficiency) / 4.
    for t in late:
        scheduled = next((stage.soc[t] for stage in reversed(stages) if t in stage.soc), original[t])
        # If nominal SOC is beyond the reachable interval, no later schedule
        # can eliminate that gap. Clipping each prefix gives the smallest
        # required correction up to that quarter, which matches the backward repair.
        clamp_recovery_soc(model.recovery_method, scheduled, model.soc[t], model.recovery_below[t],
                           model.recovery_above[t], battery, (last - t) / 4., max_change)


def verify_recovery_method(model, dispatch, battery, solver, recovery):
    committed = dispatch.copy()
    for auction in model.batch.values():
        for t in auction.contract:
            committed[t] += LOT_MWH * (round(pyo.value(auction.sell[t])) - round(pyo.value(auction.buy[t])))
    actual = dispatch_after_fills(committed, np.full(len(dispatch), .25), battery, solver, recovery)
    repaired = np.array([pyo.value(model.discharge[t] - model.charge[t]) for t in model.period])
    np.testing.assert_allclose(repaired, actual.exported_mwh - actual.imported_mwh, atol=1e-6, rtol=0.)


def validate_matched_prior(args, study, fixed):
    prior = read_json(args.attribution / "value_attribution.json")
    if prior["dates"] != [args.start, args.end] or any(prior[key] != value for key, value in study.contract.items()):
        raise ValueError("Use the unrestricted attribution for the same dates, asset settings and archives")
    rows = pd.read_csv(args.attribution / "daily.csv").set_index("date")
    if rows.index.tolist() != study.dates.strftime("%Y-%m-%d").tolist():
        raise ValueError("Unrestricted attribution requires one row per delivery day")
    np.testing.assert_allclose(rows["reference_eur"], fixed["net_eur"], atol=.02, rtol=0.)
    return rows


def solve_window(study, day, schedule, battery, original, opportunities, solver, prior, cases):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    batches = fixed_batches(study, day, timeline, opportunities)
    prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    dispatch = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    recovery = recovery_index(timeline)
    deviation = original["deviation_mwh"].to_numpy()
    reference = float(original["net_eur"].sum())
    report = {"date": day.strftime("%Y-%m-%d"), "reference_eur": reference,
              "reference_import_adjustment_mwh": float(np.maximum(0., -deviation).sum()),
              "reference_export_adjustment_mwh": float(np.maximum(0., deviation).sum())}
    for mode, (hold_later, method, broader) in cases.items():
        model = build_benchmark(prices, up, down, batches, recovery, TOLERANCE_MWH, battery, study.costs,
                                study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=dispatch)
        pin_orders(model, 0, Market.IDA1, original)
        if hold_later:
            pin_orders(model, 2, Market.IDA3, original)
        partial_fill_bounds(model, schedule, original, battery, recovery)
        if method == "method":
            keep_recovery_method(model, dispatch, battery)
        else:
            keep_recovery(model, deviation, method == "fixed")
        model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
        parent = prior[f"{broader}_upper_eur"]
        result = solve_benchmark_model(model, solver, known_upper_eur=parent)
        if method == "method" and result.feasible_eur is not None:
            verify_recovery_method(model, dispatch, battery, solver, recovery)
        lower = reference if result.feasible_eur is None else max(reference, result.feasible_eur)
        upper = min(parent, result.upper_eur)
        if upper < lower - .02:
            raise ValueError(f"{day:%Y-%m-%d}: {mode} bound excludes a recorded or feasible settlement")
        # Account for the saved feasible reference when a solve times out.
        upper = max(lower, upper)
        report[f"{mode}_lower_eur"] = lower
        report[f"{mode}_upper_eur"] = upper
        report[f"{mode}_feasible"] = result.feasible_eur is not None
    pairs = list(zip(list(cases)[:-1], list(cases)[1:], strict=True))
    for small, big in pairs:
        if report[f"{big}_upper_eur"] < report[f"{small}_lower_eur"] - .02:
            raise ValueError(f"{day:%Y-%m-%d}: {big} excludes a more constrained feasible settlement")
        report[f"{big}_lower_eur"] = max(report[f"{big}_lower_eur"], report[f"{small}_lower_eur"])
        report[f"{small}_upper_eur"] = min(report[f"{small}_upper_eur"], report[f"{big}_upper_eur"])
    return report


def gains(table, cases):
    return {case: [float((table[f"{case}_{suffix}_eur"] - table["reference_eur"]).sum())
                   for suffix in ("lower", "upper")] for case in cases}


def run(args):
    if not args.start <= args.end <= HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep the historical diagnostic outside the reserved window")
    if args.start > DESIGN_END and args.benchmark is None:
        raise ValueError("Use the linked benchmark for the later diagnostic")
    cases = METHOD_CASES if args.same_recovery_method else CASES
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    prior = validate_matched_prior(args, study, fixed)
    linked = linked_benchmark(args.benchmark, study, known) if args.benchmark else None
    solver = make_solver(args.solver)
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = SECONDS
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    rows = []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, original, battery, opportunities)
        if abs(original["net_eur"].sum() - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the fixed four-auction settlement")
        rows.append(solve_window(study, day, schedule, battery, original, opportunities, solver, prior.loc[label], cases))
        if (day - study.dates[0]).days % 14 == 0 or day == study.dates[-1]:
            print(f"Bounded late-auction gains with existing recovery through {label}", flush=True)
    daily = pd.DataFrame(rows)
    total = gains(daily, cases)
    base = float(daily["reference_eur"].sum())
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "reference_eur": base, "linked_four_market_hindsight_eur": linked, "uses_unavailable_prices": True,
               "attribution_sha256": fingerprint(args.attribution / "daily.csv"), "extra_profit_eur": total,
               "monthly_extra_profit_eur": {month: gains(records, cases) for month, records in daily.groupby(daily["date"].str[:7])}})
    write_json(args.output / "forecasts.json", audits)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    for name, (low, high) in total.items():
        print(f"{name}: {low:,.2f} to {high:,.2f} EUR extra")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output", "attribution"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (*MARKET_INPUT_DEFAULTS, "benchmark"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--same-recovery-method", action="store_true")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
