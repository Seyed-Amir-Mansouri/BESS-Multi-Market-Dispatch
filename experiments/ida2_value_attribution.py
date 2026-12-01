"""Separate IDA2, IDA3, and late charge recovery in protected hindsight."""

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
from bess_optimizer.five_market_benchmark import build_benchmark, solve_benchmark_model
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from experiments.auction_timing_carry import HISTORICAL_END, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_locked_foresight import fixed_batches, pin_orders
from experiments.ida2_robust_bound import partial_fill_bounds


LOCKS = {
    "recovery_only": ((1, Market.IDA2), (2, Market.IDA3)),
    "ida2_only": ((2, Market.IDA3),),
    "ida3_only": ((1, Market.IDA2),),
}


def gain_range(candidate, reference, *, nested=False):
    """Subtract two maximization intervals without confusing incumbent and upper bound."""
    low, high = candidate[0] - reference[1], candidate[1] - reference[0]
    return [max(0., low), max(0., high)] if nested else [low, high]


def solve_window(study, day, schedule, battery, original, opportunities, solver):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    batches = fixed_batches(study, day, timeline, opportunities)
    prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    dispatch = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    recovery = recovery_index(timeline)
    actual = float(original["net_eur"].sum())
    solved = {}
    for label, locks in LOCKS.items():
        model = build_benchmark(prices, up, down, batches, recovery, TOLERANCE_MWH, battery, study.costs,
                                study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=dispatch)
        pin_orders(model, 0, Market.IDA1, original)
        for batch, market in locks:
            pin_orders(model, batch, market, original)
        partial_fill_bounds(model, schedule, original, battery, recovery)
        model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
        result = solve_benchmark_model(model, solver)
        incumbent = actual if result.feasible_eur is None else max(actual, result.feasible_eur)
        if result.upper_eur < incumbent - .02:
            raise ValueError(f"{day:%Y-%m-%d}: {label} excludes the reference settlement")
        solved[label] = [incumbent, max(incumbent, result.upper_eur)]
    return solved


def run(args):
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    linked = linked_benchmark(args.benchmark, study, known) if args.benchmark else None
    both_report = read_json(args.both / "protected_late_value.json")
    if (both_report["dates"] != [args.start, args.end] or both_report["days"] != len(study.dates)
            or any(both_report[key] != value for key, value in study.contract.items())
            or not both_report["optimizing_both_late_auctions"]
            or both_report["locked_markets"] != ["DA", "IDA1"]):
        raise ValueError("The protected two-auction result must match dates, settings and archives")
    both = pd.read_csv(args.both / "daily.csv").set_index("date")
    if both.index.tolist() != study.dates.strftime("%Y-%m-%d").tolist():
        raise ValueError("The two-auction result requires one row per delivery date")
    np.testing.assert_allclose(both["reference_eur"], fixed["net_eur"], atol=.02, rtol=0.)
    solver = make_solver(args.solver)
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = 4.
    forecasts, _ = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, original, battery, opportunities)
        profit = float(original["net_eur"].sum())
        if abs(profit - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the fixed forecast settlement")
        cases = solve_window(study, day, schedule, battery, original, opportunities, solver)
        old = both.loc[label]
        both_low = max(profit, old["protected_feasible_eur"])
        both_high = old["protected_upper_eur"]
        largest_floor = max(both_low, *(values[0] for values in cases.values()))
        if both_high < largest_floor - .02 or any(
                cases[case][1] < cases["recovery_only"][0] - .02 for case in ("ida2_only", "ida3_only")):
            raise ValueError(f"{label}: the nested hindsight cases disagree")
        cases["both_free"] = [largest_floor, max(both_high, largest_floor)]
        records.append({"date": label, "reference_eur": profit,
                        **{f"{case}_{suffix}_eur": value for case, values in cases.items()
                           for suffix, value in zip(("lower", "upper"), values, strict=True)}})
        if (day - study.dates[0]).days % 14 == 0 or day == study.dates[-1]:
            print(f"Separated auction value through {label}", flush=True)
    daily = pd.DataFrame(records)
    reference = float(daily.reference_eur.sum())
    totals = {case: daily[[f"{case}_lower_eur", f"{case}_upper_eur"]].sum().tolist() for case in (*LOCKS, "both_free")}
    comparisons = {
        "repair_with_all_fills_fixed": gain_range(totals["recovery_only"], [reference, reference], nested=True),
        "ida2_when_ida3_fills_fixed": gain_range(totals["ida2_only"], totals["recovery_only"], nested=True),
        "ida2_when_ida3_can_change": gain_range(totals["both_free"], totals["ida3_only"], nested=True),
        "ida3_when_ida2_fills_fixed": gain_range(totals["ida3_only"], totals["recovery_only"], nested=True),
        "ida3_when_ida2_can_change": gain_range(totals["both_free"], totals["ida2_only"], nested=True),
    }
    report = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates), "reference_eur": reference,
              "both_daily_sha256": fingerprint(args.both / "daily.csv"),
              "linked_four_market_hindsight_eur": linked, "total_profit_bounds_eur": totals,
              "incremental_values_eur": comparisons}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "value_attribution.json", report)
    for name, (low, high) in comparisons.items():
        print(f"{name}: {low:,.2f} to {high:,.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output", "both"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    if not args.start <= args.end <= HISTORICAL_END:
        parser.error("Use an existing historical replay window")
    run(args)


if __name__ == "__main__":
    main()
