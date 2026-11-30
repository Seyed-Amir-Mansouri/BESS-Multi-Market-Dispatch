"""Bound late-auction profit with the reference's charge protection and earlier trades."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import make_solver
from bess_optimizer.five_market_benchmark import LOT_MWH, build_benchmark, solve_benchmark_model
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import HISTORICAL_END, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_locked_foresight import fixed_batches, pin_orders
from experiments.ida2_oracle_priority import bid_context


def partial_fill_bounds(model, schedule, original, battery, recovery):
    pre_ida2 = (schedule["exported_mwh"] - schedule["imported_mwh"] + original["ida1_filled_mwh"]).to_numpy()
    initial_path = battery.initial_soc_mwh + np.cumsum(charge_change(pre_ida2, battery))
    slope = min(battery.charge_efficiency, 1. / battery.discharge_efficiency)
    target = battery.target_soc_mwh
    correction_hours = (len(schedule) - recovery) / 4.
    block = model.batch
    model.one_sided_fills = pyo.ConstraintList()
    for market in (1, 2):
        auction = block[market]
        buys = 0.
        sells = 0.
        for i, initial in enumerate(initial_path):
            if i in auction.contract:
                buys += LOT_MWH * auction.buy[i]
                sells += LOT_MWH * auction.sell[i]
            if isinstance(buys, float):
                continue
            start = block[1].soc[i] if market == 2 and i in block[1].soc else initial
            low, high = 0., battery.usable_mwh
            if i == recovery - 1:
                low = max(low, target - correction_hours * battery.import_mw * battery.charge_efficiency)
                high = min(high, target + correction_hours * battery.export_mw / battery.discharge_efficiency)
            if i == len(initial_path) - 1:
                low, high = target - TOLERANCE_MWH, target + TOLERANCE_MWH
            # Filled lots cannot exceed offered lots. The smallest inventory slope therefore
            # gives necessary bounds for an order that protects its worst one-sided outcome.
            model.one_sided_fills.add(start + slope * buys <= high + 1e-7)
            model.one_sided_fills.add(start - slope * sells >= low - 1e-7)


def solve_day(study, day, schedule, battery, original, opportunities, solver, *, capture=False):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    batches = fixed_batches(study, day, timeline, opportunities)
    prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    recovery = recovery_index(timeline)
    model = build_benchmark(prices, up, down, batches, recovery, TOLERANCE_MWH, battery, study.costs,
                            study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=da)
    pin_orders(model, 0, Market.IDA1, original)
    partial_fill_bounds(model, schedule, original, battery, recovery)
    model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
    result = solve_benchmark_model(model, solver)
    examples = pd.DataFrame()
    if capture and result.feasible_eur is not None:
        published = [batch.result_at for batch in batches]
        if all(pd.notna(issue) for issue in published):
            position = da + original["ida1_filled_mwh"].to_numpy()
            features = bid_context(study, day, timeline, position, battery)
            if not features.empty:
                root = model.batch[1]
                fills = np.zeros(len(timeline))
                for period in root.contract:
                    fills[period] = LOT_MWH * (pyo.value(root.sell[period]) - pyo.value(root.buy[period]))
                examples = features.assign(date=day.strftime("%Y-%m-%d"), published_at=max(published),
                                          target_ida2_mwh=fills[timeline.get_indexer(features["delivery_utc"])])
    return result, examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--capture-targets", action="store_true")
    args = parser.parse_args()
    if not args.start <= args.end <= HISTORICAL_END:
        parser.error("Use an existing historical replay window")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    benchmark = linked_benchmark(args.benchmark, study, known) if args.benchmark else None
    solver = make_solver(args.solver)
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = 4.
    forecasts, _ = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    results, examples = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, original, battery, opportunities)
        profit = float(original["net_eur"].sum())
        if abs(profit - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the reference settlement")
        result, rows = solve_day(study, day, schedule, battery, original, opportunities, solver, capture=args.capture_targets)
        if not rows.empty:
            examples.append(rows)
        if result.upper_eur < profit - .02:
            raise ValueError(f"{label}: the bound excludes the reference")
        results.append({"date": label, "reference_eur": profit, "protected_feasible_eur": result.feasible_eur,
                        "protected_upper_eur": max(profit, result.upper_eur)})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Bounded late-auction profit through {label}", flush=True)
    daily = pd.DataFrame(results)
    reference = float(daily.reference_eur.sum())
    floor = float(daily[["reference_eur", "protected_feasible_eur"]].max(axis=1).sum())
    upper = float(daily.protected_upper_eur.sum())
    report = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
              "locked_markets": ["DA", "IDA1"], "optimizing_both_late_auctions": True, "reference_eur": reference,
              "hindsight_eur": [floor, upper], "extra_eur": [floor - reference, upper - reference],
              "linked_four_market_hindsight_eur": benchmark}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    if examples:
        atomic_write(args.output / "ida2_hindsight_examples.csv", pd.concat(examples, ignore_index=True).to_csv(index=False).encode())
    write_json(args.output / "protected_late_value.json", report)
    print(f"Extra protected hindsight for both late auctions {floor - reference:,.2f} to {upper - reference:,.2f} EUR")


if __name__ == "__main__":
    main()
