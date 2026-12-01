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
from bess_optimizer.auction_stack import AUCTIONS, settle
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import make_solver
from bess_optimizer.five_market_benchmark import LOT_MWH, build_benchmark, solve_benchmark_model
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from experiments.auction_timing_carry import HISTORICAL_END, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import counterfactual_rows, day_plan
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


def trace_ida2(study, day, schedule, battery, original, model, recovery):
    """Settle the same hindsight auction fills with the normal recovery rule."""
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    position = da.copy()
    cash = np.zeros(len(da))
    ledger = {"delivery_utc": timeline}
    for batch, market in enumerate(AUCTIONS):
        block = model.batch[batch]
        filled = np.zeros(len(da))
        for i in block.contract:
            filled[i] = LOT_MWH * (pyo.value(block.sell[i]) - pyo.value(block.buy[i]))
        prices = study.stages[market][day][0]["ida_price"].reindex(timeline).to_numpy()
        prices = np.where(filled != 0., prices, 0.)
        cash += filled * prices - np.abs(filled) * study.auction.fee_eur_mwh
        cash -= np.maximum(filled, 0.) * study.costs.sale_tax(prices, market)
        position += filled
        ledger[f"{market.lower()}_hindsight_fill_mwh"] = filled
        ledger[f"{market.lower()}_reference_fill_mwh"] = original[f"{market.lower()}_filled_mwh"].to_numpy()
    normal = settle(schedule, da, position, cash, battery, study.costs, study.auction, study.solver, recovery)
    buy = np.array([pyo.value(model.under[i]) if i in model.under else 0. for i in range(len(da))])
    sell = np.array([pyo.value(model.over[i]) if i in model.over else 0. for i in range(len(da))])
    optimal_imbalance = sell * schedule["imbalance_up"].to_numpy() - buy * schedule["imbalance_down"].to_numpy()
    report = {"date": day.strftime("%Y-%m-%d"), "reference_eur": float(original["net_eur"].sum()),
              "hindsight_eur": pyo.value(model.net_eur), "hindsight_fills_normal_recovery_eur": float(normal["net_eur"].sum()),
              "reference_imbalance_eur": float(original["imbalance_eur"].sum()),
              "hindsight_imbalance_eur": float(optimal_imbalance.sum()),
              "normal_recovery_imbalance_eur": float(normal["imbalance_eur"].sum())}
    return report, pd.DataFrame({**ledger, "imbalance_hindsight_eur": optimal_imbalance, "hindsight_recovery_mwh": sell - buy,
                                 "normal_recovery_mwh": normal["deviation_mwh"], "normal_recovery_eur": normal["imbalance_eur"]})


def solve_window(study, day, schedule, battery, original, opportunities, solver, *, trace=False):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    batches = fixed_batches(study, day, timeline, opportunities)
    prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    dispatch = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    recovery = recovery_index(timeline)
    actual = float(original["net_eur"].sum())
    solved, detail = {}, None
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
        if trace and label == "ida2_only" and result.feasible_eur is not None:
            detail = trace_ida2(study, day, schedule, battery, original, model, recovery)
    return solved, detail


def write_information_probe(output, study, linked, records):
    daily = pd.DataFrame(records)
    amounts = ["delta_ida2_eur", "delta_ida3_eur", "delta_imbalance_eur", "delta_delivery_cost_eur", "delta_net_eur"]
    totals = daily.groupby("probe")[amounts].sum()
    monthly = daily.groupby(["probe", daily["date"].str[:7]])["delta_net_eur"].sum()
    report = {**study.contract, "dates": study.dates[[0, -1]].strftime("%Y-%m-%d").tolist(), "days": len(study.dates),
              "linked_four_market_hindsight_eur": linked, "uses_outcomes_unavailable_at_gate": True,
              "reference_eur": float(daily.drop_duplicates("date")["original_net_eur"].sum()),
              "gains_by_probe_eur": totals.to_dict(orient="index"),
              "monthly_net_gains_eur": {name: rows.droplevel(0).to_dict() for name, rows in monthly.groupby(level=0)}}
    atomic_write(output / "information_probe_daily.csv", daily.to_csv(index=False).encode())
    write_json(output / "information_probe.json", report)
    print(totals.round(2).to_string())


def run(args):
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    linked = linked_benchmark(args.benchmark, study, known) if args.benchmark else None
    if not args.information_probe:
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
    dates = pd.DatetimeIndex([pd.Timestamp(args.trace_day)]) if args.trace_day else study.dates
    forecasts, _ = forecast_months(replace(study, dates=dates), adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for day in dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, original, battery, opportunities)
        profit = float(original["net_eur"].sum())
        if abs(profit - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the fixed forecast settlement")
        if args.information_probe:
            daily, _ = counterfactual_rows(study, day, schedule, battery, original, opportunities)
            records.extend(daily)
            if (day - study.dates[0]).days % 14 == 0 or day == study.dates[-1]:
                print(f"Checked the value of knowing IDA2 outcomes through {label}", flush=True)
            continue
        cases, trace = solve_window(study, day, schedule, battery, original, opportunities, solver, trace=bool(args.trace_day))
        if args.trace_day:
            if trace is None:
                raise ValueError(f"{label}: no feasible IDA2 hindsight schedule to resettle")
            summary, ledger = trace
            write_json(args.output / f"trace_{label}.json", {**study.contract, **summary})
            atomic_write(args.output / f"trace_{label}.csv", ledger.to_csv(index=False).encode())
            print(summary, flush=True)
            return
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
    if args.information_probe:
        write_information_probe(args.output, study, linked, records)
        return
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
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--both", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace-day")
    mode.add_argument("--information-probe", action="store_true")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    if not args.start <= args.end <= HISTORICAL_END:
        parser.error("Use an existing historical replay window")
    if args.trace_day and not args.start <= args.trace_day <= args.end:
        parser.error("The trace day must be within the matched comparison")
    if not args.information_probe and args.both is None:
        parser.error("Provide the matching protected two-auction comparison with --both")
    run(args)


if __name__ == "__main__":
    main()
