"""Replay alternate correlated price paths from verified similar days."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_adaptation import MINIMUM_DAYS, available_error_days
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import read_control, score, source_fingerprint, target_checks
from experiments.auction_timing_neighborhood import code_fingerprint as neighbor_fingerprint, neighbor_paths


POLICIES = ("correlated_neighbors", "median_neighbors")


def scenario_curves(day, quarters, context, fixed, history):
    closest, details = neighbor_paths(day, quarters, context, fixed, history, ("nearest_neighbors",))
    nearest = closest["nearest_neighbors"]
    if nearest is fixed:
        return dict.fromkeys(POLICIES, fixed), details
    observed, issues, profiles = history
    days = available_error_days(day, observed, issues)
    same = days[(days.day_of_week >= 5) == (day.day_of_week >= 5)]
    if len(same) >= MINIMUM_DAYS:
        days = same
    past, today = profiles.loc[days].to_numpy(), profiles.loc[day].to_numpy()
    valid = np.isfinite(past).all(axis=0) & np.isfinite(today)
    width = np.maximum(250., np.quantile(past[:, valid], .85, axis=0) - np.quantile(past[:, valid], .15, axis=0))
    distance = np.mean(((past[:, valid] - today[valid]) / width) ** 2, axis=1)
    weight_score = -2. * distance - (day - days).days.to_numpy() / 14.
    probability = np.exp(weight_score - weight_score.max())
    prices = observed.loc[days].to_numpy()[:, quarters]
    probability /= probability.sum()
    median = []
    for column in range(len(quarters)):
        order = np.argsort(prices[:, column], kind="stable")
        median.append(prices[order[np.searchsorted(np.cumsum(probability[order]), .5)], column])
    median = np.asarray(median)
    expected = context.mean(axis=0)
    median_paths = context + .55 * ((median - np.median(median)) - (expected - np.median(expected)))
    start = int(len(quarters) * .2)
    rank = np.argsort(expected)
    low, high = rank[:start], rank[-start:]
    analog_spread = prices[:, high].mean(axis=1) - prices[:, low].mean(axis=1)
    context_spread = context[:, high].mean(axis=1) - context[:, low].mean(axis=1)
    analog_order = np.argsort(analog_spread, kind="stable")
    count = len(context)
    sampled = np.searchsorted(np.cumsum(probability[analog_order]), (np.arange(count) + .5) / count)
    sampled = prices[analog_order[sampled]]
    base = context[np.argsort(context_spread, kind="stable")]
    correlated = nearest.mean(axis=0) + .65 * (base - base.mean(axis=0)) + .35 * (sampled - sampled.mean(axis=0))
    return {"correlated_neighbors": correlated, "median_neighbors": median_paths}, details


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + source_fingerprint().encode() + neighbor_fingerprint().encode()).hexdigest()


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != list(args.policies)
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark):
            raise ValueError("Use a frozen development selection and the matched benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, timing = [], []
    for day in study.dates:
        schedule, battery = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        local = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        quarters = np.asarray(local.hour * 4 + local.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarters, context, history)
        curves, audit = scenario_curves(day, quarters, context, fixed, history)
        timing.append(audit)
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
        market = market_opportunities(study, day, schedule, battery)
        for policy in args.policies:
            started = perf_counter()
            paths = curves[policy]
            plan = day_dispatch(study, schedule, battery, costs, hours, paths, stock)
            offers = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, offers, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, offers, result, battery, market)
            profit = float(result["net_eur"].sum())
            records.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "net_eur": profit,
                            "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()), **execution,
                            **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum()) for m in AUCTIONS}})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {day:%Y-%m-%d}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "matched_days": timing})
    write_json(args.output / "timing_scenarios_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "selection": selection, "solver": study.solver[0], "submission_audit": "partial_fill_extrema",
               "perfect_foresight_eur": bounds, "results": metrics, "targets": targets})
    for name in args.policies:
        row = metrics[name]
        print(f"{name}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "auctions", "esios", "gas", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--policies", nargs="+", choices=POLICIES, default=POLICIES)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
