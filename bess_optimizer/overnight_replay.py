"""Replay fixed and varying overnight charge targets through the energy markets."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .activation_risk import REPEAT_FIELDS
from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction, replay_auction_day
from .day_ahead_horizon import (
    CASH_LIMITED_CARRY, GUARDED_CARRY, OVERNIGHT_MARGIN_FRACTION, RECOURSE_CARRY, RESERVE_CARRY, RESET, SCENARIO_CARRY, TIMED_CARRY,
)
from .day_ahead_study import SCENARIOS, summarize
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import available_batches, solve_benchmark
from .ida1 import BASELINE, AuctionAssumptions, scheduled_dispatch
from .market import continuous_gate
from .omie import atomic_write
from .reserve_commitment import ReserveCommitment
from .rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day

def committed_days(source, settings, asset, settlement, solver, policies):
    """Keep the planned endpoints known before trading, even when delivery comes later."""
    dates = pd.date_range(settings["first"], settings["last"])
    selected = source.loc[source["strategy"].isin(policies)].sort_values("delivery_utc")
    blocks = {}
    fields = ["date", "delivery_utc", "duration_minutes", "price_eur_mwh", "imported_mwh", "exported_mwh", "opening_soc_mwh"]
    planned_fields = ["planned_up_mw", "planned_down_mw"]
    if "repeat_call_guard" in settings.get("reserve_day_ahead_plan", {}):
        planned_fields.extend(REPEAT_FIELDS)
    for policy in policies:
        opening = asset.initial_soc_mwh
        schedule = selected.loc[selected["strategy"].eq(policy)]
        if not pd.DatetimeIndex(schedule["date"].unique()).equals(dates):
            raise ValueError("Each policy must cover the same contiguous delivery days")
        for day, group in schedule.groupby("date", sort=True):
            target = float(group["soc_mwh"].iat[-1])
            columns = fields + planned_fields if policy == RESERVE_CARRY else fields
            rows = group[columns].assign(target_soc_mwh=target).join(settlement, on="delivery_utc", validate="one_to_one")
            battery = battery_for_delivery(asset, rows)
            if (not np.isclose(battery.initial_soc_mwh, opening, atol=1e-6, rtol=0)
                    or not np.isfinite(rows[["imbalance_up", "imbalance_down"]].to_numpy()).all()):
                raise ValueError(f"{day:%Y-%m-%d}: inconsistent overnight charge or missing imbalance prices")
            plan = scheduled_dispatch((rows["exported_mwh"] - rows["imported_mwh"]).to_numpy(),
                                      rows["duration_minutes"].to_numpy() / 60, battery, solver)
            if not np.allclose(plan.soc_mwh, group["soc_mwh"], atol=1e-6, rtol=0):
                raise ValueError(f"{day:%Y-%m-%d}: day-ahead commitments differ from the recorded charge path")
            blocks[day, policy] = rows.reset_index(drop=True), battery
            opening = target
        if not np.isclose(opening, asset.target_soc_mwh, atol=1e-6, rtol=0):
            raise ValueError("Both replays must end at the shared charge target")
    return dates, blocks


def value_overnight_inventory(daily, schedule, asset, costs, *, carry_policy=GUARDED_CARRY):
    """Mark the charge carried away from the common starting level at a known forecast price."""
    forecast = schedule.loc[schedule["strategy"].eq(carry_policy)].groupby("date").agg(
        forward_median=("forward_price_eur_mwh", "median"),
        level_correction=("second_day_level_correction_eur_mwh", "first"),
    )
    if forecast.empty or not np.isfinite(forecast.to_numpy()).all():
        raise ValueError("The overnight inventory mark requires finite forecasts for every commitment")
    value_per_mwh = (forecast["forward_median"].shift(-1) + forecast["level_correction"]
                     - costs.marginal_export_eur_mwh) * asset.discharge_efficiency
    value_per_mwh.iloc[-1] = 0.
    value_per_mwh.index = pd.DatetimeIndex(value_per_mwh.index).strftime("%Y-%m-%d")
    daily = daily.sort_values("date", kind="stable")
    held_value = (daily["closing_soc_mwh"] - asset.initial_soc_mwh) * daily["date"].map(value_per_mwh)
    if held_value.isna().any():
        raise ValueError("The overnight inventory mark requires every committed delivery day")
    change = held_value - held_value.groupby(daily["strategy"]).shift(fill_value=0.)
    return daily.assign(inventory_value_change_eur=change, net_with_inventory_eur=daily["net_eur"] + change)


def replay_window(args, book):
    source = json.loads((args.horizon / "horizon_study.json").read_text(encoding="utf-8"))
    carry_policy = CASH_LIMITED_CARRY if args.cash_guard else GUARDED_CARRY
    if args.cash_guard and "cash_guard" not in source:
        raise ValueError("Prepare a horizon with the cash limit before replaying that policy")
    policies = {RESET: "reset", carry_policy: "carry"}
    if args.replan_tomorrow:
        if "two_day_scenarios" not in source:
            raise ValueError("Prepare the two-day scenario comparison before replaying those plans")
        carry_policy = RECOURSE_CARRY
        policies = {RESET: "reset", CASH_LIMITED_CARRY: "cash", SCENARIO_CARRY: "scenario", carry_policy: "carry"}
    if args.trade_timing:
        if "trade_weighted_forecast" not in source:
            raise ValueError("Prepare the trade-weighted timing comparison before replaying it")
        carry_policy = TIMED_CARRY
        policies = {RESET: "reset", CASH_LIMITED_CARRY: "cash", carry_policy: "carry"}
    if args.reserve_aware:
        if "reserve_day_ahead_plan" not in source:
            raise ValueError("Prepare day-ahead with a balancing forecast before replaying the reserve plan")
        carry_policy = RESERVE_CARRY
        policies = {CASH_LIMITED_CARRY: "cash", carry_policy: "carry"}
    asset, costs = Battery(**source["battery"]), TradingCosts(**source["costs"])
    assumptions = AuctionAssumptions(**source["auction_assumptions"])
    continuous = replace(assumptions, quote_buffer_eur_mwh=3.)
    slippage = 2.
    risk, tolerance = .10, 2.
    solver = make_solver(args.solver)
    hindsight = None
    if args.hindsight_seconds:
        hindsight = make_solver(solver[0])
        hindsight[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.hindsight_seconds

    schedule = pd.read_csv(args.horizon / "dispatch.csv", parse_dates=["date"])
    inputs = {name: getattr(args, name) for name in ("auctions", "esios", "gas")}
    hashes = {}
    for name, path in inputs.items():
        with path.open("rb") as handle:
            hashes[name] = hashlib.file_digest(handle, "sha256").hexdigest()
    auctions, esios, gas = (pd.read_csv(path) for path in inputs.values())
    for frame in (schedule, auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    settlement = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    dates, blocks = committed_days(schedule, source, asset, settlement, solver, policies)
    folds = {k: source[k] for k in ("train_end", "calibration_end")}
    folds.update(test_start=source["first"], test_end=source["last"], scenarios=SCENARIOS)
    stages, scores = {}, {}
    for market in AUCTIONS:
        stages[market], scores[market] = fit_auction(auctions, esios, gas, market, settlement, folds)
        print(f"Fitted {market} price scenarios", flush=True)

    names = archive_days(book) if book is not None else {}
    if book is not None and not set(dates).issubset(names):
        raise ValueError("Continuous prints must be archived for every delivery day in the comparison")
    history = recovery_history(settlement, auctions) if book is not None else None
    daily, orders = [], []
    replayed = {policy: [] for policy in policies}
    for day in dates:
        reference = blocks[day, next(iter(policies))][0]
        timeline = pd.DatetimeIndex(reference["delivery_utc"])
        recovery = int(timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
        tape, premiums = {}, np.zeros(2)
        if book is not None:
            tape, _ = read_tape(book, names[day], timeline, prior_session=names.get(day - pd.Timedelta(days=1)))
            premiums = recovery_premiums(history, day)
        for policy in policies:
            rows, battery = blocks[day, policy]
            planned = None
            if policy == RESERVE_CARRY:
                capacity = rows[["planned_up_mw", "planned_down_mw"]].to_numpy()
                params = source["reserve_day_ahead_plan"]
                if capacity.any():
                    duty = rows[list(REPEAT_FIELDS)].to_numpy() if "repeat_call_guard" in params else None
                    planned = ReserveCommitment(capacity[:, 0], capacity[:, 1], 1, params["terminal_margin_mwh"],
                                                repeat_fractions=duty,
                                                combine_full_call=params.get("repeat_call_guard", {}).get("combine_full_call", False))
                if recovery > len(timeline) - params["recovery_quarters"]:
                    raise ValueError("The day-ahead reserve plan needs a recovery window after the continuous close")
            stack = list(replay_auction_day(rows, stages, day, battery, costs, assumptions, solver, risk, tolerance,
                                            recovery_start=recovery, planned_reserve=planned))
            replayed[policy].extend(stack)
            final = stack[-1]
            if book is not None:
                final, ledger = replay_day(rows, day, stages, tape, premiums, battery, costs, assumptions, continuous,
                                           solver, risk, tolerance, RECENT, slippage, ida1_snapshot=stack[1],
                                           recovery_start=recovery)
                replayed[policy].append(final)
                orders.extend({**order, "overnight_policy": policy} for order in ledger)
            if (not np.isclose(final["soc_mwh"].iat[-1], battery.target_soc_mwh, atol=1e-6, rtol=0)
                    or (final["deviation_mwh"].iloc[:recovery].abs() > 1e-7).any()):
                raise RuntimeError(f"{day:%Y-%m-%d}: metered delivery broke its overnight commitment or recovery window")
            net = float(final["net_eur"].sum())
            row = {"date": day.date().isoformat(), "strategy": policy, "net_eur": net,
                   "day_ahead_eur": float(stack[0]["net_eur"].sum()), "auctions_eur": float(stack[-1]["net_eur"].sum()),
                   "closing_soc_mwh": final["soc_mwh"].iat[-1], "opening_soc_mwh": battery.initial_soc_mwh,
                   "target_soc_mwh": battery.target_soc_mwh, "imbalance_mwh": float(final["deviation_mwh"].abs().sum())}
            if hindsight is not None:
                actual = rows["price_eur_mwh"].to_numpy()
                up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
                da = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
                batches = tuple(available_batches(day, timeline, stages, tape, actual, battery, assumptions,
                                                  continuous, slippage))
                solution = solve_benchmark(actual, up, down, batches, recovery, tolerance, battery, costs,
                                           assumptions.final_import_fee_eur_mwh, hindsight,
                                           fixed_day_ahead=da, fractional_lots=True)
                if solution.upper_eur < net - .02:
                    raise RuntimeError(f"{day:%Y-%m-%d}: hindsight bound excludes the {policy} replay")
                feasible = max(net, solution.feasible_eur) if solution.feasible_eur is not None else net
                row.update(hindsight_feasible_eur=feasible, hindsight_upper_eur=max(feasible, solution.upper_eur))
            daily.append(row)
        print(f"Replayed {len(policies)} charge policies through {day:%Y-%m-%d}", flush=True)

    results = value_overnight_inventory(pd.DataFrame(daily), schedule, asset, costs, carry_policy=carry_policy)
    control_policy = next(iter(policies))
    summary = summarize(results.assign(window="evaluation"), control=control_policy)["evaluation"]
    valued = summarize(results.assign(window="evaluation", net_eur=results["net_with_inventory_eur"]),
                       control=control_policy)["evaluation"]
    for policy, metrics in valued.items():
        summary[policy]["worst_10pct_with_inventory_eur"] = metrics["worst_10pct_eur"]
    if hindsight is not None:
        for policy, rows in results.groupby("strategy"):
            summary[policy].update(hindsight_feasible_eur=float(rows["hindsight_feasible_eur"].sum()),
                                   hindsight_upper_eur=float(rows["hindsight_upper_eur"].sum()))
    report = {**folds, "days": len(dates), "continuous": book is not None, "solver": solver[0], "summary": summary,
              "hindsight_seconds": args.hindsight_seconds, "recovery_window": "after last continuous close",
              "starting_and_final_soc_mwh": asset.initial_soc_mwh, "carry_policy": carry_policy,
              "overnight_margin_fraction": source.get("overnight_margin_fraction", OVERNIGHT_MARGIN_FRACTION)}
    if args.cash_guard or args.replan_tomorrow or args.trade_timing or args.reserve_aware:
        report["cash_risk_budget_eur"] = source["cash_guard"]["daily_budget_eur"]
    if args.replan_tomorrow:
        report["two_day_scenarios"] = source["two_day_scenarios"]
    if args.trade_timing:
        report["trade_weighted_forecast"] = source["trade_weighted_forecast"]
    if args.reserve_aware:
        report["reserve_day_ahead_plan"] = source["reserve_day_ahead_plan"]
        report["control_policy"] = control_policy
    continuous_settings = None
    if args.archive is not None:
        with args.archive.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        continuous_settings = {"archive": args.archive.name, "archive_sha256": digest, "prior_session_tape": True,
                               "missing_prior_session_dates": [day.date().isoformat() for day in dates
                                                               if day - pd.Timedelta(days=1) not in names],
                               "volume_share": continuous.opposing_volume_share, "fee_eur_mwh": continuous.fee_eur_mwh,
                               "quote_buffer_eur_mwh": continuous.quote_buffer_eur_mwh, "slippage_eur_mwh": slippage}
    for policy, folder in policies.items():
        out = args.output / folder
        settings = {**folds, "market": "Energy replay with overnight commitments", "solver": solver[0],
                    "forecast_mode": "Confirmed-history auction spreads", "forecast_scores": scores,
                     "battery": source["battery"], "costs": source["costs"], "market_input_sha256": hashes,
                    "auction_stack": {"assumptions": source["auction_assumptions"], "risk_weight": risk,
                                      "max_terminal_error_mwh": tolerance, "strategies": [*reversed(STACK_LABELS), BASELINE]}}
        if continuous_settings is not None:
            settings["rolling_continuous"] = continuous_settings
            settings["auction_stack"]["strategies"].insert(0, RECENT)
        atomic_write(out / "dispatch.csv", pd.concat(replayed[policy], ignore_index=True).to_csv(index=False).encode())
        atomic_write(out / "run.json", json.dumps(settings, indent=2).encode())
    if orders:
        atomic_write(args.output / "orders.csv", pd.DataFrame(orders).to_csv(index=False).encode())
    atomic_write(args.output / "daily.csv", results.to_csv(index=False).encode())
    atomic_write(args.output / "overnight_replay.json", json.dumps(report, indent=2).encode())
    print(pd.DataFrame.from_dict(summary, orient="index").round(2).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"horizon": "runs/day_ahead_horizon_november", "output": "runs/overnight_replay_november",
             "auctions": "data/fresh/shape_holdout/omie_combined.csv", "esios": "data/fresh/shape_holdout/esios_combined.csv",
             "gas": "data/fresh/shape_holdout/mibgas_combined.csv"}
    for key, path in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--archive", type=Path, help="Replay continuous intraday with an OMIE trade archive")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--cash-guard", action="store_true", help="Replay the horizon's cash-limited carry candidate")
    policy.add_argument("--replan-tomorrow", action="store_true", help="Replay the matched two-day scenario policies")
    policy.add_argument("--trade-timing", action="store_true", help="Replay the trade-weighted timing experiment")
    policy.add_argument("--reserve-aware", action="store_true", help="Carry planned aFRR headroom through the first intraday auction")
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    parser.add_argument("--hindsight-seconds", type=float, default=0., help="Solver budget per conditional hindsight benchmark")
    args = parser.parse_args()
    if args.output.resolve() == args.horizon.resolve() or not np.isfinite(args.hindsight_seconds) or args.hindsight_seconds < 0:
        parser.error("Use a separate output directory and a finite nonnegative benchmark time limit")
    with (ZipFile(args.archive) if args.archive is not None else nullcontext()) as book:
        replay_window(args, book)


if __name__ == "__main__":
    main()
