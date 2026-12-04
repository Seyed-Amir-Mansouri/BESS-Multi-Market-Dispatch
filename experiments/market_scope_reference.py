"""Bound hindsight with the same market permissions as each challenger replay."""

import argparse
import json
import logging
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.activation_risk import repeat_call_fractions
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS, solve_benchmark_model
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import afrr_capacity_times
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import DeliveryDay, linked_model, verify_linked_delivery
from bess_optimizer.rolling_continuous import archive_days, read_tape
from experiments.annual_market_availability import ROOT as HISTORICAL, reserve_inputs
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forecast_calibration_reference import common_batches
from experiments.forecast_calibration_study import load_prepared
from experiments.market_scope_replay import CASH, PLAN, recovery_start, scope_inputs
from experiments.market_scope_tape import MainlandArchive


BLOCK_DAYS = 2
TOLERANCE_EUR = .02


def build_days(case, plans, dates, available, settings, stages, observed):
    battery = Battery(**settings["battery"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    dates_with_reserve = pd.DatetimeIndex(pd.to_datetime([label for label in dates if available.at[label, "afrr_available"]]))
    if case == "C" and len(dates_with_reserve):
        quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
        quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
        pilot, _, clearings = reserve_inputs(dates_with_reserve, quotes.set_index("delivery_utc"))
    days = []
    with ZipFile(HISTORICAL / "continuous.zip") if case == "B" else nullcontext() as book:
        sessions = archive_days(book) if book is not None else {}
        mainland = MainlandArchive(book) if book is not None else None
        for label in dates:
            day, plan = pd.Timestamp(label), plans[label]
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            recovery = recovery_start(timeline, available.at[label, "afrr_available"])
            tape, reserve = {}, None
            if case == "B":
                tape, _ = read_tape(mainland, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
            if case == "C" and day in dates_with_reserve:
                books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
                menu = capacity_menus(timeline, books, clearings[day].set_index(["delivery_utc", "direction"]),
                                      np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery)
                repeats = repeat_call_fractions(pilot.activation_history, timeline)
                if repeats is None:
                    raise ValueError(f"{label}: missing causal repetition history")
                reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu, *pilot.profiles[label],
                                       pilot.energy_limits, False, False, 2., repeat_fractions=repeats,
                                       combine_full_call=True, mode_specific_efficiency=True)
            prices = plan.price_eur_mwh.to_numpy()
            batches = common_batches(day, timeline, stages, tape, prices, battery, auction, continuous)
            days.append(DeliveryDay(day, prices, plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(), batches, recovery,
                                    plan.opening_soc_mwh.iat[0], plan.target_soc_mwh.iat[-1],
                                    observed.loc[(label, False), "net_eur"], joint_reserve=reserve))
    return days, battery, auction.final_import_fee_eur_mwh


def cash_incumbent(model, days, battery, costs, fee, solver):
    solution = solve_benchmark_model(model, solver, known_upper_eur=np.inf)
    if solution.feasible_eur is None:
        return None
    verify_linked_delivery(model, days, battery, costs, fee)
    components = {f"cash_{market}": sum(pyo.value(day.market_cash[market]) for day in model.day.values())
                  for market in MARKET_CASH_FIELDS}
    if abs(sum(components.values()) - solution.feasible_eur) > TOLERANCE_EUR:
        raise ValueError("The feasible schedule must reconcile market cash to its objective")
    return components


def solve_window(days, observed, battery, costs, fee, solver, seconds, left, right):
    shared = (days, (0., battery.usable_mwh), battery, costs, fee, 2., solver)
    fixed = linked_model(*shared)
    selected = observed
    candidate = cash_incumbent(fixed, days, battery, costs, fee, solver)
    if candidate is not None and sum(candidate.values()) > sum(selected.values()):
        selected = candidate
    if candidate is None or any(day.joint_reserve is not None for day in days):
        energy = [replace(day, batches=()) for day in days]
        shortcut = linked_model(energy, *shared[1:])
        candidate = cash_incumbent(shortcut, energy, battery, costs, fee, solver)
        if candidate is not None and sum(candidate.values()) > sum(selected.values()):
            selected = candidate
    relaxation = linked_model(*shared, opening_mark=left, closing_mark=right)
    bound = solve_benchmark_model(relaxation, solver, known_upper_eur=np.inf).upper_eur
    if not np.isfinite(bound):
        solver[1].options["TimeLimit"] = seconds * 3
        try:
            bound = solve_benchmark_model(relaxation, solver).upper_eur
        finally:
            solver[1].options["TimeLimit"] = seconds
    mark = (right or 0.) * days[-1].closing_mwh - (left or 0.) * days[0].opening_mwh
    feasible = sum(selected.values())
    if bound < feasible + mark - TOLERANCE_EUR:
        raise ValueError(f"{days[0].date:%Y-%m-%d}: priced hindsight bound excludes feasible cash")
    return selected, max(bound, feasible + mark)


def run(args):
    spec, plans, available, dispatch = scope_inputs(args.period)
    first, last = spec["dates"]
    if (args.case not in spec["cases"] or args.case == "D" or not first <= args.start <= args.end <= last
            or (pd.Timestamp(args.start) - pd.Timestamp(first)).days % BLOCK_DAYS
            or (args.end != last and (pd.Timestamp(args.end) - pd.Timestamp(first)).days % BLOCK_DAYS != BLOCK_DAYS - 1)):
        raise ValueError("Select complete two-day blocks inside the registered calendar")
    dates = list(pd.date_range(args.start, args.end).strftime("%Y-%m-%d"))
    replay_path = args.replay / "daily.csv"
    saved = json.loads((args.replay / "report.json").read_bytes())
    replay = pd.read_csv(replay_path)
    observed = replay.loc[replay.case.eq(args.case)].set_index(["date", "export_first"]).sort_index()
    orders = (False, True) if args.case == "C" else (False,)
    if (fingerprint(replay_path) != saved["daily_sha256"] or not observed.index.equals(
        pd.MultiIndex.from_product([dates, orders], names=observed.index.names)
    )):
        raise ValueError("The reference requires a complete replay on the same dates")
    settings, stages, _ = load_prepared()
    days, battery, fee = build_days(args.case, plans, dates, available, settings, stages, observed)
    costs = TradingCosts(**settings["costs"])
    solver = make_solver("gurobi")
    solver[1].options["TimeLimit"] = args.seconds
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, checkpoint = args.output / "manifest.json", args.output / "blocks.csv"
    signature = {"case": args.case, "period": args.period, "dates": [args.start, args.end], "seconds": args.seconds,
                 "replay_sha256": fingerprint(replay_path), "dispatch_sha256": fingerprint(dispatch),
                 "reference_source_sha256": fingerprint(Path(__file__)), "tape_source_sha256": fingerprint(Path("experiments/market_scope_tape.py")),
                 "plan_sha256": fingerprint(PLAN)}
    if manifest.exists() and json.loads(manifest.read_bytes()) != signature:
        raise ValueError("Resume with the original replay, code and solve limits")
    write_json(manifest, signature)
    records = pd.read_csv(checkpoint).to_dict("records") if checkpoint.exists() else []
    done = {row["first"] for row in records}

    def cut(label):
        return float(np.median(plans[label].price_eur_mwh.iloc[:16])) * battery.discharge_efficiency

    for offset in range(0, len(days), BLOCK_DAYS):
        window = days[offset:offset + BLOCK_DAYS]
        start, stop = window[0].date.date().isoformat(), window[-1].date.date().isoformat()
        if start in done:
            continue
        left = None if start == first else cut(start)
        right = None if stop == last else cut((pd.Timestamp(stop) + pd.Timedelta(days=1)).date().isoformat())
        shared = not any(day.joint_reserve is not None for day in window)
        for order in orders:
            before = perf_counter()
            if not order or not shared:
                ordered = [replace(day, joint_reserve=replace(day.joint_reserve, export_first=True))
                           if order and day.joint_reserve is not None else day for day in window]
                index = [(day.date.date().isoformat(), order) for day in window]
                cash = observed.loc[index, CASH].sum().to_dict()
                components, bound = solve_window(ordered, cash, battery, costs, fee, solver, args.seconds, left, right)
            records.append({"first": start, "last": stop, "export_first": order, "feasible_eur": sum(components.values()),
                            "priced_upper_eur": bound, "opening_mark": left, "closing_mark": right,
                            "opening_mwh": window[0].opening_mwh, "closing_mwh": window[-1].closing_mwh,
                            "solve_seconds": perf_counter() - before, **components})
        done.add(start)
        atomic_write(checkpoint, pd.DataFrame(records).to_csv(index=False).encode())
        if len(done) % 8 == 0 or offset + BLOCK_DAYS >= len(days):
            print(f"{args.period} {args.case}: verified {len(done)} hindsight blocks through {stop}", flush=True)
    write_json(args.output / "report.json", {"blocks": len(done), "sha256": fingerprint(checkpoint)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=("continuous_long", "reserve_long", "summer"), required=True)
    parser.add_argument("--case", choices=("A", "B", "C"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0.:
        parser.error("The solve limit needs to be finite and positive")
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
