"""Replay the three frozen policies on one verified market-availability calendar."""

from contextlib import nullcontext
from dataclasses import replace
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.dispatch import battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, replay_market_cash
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import DeliveryDay, compare
from bess_optimizer.rolling_continuous import archive_days, read_tape, recovery_history
from experiments.forecast_coordination_study import combined_day
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.recovery_budget_study import metrics, verify_auction_replay


CASES = (("auctions", False), ("all_markets", False), ("all_markets", True))
RECOVERY_MWH = 2.
CONTINUOUS_SLIPPAGE = 2.
REFERENCE_SECONDS = 8.
REFERENCE_BLOCK_DAYS = 2
DAY = pd.Timedelta(days=1)


def reserve_only(inputs, study, day, plan, battery, actual, history):
    results, _, _, _ = reserve_day(inputs.reserve, study, day, plan, battery, actual, history,
                                  auction_scenario_policy=None, include_settled_metrics=True)
    return {case["export_first"]: case for case in results if case["case"] == "auctions_afrr"}


def replay_policy(day, label, plan, battery, study, inputs, continuous, history, tape, recovery, coverage):
    started = perf_counter()
    date = day.date().isoformat()
    asset = battery_for_delivery(battery, plan)
    afrr, trades = bool(coverage.afrr_available), bool(coverage.continuous_available)
    extras = {"variant": label, "day_ahead_only_eur": float(plan.net_eur.sum()),
              "delivery_intervals": len(plan), "day_ahead_spread_eur_mwh": float(plan.price_eur_mwh.max() - plan.price_eur_mwh.min())}
    actual = study.replay(day, plan, asset, recovery_start=recovery)
    verify_auction_replay(study, day, plan, actual, asset, recovery)
    auction_seconds = perf_counter() - started
    result = [metrics(day, RECOVERY_MWH, "auctions", actual, asset, auction_seconds, export_first=False,
                      continuous_available=False, afrr_available=False, reserve_status="outside auction scope", **extras)]
    if trades:
        energy, orders = combined_day(day, plan, asset, study, actual, continuous, inputs.reserve, history, tape, recovery, afrr)
    else:
        energy = actual
        orders = reserve_only(inputs, study, day, plan, asset, actual, history) if afrr else {}
    if afrr and set(orders) != {False, True}:
        raise ValueError(f"{date}: both reserve activation orders are required")
    combined_seconds = perf_counter() - started
    for order in (False, True):
        case = orders.get(order, {})
        if not case.get("fully_delivered", True) or case.get("status") == "unverified clearing":
            raise RuntimeError(f"{date}: reserve delivery or clearing verification failed")
        status = case.get("status", "aFRR unavailable")
        cash = case.get("settled_market_cash") or replay_market_cash(energy)
        net = float(case.get("net_eur", energy.net_eur.sum()))
        if abs(sum(cash.values()) - net) > 1e-6:
            raise ValueError(f"{date}: market contributions do not reconcile to net cash")
        physical = {field: case[field] for field in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh") if field in case}
        result.append(metrics(day, RECOVERY_MWH, "all_markets", energy, asset, combined_seconds,
                              export_first=order, net_eur=net, continuous_available=trades, afrr_available=afrr,
                              reserve_status=status, **{f"cash_{market}": value for market, value in cash.items()},
                              **physical, **extras))
    return result


def reference_day(day, plan, battery, study, inputs, continuous, tape, recovery, observed, case):
    mode, order = case
    date = day.date().isoformat()
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    prices = plan.price_eur_mwh.to_numpy()
    joint = mode == "all_markets"
    trades = tape if joint else {}
    batches = tuple(available_batches(day, timeline, study.stages, trades, prices, battery, study.auction,
                                      continuous, CONTINUOUS_SLIPPAGE if trades else 0.))
    reserve = None
    if joint and inputs.availability.at[date, "afrr_available"]:
        pilot = inputs.reserve
        books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
        menu = capacity_menus(timeline, books, inputs.clearings[day].set_index(["delivery_utc", "direction"]),
                              np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery)
        reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu, *pilot.profiles[date],
                               pilot.energy_limits, order, False, RECOVERY_MWH)
    return DeliveryDay(day, prices, plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(), batches,
                       recovery, observed["opening_soc_mwh"], observed["closing_soc_mwh"], observed["net_eur"],
                       joint_reserve=reserve)


def verify_handoffs(plans, dates, battery):
    endpoints = set()
    for variant, days in plans.items():
        if list(days) != list(dates):
            raise ValueError(f"{variant}: missing delivery date")
        opening = initial = float(days[dates[0]].opening_soc_mwh.iat[0])
        for day in dates:
            rows = days[day]
            asset = battery_for_delivery(battery, rows)
            if (not pd.DatetimeIndex(rows.delivery_utc).equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
                    or abs(asset.initial_soc_mwh - opening) > 1e-6
                    or abs(rows.soc_mwh.iat[-1] - asset.target_soc_mwh) > 1e-6):
                raise ValueError(f"{day.date()} {variant}: invalid planned delivery or overnight charge")
            opening = asset.target_soc_mwh
        endpoints.add((round(initial, 6), round(opening, 6)))
    if len(endpoints) != 1:
        raise ValueError("The policies must open and close the window at identical charge")


def replay(dates, inputs, plans, battery, study, output):
    plan_days = {variant: dict(tuple(rows.groupby("date", sort=True))) for variant, rows in plans.items()}
    verify_handoffs(plan_days, dates, battery)
    continuous = replace(study.auction, quote_buffer_eur_mwh=3.)
    history = recovery_history(inputs.imbalance, inputs.auctions)
    path = output / "daily.csv"
    saved = pd.read_csv(path) if path.exists() else None
    records, references = [], {case: [] for case in CASES}
    expected = {(variant, mode, order) for variant in plans for mode, order in CASES}
    if saved is not None and not saved.date.isin(dates.strftime("%Y-%m-%d")).all():
        raise ValueError("The checkpoint contains dates outside the reserved window")
    with ZipFile(inputs.tape_path) if inputs.tape_path else nullcontext() as book:
        sessions = archive_days(book) if book is not None else {}
        for index, day in enumerate(dates, 1):
            date = day.date().isoformat()
            coverage = inputs.availability.loc[date]
            fixed = plan_days["current"][day]
            timeline = pd.DatetimeIndex(fixed.delivery_utc)
            recovery = (len(timeline) - RECOVERY_QUARTERS if coverage.afrr_available else
                        timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            tape = {}
            if coverage.continuous_available:
                tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - DAY])
            completed = saved.loc[saved.date.eq(date)] if saved is not None else pd.DataFrame()
            if completed.empty:
                daily = [row for variant, days in plan_days.items() for row in replay_policy(
                    day, variant, days[day], battery, study, inputs, continuous, history, tape, recovery, coverage)]
                records.extend(daily)
                pending = saved.loc[saved.date.gt(date)] if saved is not None else None
                checkpoint = pd.concat([pd.DataFrame(records), pending], ignore_index=True)
                atomic_write(path, checkpoint.to_csv(index=False).encode())
            else:
                daily = completed.to_dict("records")
                if len(daily) != len(expected) or {(r["variant"], r["mode"], r["export_first"]) for r in daily} != expected:
                    raise ValueError(f"{date}: checkpoint has incomplete or duplicate policy coverage")
                for row in daily:
                    plan = plan_days[row["variant"]][day]
                    if (abs(row["opening_soc_mwh"] - plan.opening_soc_mwh.iat[0]) > 1e-6
                            or abs(row["closing_soc_mwh"] - plan.target_soc_mwh.iat[-1]) > 1e-6):
                        raise ValueError(f"{date}: checkpoint charge differs from the frozen schedule")
                records.extend(daily)
            for row in daily:
                if row["variant"] == "current":
                    case = row["mode"], row["export_first"]
                    references[case].append(reference_day(day, fixed, battery, study, inputs, continuous, tape, recovery, row, case))
            if index == 1 or index % 20 == 0 or index == len(dates):
                print(f"Verified {index}/{len(dates)} delivery dates through {date}", flush=True)
    return pd.DataFrame(records), references


def solve_references(daily, references, battery, costs, fee, output):
    solver = make_solver("gurobi")
    solver[1].options["TimeLimit"] = REFERENCE_SECONDS
    results = []
    for (mode, order), days in references.items():
        started = perf_counter()
        blocks = compare(days, REFERENCE_BLOCK_DAYS, (0., battery.usable_mwh), battery, costs, fee, RECOVERY_MWH,
                         solver, checkpoint=output / f"reference_{mode}_{order}.csv")
        nets = daily.loc[daily["mode"].eq(mode) & daily.export_first.eq(order)].groupby("variant").net_eur.sum()
        lower = max(blocks.hindsight_feasible_eur.sum(), nets.max())
        upper = blocks.priced_upper_eur.sum()
        if upper < lower - .02:
            raise ValueError("The all-window hindsight upper bound excludes a verified strategy")
        results.append({"mode": mode, "export_first": order, "opening_soc_mwh": days[0].opening_mwh,
                        "closing_soc_mwh": days[-1].closing_mwh, "hindsight_feasible_eur": lower,
                        "hindsight_upper_eur": max(lower, upper), "reference_seconds_this_run": perf_counter() - started})
    return pd.DataFrame(results)
