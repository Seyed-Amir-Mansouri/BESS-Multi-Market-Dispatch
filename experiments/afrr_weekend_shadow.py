"""Seal and issue the paired weekend aFRR headroom schedules for operator review."""

import argparse
import json
from dataclasses import replace
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import repeat_call_fractions
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, make_solver
from bess_optimizer.pilot.afrr_capture import archive_rows, observed_values
from bess_optimizer.pilot.schedule import read_schedule, utc_timestamp, verify_dispatch
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_day_ahead import plan_reserve_before_auction
from experiments.afrr_annual_replay import FALLBACK_DELAY_DAYS, LOOKBACK_DAYS, seasonal_capacity_forecast
from experiments.afrr_da_forecast_evidence import first_validation_gate
from experiments.afrr_execution_lock import DEFAULT as EXECUTION, verify as verify_execution
from experiments.afrr_prospective_lock import verify as verify_parent
from experiments.afrr_shadow_headroom import verified_control, visible_call_history
from experiments.afrr_weekend_headroom import WEEKEND_TAIL, weekend_planning_forecasts
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.pilot_da_challenger import checked_package


LOCK = Path("docs/afrr-weekend-headroom-lock.json")
PARENT = Path("docs/afrr-prospective-recipe-lock.json")
STUDY = Path("runs/afrr_annual_backfill/report-weekend-headroom-full-year-v1/report.json")
PLANNING_SECONDS = 6.


def signature(earlier_model, study):
    recipe = verify_parent(PARENT, earlier_model)
    verify_execution(EXECUTION, PARENT)
    history = json.loads(study.read_bytes())
    if (history["first_delivery"] != "2025-11-01" or history["last_delivery"] != "2026-10-31"
            or len(history["replayed_dates"]) != 301 or len(history["new_valuation_dates"]) != 80 or not history["matched_hindsight"]):
        raise ValueError("Seal this challenger using the verified year of paired historical replays")
    cases = {(row["policy"], row["export_first"]): row for row in history["cases"]}
    for order in (False, True):
        ordinary, tail = cases["coordinated", order], cases[WEEKEND_TAIL, order]
        if (tail["net_eur"] <= ordinary["net_eur"] or tail["worst_day_eur"] < ordinary["worst_day_eur"]
                or tail["worst_decile_eur"] < ordinary["worst_decile_eur"] or tail["missed_days"]):
            raise ValueError("The historical tail candidate failed the net cash, downside or delivery check")
    paths = (Path(__file__), Path("experiments/afrr_weekend_headroom.py"), Path("experiments/afrr_annual_replay.py"),
             Path("experiments/afrr_weekend_replay.py"), Path("experiments/afrr_annual_report.py"),
             Path("bess_optimizer/balancing.py"), Path("bess_optimizer/forecast.py"), Path("bess_optimizer/market.py"))
    return {"kind": "paired_weekend_headroom_shadow_research", "window": recipe["window"],
            "first_gate_utc": first_validation_gate().isoformat(), "parent_recipe_sha256": fingerprint(PARENT),
            "parent_execution_sha256": fingerprint(EXECUTION), "historical_study_sha256": fingerprint(study),
            "sources": {file.as_posix(): fingerprint(file) for file in paths}, "planning_seconds": PLANNING_SECONDS,
            "comparison": ["seasonal_coordination", WEEKEND_TAIL], "capacity_history_lookback_days": LOOKBACK_DAYS,
            "capacity_history_delay_days": FALLBACK_DELAY_DAYS, "scope": "operator_review",
            "downstream_scope": "Day-ahead, IDA1–3, capacity and mandatory activation. Both candidates use the same verified lower-quartile capacity quote, pending IDA1 protection and recovery allowance",
            "acceptance": "Use both activation orders, positive paired net profit, gains in two evaluation months, no worse worst day or worst decile, zero missed modeled calls, and verified decision times. Owner approval is required for promotion."}


def verify(path, earlier_model, study, *, clock=now_utc):
    registered = json.loads(path.read_bytes())
    timestamp = utc_timestamp(registered.pop("locked_at_utc"))
    if timestamp > clock() or timestamp >= first_validation_gate() or registered != signature(earlier_model, study):
        raise ValueError("Use the supplemental weekend-headroom recipe sealed before the first day-ahead gate")
    return {**registered, "locked_at_utc": timestamp.isoformat()}


def receipt_history(directory, day, snapshot, checked_at):
    end = day - timedelta(days=FALLBACK_DELAY_DAYS)
    start = end - timedelta(days=LOOKBACK_DAYS - 1)
    rows, evidence = archive_rows(directory, start, end, checked_at, snapshot, kinds=("capacity",))
    if rows.empty:
        return None, evidence
    observed = observed_values(rows).groupby(level="delivery_utc").tail(1).droplevel("received_utc")
    return observed[list(CAPACITY_PRICES)], evidence


def valuation_pair(history, day):
    if history is None:
        return None, 0
    season = seasonal_capacity_forecast(history, pd.DatetimeIndex([day]))
    if not np.isfinite(season[list(PRICE_FIELDS)].to_numpy()).all():
        return None, 0
    variants, quarters = weekend_planning_forecasts(history, pd.DatetimeIndex([day]), season)
    return {"seasonal_coordination": season[list(PRICE_FIELDS)].to_numpy(),
            WEEKEND_TAIL: variants[WEEKEND_TAIL][list(PRICE_FIELDS)].to_numpy()}, quarters.get(day.isoformat(), 0)


def reviewed_schedule(plan, rows, dispatch, costs, snapshot, status, seconds):
    value = dispatch.settle(rows.price_eur_mwh.to_numpy(), costs, hours=.25)
    schedule = [{**original, "imported_mwh": float(dispatch.imported_mwh[t]), "exported_mwh": float(dispatch.exported_mwh[t]),
                 "soc_mwh": float(dispatch.soc_mwh[t]), "expected_net_eur": float(value[t])}
                for t, original in enumerate(plan["schedule"])]
    ready = {**plan, "schedule": schedule, "as_of_utc": snapshot.isoformat(), "expected_net_eur": float(value.sum()),
             "closing_soc_mwh": float(dispatch.soc_mwh[-1]), "solver": dispatch.solver, "runtime_seconds": seconds,
             "adverse_net_eur": None, "reserve_headroom_status": status}
    read_schedule(ready)
    return ready


def issue(args, *, clock=now_utc):
    registered = verify(args.record, args.earlier_model, args.study, clock=clock)
    snapshot = clock()
    day, gate, original, _, scenarios, _, selection, forecast_hash = checked_package(args.forecast_package, snapshot, False)
    start, end = map(date.fromisoformat, registered["window"])
    if day != args.date or not start <= day <= end:
        raise ValueError("The paired issuance needs the forecast for a registered delivery date")
    plan, comparison_hash, schedule_hash = verified_control(args.comparison, day, gate, snapshot, forecast_hash, selection)
    rows = read_schedule(plan)
    timeline = pd.DatetimeIndex(rows.delivery_utc)
    checked_at = clock()
    capacity, capacity_evidence = receipt_history(args.afrr_receipts, day, snapshot, checked_at)
    activation, activation_evidence = visible_call_history(args.afrr_receipts, day, snapshot, checked_at)
    duty = repeat_call_fractions(activation, timeline) if activation is not None else None
    values, adjusted_quarters = valuation_pair(capacity, day)

    asset = replace(Battery(**plan["battery"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    costs = TradingCosts(**plan["costs"])
    baseline = Dispatch(rows.imported_mwh.to_numpy(), rows.exported_mwh.to_numpy(), rows.soc_mwh.to_numpy(), plan["solver"])
    median = pd.read_csv(BytesIO(original)).price_eur_mwh.iloc[:len(timeline)].to_numpy()
    ready = duty is not None and values is not None
    if ready:
        solver, backup = make_solver("gurobi"), make_solver("gurobi")
        for engine in (solver, backup):
            engine[1].options["Threads"] = 1
        solver[1].options["TimeLimit"] = registered["planning_seconds"]
    schedules = {}
    result = None
    for policy in registered["comparison"]:
        started = perf_counter()
        if not ready:
            result = baseline, "insufficient_verified_history", 0.
        elif result is None or not np.array_equal(values[policy], values["seasonal_coordination"]):
            dispatch, _, status, _ = plan_reserve_before_auction(
                values[policy], median, scenarios, baseline, asset, costs, asset.usable_mwh * BUDGET_EUR_MWH,
                .10, RECOVERY_QUARTERS, solver, backup, repeat_fractions=duty, combine_full_call=True,
            )
            result = dispatch, status, perf_counter() - started
        dispatch, status, solve_seconds = result
        verify_dispatch(dispatch, asset)
        schedules[policy] = reviewed_schedule(plan, rows, dispatch, costs, snapshot, status, solve_seconds)
    received = clock()
    proof = {"kind": "paired_weekend_aFRR_shadow_schedules", "scope": "operator_review", "delivery_date": day.isoformat(),
             "snapshot_utc": snapshot.isoformat(), "received_utc": received.isoformat(), "gate_utc": gate.isoformat(),
             "recipe_sha256": fingerprint(args.record), "comparison_sha256": comparison_hash, "control_schedule_sha256": schedule_hash,
             "forecast_sha256": forecast_hash, "capacity_receipts": capacity_evidence, "activation_receipts": activation_evidence,
             "weekend_observations_quarters": adjusted_quarters, "paired_schedules": schedules}

    def check_publication():
        if not snapshot <= received <= clock() < gate:
            raise ValueError("The paired schedules missed the day-ahead gate")

    atomic_create(args.output, json_bytes(proof), validate_publication=check_publication)
    return proof


def verified_issued_pair(path, day, record, forecasts, comparison, afrr_receipts, *, clock=now_utc):
    pack = json.loads(path.read_bytes())
    snapshot, received = (utc_timestamp(pack[field]) for field in ("snapshot_utc", "received_utc"))
    verified_day, gate, _, _, _, _, selection, forecast_hash = checked_package(forecasts, snapshot, False)
    if (pack["kind"] != "paired_weekend_aFRR_shadow_schedules" or pack["scope"] != "operator_review"
            or pack["delivery_date"] != day.isoformat() or verified_day != day or pack["recipe_sha256"] != fingerprint(record)
            or utc_timestamp(pack["gate_utc"]) != gate or not snapshot <= received < gate <= clock()
            or forecast_hash != pack["forecast_sha256"]):
        raise ValueError(f"{day}: incomplete, late or mismatched paired day-ahead schedules")
    plan, comparison_hash, schedule_hash = verified_control(comparison, day, gate, snapshot, forecast_hash, selection)
    if comparison_hash != pack["comparison_sha256"] or schedule_hash != pack["control_schedule_sha256"]:
        raise ValueError(f"{day}: the original day-ahead control changed")
    _, capacity_evidence = receipt_history(afrr_receipts, day, snapshot, clock())
    _, activation_evidence = visible_call_history(afrr_receipts, day, snapshot, clock())
    if capacity_evidence != pack["capacity_receipts"] or activation_evidence != pack["activation_receipts"]:
        raise ValueError(f"{day}: the original capacity or activation receipts changed")
    for candidate in pack["paired_schedules"].values():
        read_schedule(candidate)
        shared = ("battery", "costs", "closing_soc_mwh", "asset_sha256", "forecast_sha256", "delivery_date", "opening_soc_source")
        if utc_timestamp(candidate["as_of_utc"]) != snapshot or any(candidate.get(key) != plan.get(key) for key in shared):
            raise ValueError(f"{day}: a paired schedule changed asset settings, forecast or charge handoffs")
    return pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("lock", "verify", "issue"):
        command = commands.add_parser(name)
        command.add_argument("--record", type=Path, default=LOCK)
        command.add_argument("--earlier-model", type=Path, required=True)
        command.add_argument("--study", type=Path, default=STUDY)
    commands.choices["issue"].add_argument("--date", type=date.fromisoformat, required=True)
    for name in ("forecast-package", "comparison", "afrr-receipts", "output"):
        commands.choices["issue"].add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "issue":
        result = issue(args)
        print(f"Saved paired weekend-headroom schedules for {result['delivery_date']}")
        return
    if args.command == "lock":
        rule = signature(args.earlier_model, args.study)
        stamped = now_utc()
        if stamped >= first_validation_gate():
            raise ValueError("The first decision passed before the supplemental recipe was locked")
        atomic_create(args.record, json_bytes({**rule, "locked_at_utc": stamped.isoformat()}))
    verify(args.record, args.earlier_model, args.study)
    print("Verified supplemental weekend-headroom research recipe")


if __name__ == "__main__":
    main()
