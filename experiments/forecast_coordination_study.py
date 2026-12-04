"""Replay recent DA price calibration with the two-day control's charge commitments."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, check_continuous_fills, replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from experiments.annual_market_availability import ROOT as HISTORICAL, reserve_inputs
from experiments.forecast_calibration_one_day import boundary_plan
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution
from experiments.forecast_calibration_report import collect
from experiments.forecast_calibration_study import load_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay, verify_continuous_orders, verify_physical
from experiments.two_day_results import BLOCKS, INPUTS, ROOT as HISTORICAL_CONTROL


ROOT = Path("runs/forecast_coordination_study")
PLAN = Path("docs/forecast-coordination-plan.json")


def charge_matched_dispatch(fixed, recent, study, battery):
    keys = ["delivery_utc", "decision_utc", "duration_minutes", "price_eur_mwh"]
    if not fixed[keys].equals(recent[keys]):
        raise ValueError("Fixed and recent forecasts need the same gate, delivery and settlement inputs")
    plan = fixed.assign(q10=recent.q10, q50=recent.q50, q90=recent.q90)
    return boundary_plan(plan, battery, study.costs, study.auction.final_import_fee_eur_mwh, study.solver)


def reserve_context(days):
    auctions = pd.read_csv(INPUTS / "omie.csv")
    esios = pd.read_csv(INPUTS / "esios.csv")
    quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
    for frame in (auctions, esios, quotes):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    history = recovery_history(esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]], auctions)
    pilot, _, _ = reserve_inputs(days, quotes.set_index("delivery_utc"))
    return history, pilot


def combined_day(day, plan, battery, study, actual, continuous, pilot, history, tape, recovery, afrr_available):
    common = (plan, day, study.stages, tape, recovery_premiums(history, day), battery, study.costs, study.auction,
              continuous, study.solver, study.settings["risk_weight"], 2.)
    energy, orders = replay_day(*common, RECENT, 2., recovery_start=recovery)
    verify_cash(energy)
    verify_physical(energy, battery, recovery)
    verify_continuous_orders(day, plan, energy, orders, battery, recovery, 2.)
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(),
                                      battery, study.auction, continuous, 2.))
    fills = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
    check_continuous_fills(day, timeline, plan, energy, batches, fills, continuous.fee_eur_mwh)
    cases = {}
    if afrr_available:
        raw, _, _, _ = reserve_day(pilot, study, day, plan, battery, actual, history, continuous=energy, common=common,
                                  slippage=2., auction_scenario_policy=None, include_settled_metrics=True)
        cases = {case["export_first"]: case for case in raw if case["case"] == "auctions_continuous_afrr"}
        if set(cases) != {False, True}:
            raise RuntimeError("Both aFRR activation orders are required")
    return energy, cases


def replay(args, plan, dates):
    settings, stages, _ = load_prepared()
    candidate = plan["variant"]
    joint = args.mode == "all_markets"
    all_current = collect(args.mode, *dates).query("variant == 'current'").set_index(["date", "export_first"])
    known = pd.concat([pd.read_csv(HISTORICAL_CONTROL / block / "daily.csv") for block in BLOCKS], ignore_index=True)
    eligible = known.loc[known["mode"].eq("all_markets") & ~known.export_first].set_index("date").afrr_available
    prepared = CALIBRATION / "prepared"
    source = {}
    for model in ("current", "recent"):
        period = "summer" if joint else "annual"
        frame = pd.read_csv(prepared / f"da_{model}_{period}.csv", parse_dates=["date"])
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
        source[model] = dict(tuple(frame.groupby("date", sort=True)))
    output = ROOT / args.mode / f"{args.start}_to_{args.end}"
    output.mkdir(parents=True, exist_ok=True)
    signature = {"mode": args.mode, "dates": [args.start, args.end], "plan_sha256": fingerprint(PLAN),
                 "prepared_audit_sha256": fingerprint(prepared / "audit.json"), "source_sha256": fingerprint(Path(__file__)),
                 "controls": {str(path): fingerprint(path) for path in sorted((CALIBRATION / args.mode).glob("*/daily.csv"))},
                 "replay_sources": {str(path): fingerprint(path) for path in map(Path, ["experiments/forecast_calibration_one_day.py",
                                     "experiments/linked_afrr_pilot.py", "experiments/recovery_budget_study.py"])}}
    path = output / "daily.csv"
    if path.exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != signature:
            raise ValueError("The replay checkpoint requires the identical registered code and controls")
        records = pd.read_csv(path).to_dict("records")
    else:
        records = []
    completed = {row["date"] for row in records}
    write_json(output / "manifest.json", signature)
    days = pd.date_range(args.start, args.end)
    battery = Battery(**settings["battery"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    costs = TradingCosts(**settings["costs"])
    study = BudgetStudy(stages["current"], costs, auction, make_solver("gurobi"), settings, 2.)
    continuous = AuctionAssumptions(**{**settings["auction_assumptions"], "quote_buffer_eur_mwh": 3.})
    history, pilot = reserve_context(days) if joint else (None, None)
    print(f"Prepared {candidate} {args.mode} {args.start} to {args.end}, {len(completed)} dates complete", flush=True)
    with ZipFile(HISTORICAL / "continuous.zip") if joint else nullcontext() as book:
        sessions = archive_days(book) if joint else {}
        for day in days:
            date = day.date().isoformat()
            if date in completed:
                continue
            start = perf_counter()
            fixed, recent = (source[name][day].reset_index(drop=True) for name in ("current", "recent"))
            asset = battery_for_delivery(battery, fixed)
            schedule = charge_matched_dispatch(fixed, recent, study, asset)
            timeline = pd.DatetimeIndex(schedule.delivery_utc)
            afrr = bool(eligible[date])
            recovery = (len(timeline) - RECOVERY_QUARTERS if afrr else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            actual = study.replay(day, schedule, asset, recovery_start=recovery)
            verify_auction_replay(study, day, schedule, actual, asset, recovery)
            extras = {"variant": candidate, "day_ahead_only_eur": float(schedule.net_eur.sum())}
            if not joint:
                current = all_current.loc[(date, False)]
                records.append(metrics(day, 2., args.mode, actual, asset, perf_counter() - start, export_first=False,
                                       published_control_eur=float(current.net_eur), **extras))
            else:
                current = all_current.loc[(date, False)]
                if not current.continuous_available or bool(current.afrr_available) != afrr:
                    raise ValueError("The coordinated replay needs the same verified market coverage")
                tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
                energy, cases = combined_day(day, schedule, asset, study, actual, continuous, pilot, history, tape, recovery, afrr)
                for order in (False, True):
                    case = cases.get(order, {})
                    if not case.get("fully_delivered", True) or case.get("status") == "unverified clearing":
                        raise RuntimeError(f"{date} failed reserve verification")
                    cash = case.get("settled_market_cash") or replay_market_cash(energy)
                    physical = {name: case[name] for name in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh")
                                if name in case}
                    records.append(metrics(day, 2., args.mode, energy, asset, perf_counter() - start, export_first=order,
                                           net_eur=case.get("net_eur", float(energy.net_eur.sum())),
                                           published_control_eur=float(all_current.loc[(date, order)].net_eur),
                                           capacity_eur=case.get("capacity_eur", 0.), activation_eur=case.get("activation_eur", 0.),
                                           fully_delivered=True, continuous_available=True, afrr_available=afrr,
                                           reserve_status=case.get("status", "aFRR unavailable"),
                                           **{f"cash_{market}": value for market, value in cash.items()}, **physical, **extras))
            completed.add(date)
            atomic_write(path, pd.DataFrame(records).to_csv(index=False).encode())
            if len(completed) == 1 or len(completed) % 20 == 0 or len(completed) == len(days):
                print(f"Verified {len(completed)}/{len(days)} {args.mode} dates through {date}", flush=True)
    write_json(output / "report.json", {"dates": [args.start, args.end], "variant": candidate, "days": len(days)})


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    dates = plan["annual_dates" if args.mode == "auctions" else "joint_validation_dates"]
    if not dates[0] <= args.start <= args.end <= dates[1]:
        parser.error("Choose ordered dates inside the registered window")
    require_local_execution()
    replay(args, plan, dates)


if __name__ == "__main__":
    main()
