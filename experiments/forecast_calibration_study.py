"""Compare gate-safe recent forecast calibration under the fixed battery policy."""

import argparse
import json
import pickle
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, check_continuous_fills, replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market, continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from experiments.annual_market_availability import ROOT as HISTORICAL, reserve_inputs
from experiments.forecast_calibration_prepare import ROOT, PLAN, VARIANTS, preparation_manifest, require_local_execution
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay, verify_continuous_orders, verify_physical
from experiments.two_day_results import BLOCKS, INPUTS, ROOT as CONTROL_ROOT


def load_prepared():
    folder = ROOT / "prepared"
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest != preparation_manifest():
        raise ValueError("Prepared calibration inputs or source code changed")
    audit = json.loads((folder / "audit.json").read_text())
    for name, digest in audit["prepared_files"].items():
        if fingerprint(folder / name) != digest:
            raise ValueError(f"Prepared calibration artifact changed: {name}")
    settings = json.loads((folder / "settings.json").read_text())
    stages = {name: pickle.loads((folder / f"stages_{name}.pickle").read_bytes()) for name in ("current", "recent")}
    return settings, stages, audit


def select_stages(stages, markets):
    return {market: stages["recent" if market.value in markets else "current"][market]
            for market in (Market.IDA1, Market.IDA2, Market.IDA3)}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    settings, stages, prepared_audit = load_prepared()
    folder = ROOT / "prepared"
    period = "annual" if args.mode == "auctions" else "summer"
    plans = {}
    for name in ("current", "recent"):
        data = pd.read_csv(folder / f"da_{name}_{period}.csv", parse_dates=["date"])
        data["delivery_utc"] = pd.to_datetime(data.delivery_utc, utc=True, format="mixed")
        plans[name] = dict(tuple(data.groupby("date", sort=True)))
    references = [CONTROL_ROOT / block / "daily.csv" for block in BLOCKS]
    known = pd.concat([pd.read_csv(path) for path in references], ignore_index=True)
    known = known.loc[known["mode"].eq("auctions" if args.mode == "auctions" else "all_markets")]
    known = known.set_index(["date", "export_first"])
    if not known.index.is_unique:
        raise ValueError("The control contains duplicate cases")
    manifest = {"mode": args.mode, "start": args.start, "end": args.end, "variants": VARIANTS, "solver": "gurobi",
        "prepared_manifest_sha256": fingerprint(folder / "manifest.json"), "prepared_audit_sha256": fingerprint(folder / "audit.json"),
        "plan_sha256": fingerprint(PLAN), "references": {str(path): fingerprint(path) for path in references},
        "code": {str(path): fingerprint(path) for path in [Path(__file__), Path("experiments/recovery_budget_study.py"),
                 Path("experiments/annual_market_availability.py"), Path("experiments/linked_afrr_pilot.py")]}}
    records = []
    if args.resume and (args.output / "daily.csv").is_file():
        if json.loads((args.output / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume requires identical calibration policy, code and inputs")
        prior = pd.read_csv(args.output / "daily.csv")
        count = len(VARIANTS) * (1 if args.mode == "auctions" else 2)
        if (prior.duplicated(["date", "variant", "export_first"]).any() or not prior.verified.eq(True).all()
                or not prior.groupby("date").size().eq(count).all()):
            raise ValueError("Resume requires complete verified delivery dates")
        records = prior.to_dict("records")
    write_json(args.output / "manifest.json", manifest)
    complete = {row["date"] for row in records}
    battery, costs, auction = Battery(**settings["battery"]), TradingCosts(**settings["costs"]), AuctionAssumptions(**settings["auction_assumptions"])
    continuous = AuctionAssumptions(**{**settings["auction_assumptions"], "quote_buffer_eur_mwh": 3.})
    solver = make_solver("gurobi")
    selected = {name: select_stages(stages, markets) for name, markets in VARIANTS.items()}
    days = pd.date_range(args.start, args.end)
    pilot = history = book = None
    sessions = {}
    if args.mode == "all_markets":
        auctions = pd.read_csv(INPUTS / "omie.csv")
        auctions["delivery_utc"] = pd.to_datetime(auctions.delivery_utc, utc=True, format="mixed")
        esios = pd.read_csv(INPUTS / "esios.csv")
        esios["delivery_utc"] = pd.to_datetime(esios.delivery_utc, utc=True, format="mixed")
        imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
        history = recovery_history(imbalance, auctions)
        quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
        quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
        pilot, _, _ = reserve_inputs(days, quotes.set_index("delivery_utc"))
        book = ZipFile(HISTORICAL / "continuous.zip")
        sessions = archive_days(book)
    print(f"Prepared {len(days)} {args.mode} dates and {len(VARIANTS)} variants; {len(complete)} dates complete", flush=True)
    try:
        for day in days:
            date = str(day.date())
            if date in complete:
                continue
            control = known.loc[(date, False)]
            timeline = pd.DatetimeIndex(plans["current"][day].delivery_utc)
            recovery = (len(timeline) - RECOVERY_QUARTERS if control.afrr_available
                        else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            has_tape = book is not None and bool(control.continuous_available)
            tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)]) if has_tape else ({}, 0)
            daily = []
            for variant, markets in VARIANTS.items():
                plan = plans["recent" if "DA" in markets else "current"][day].reset_index(drop=True)
                asset = battery_for_delivery(battery, plan)
                study = BudgetStudy(selected[variant], costs, auction, solver, settings, 2.)
                start = perf_counter()
                actual = study.replay(day, plan, asset, recovery_start=recovery)
                verify_auction_replay(study, day, plan, actual, asset, recovery)
                extra = {"variant": variant, "day_ahead_only_eur": float(plan.net_eur.sum())}
                if args.mode == "auctions":
                    extra["published_control_eur"] = float(control.strategy_eur)
                    if variant == "current" and abs(actual.net_eur.sum() - control.strategy_eur) > .02:
                        raise RuntimeError(f"{date}: the original auction control did not reproduce")
                    daily.append(metrics(day, 2., args.mode, actual, asset, perf_counter() - start, export_first=False, **extra))
                    continue
                common = (plan, day, study.stages, tape, recovery_premiums(history, day), asset, costs, auction,
                          continuous, solver, settings["risk_weight"], 2.)
                energy, orders = replay_day(*common, RECENT if has_tape else None, 2. if has_tape else 0., recovery_start=recovery)
                verify_cash(energy)
                verify_physical(energy, asset, recovery)
                verify_continuous_orders(day, plan, energy, orders, asset, recovery, 2.)
                if has_tape:
                    batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(),
                                                      asset, auction, continuous, 2.))
                    order_frame = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                    check_continuous_fills(day, timeline, plan, energy, batches, order_frame, continuous.fee_eur_mwh)
                cases = None
                if control.afrr_available:
                    raw, _, _, _ = reserve_day(pilot, study, day, plan, asset, actual, history,
                        continuous=energy if has_tape else None, common=common, slippage=2. if has_tape else 0.,
                        auction_scenario_policy=None, include_settled_metrics=True)
                    label = "auctions_continuous_afrr" if has_tape else "auctions_afrr"
                    cases = {case["export_first"]: case for case in raw if case["case"] == label}
                for order in (False, True):
                    case = cases[order] if cases else {"net_eur": float(energy.net_eur.sum()), "fully_delivered": True,
                                                      "capacity_eur": 0., "activation_eur": 0., "status": "aFRR unavailable"}
                    if not case["fully_delivered"] or case["status"] == "unverified clearing":
                        raise RuntimeError("The calibrated candidate failed reserve delivery")
                    if variant == "current" and abs(case["net_eur"] - known.loc[(date, order)].strategy_eur) > .02:
                        raise RuntimeError(f"{date}: the original combined-market control did not reproduce")
                    cash = case.get("settled_market_cash")
                    if cash is None:
                        cash = replay_market_cash(energy)
                    physical = {name: case[name] for name in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh")
                                if name in case}
                    daily.append(metrics(day, 2., args.mode, energy, asset, perf_counter() - start,
                        export_first=order, net_eur=case["net_eur"], energy_only_net_eur=float(energy.net_eur.sum()),
                        capacity_eur=case["capacity_eur"], activation_eur=case["activation_eur"], fully_delivered=True,
                        published_control_eur=float(known.loc[(date, order)].strategy_eur),
                        continuous_available=has_tape, afrr_available=bool(control.afrr_available),
                        reserve_status=case["status"], **{f"cash_{market}": value for market, value in cash.items()},
                        **physical, **extra))
            records.extend(daily)
            complete.add(date)
            atomic_write(args.output / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
            if len(complete) == 1 or len(complete) % 10 == 0 or len(complete) == len(days):
                print(f"Verified {len(complete)}/{len(days)} dates through {date}", flush=True)
    finally:
        if book:
            book.close()
    write_json(args.output / "report.json", {"dates": [args.start, args.end], "mode": args.mode, "days": len(days),
                                             "default_changed": False, "status": "Complete forecast-calibration replay"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), default="auctions")
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--output", type=Path, default=ROOT / "auctions/annual")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not args.start <= args.end:
        parser.error("Use ordered delivery dates")
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
