"""Rebuild matched daily hindsight using the capacity quote menus under study."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import repeat_call_fractions
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import available_batches
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import afrr_capacity_times
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import DeliveryDay
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, read_capacity_books
from bess_optimizer.rolling_continuous import archive_days, read_tape
from experiments.afrr_bid_evaluation import PLAN, load_study_inputs, lower_capacity_quote
from experiments.afrr_book_quote_policy import quote_from_books
from experiments.annual_market_availability import ACTIVATIONS, ROOT as HISTORICAL, curve_paths, reserve_inputs
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.market_scope_reference import solve_window
from experiments.market_scope_replay import CASH, recovery_start, scope_inputs


def build_union(timeline, forecasts, additional):
    frames = [forecast.reindex(timeline)[list(PRICE_FIELDS)].to_numpy() for forecast in (forecasts, *additional)]
    return {(stamp, side): tuple(dict.fromkeys(round(float(frame[t, direction]), 2) for frame in frames))
            for t, stamp in enumerate(timeline) for direction, side in enumerate(("up", "down"))}


def run(args):
    scope = "summer" if args.continuous else "reserve_long"
    _, plans, availability, dispatch = scope_inputs(scope)
    for path in args.runs:
        summary = json.loads((path / "summary.json").read_bytes())
        if summary["daily_sha256"] != fingerprint(path / "daily.csv"):
            raise ValueError(f"{path}: the completed bid ledger failed verification")
    ledger = pd.concat([pd.read_csv(path / "daily.csv").assign(run=str(path)) for path in args.runs], ignore_index=True)
    if ledger.duplicated(["date", "export_first", "run", "policy"]).any():
        raise ValueError("Deterministic replay ledgers require one outcome per policy, date and activation order")
    dates = sorted(set.intersection(*(set(ledger.loc[ledger.run.eq(str(path)), "date"]) for path in args.runs)))
    dates = [date for date in dates if args.start <= date <= args.end]
    if not dates or not all(date in plans for date in dates):
        raise ValueError("The matched hindsight requires common dates on the registered calendar")
    if args.continuous and not availability.loc[dates, ["continuous_available", "afrr_available"]].all().all():
        raise ValueError("All-market hindsight requires both continuous and aFRR access on every paired date")
    dates_utc = pd.DatetimeIndex(pd.to_datetime(dates))
    raw = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
    raw["delivery_utc"] = pd.to_datetime(raw.delivery_utc, utc=True, format="mixed")
    prices = raw.set_index("delivery_utc")
    pilot, _, clearings = reserve_inputs(dates_utc, prices)
    earlier = []
    paths = curve_paths()
    market = Path("data/balancing.csv")
    if args.book_quote_mw:
        first = (pd.Timestamp(dates[0]) - pd.Timedelta(days=CURVE_LOOKBACK_DAYS)).strftime("%Y-%m-%d")
        last = (pd.Timestamp(dates[-1]) - pd.Timedelta(days=CURVE_DELAY_DAYS)).strftime("%Y-%m-%d")
        earlier = [path for date, path in paths.items() if first <= date <= last]
    books = read_capacity_books(earlier, market) if earlier else {}
    lower = lower_capacity_quote(prices)
    settings, stages = load_study_inputs()
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    tape_path = HISTORICAL / "continuous.zip" if args.continuous else None
    solver = make_solver("gurobi")
    solver[1].options.update({"Threads": 1, "TimeLimit": args.seconds})
    args.output.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__), PLAN, dispatch, market, ACTIVATIONS, HISTORICAL / "capacity_forecast/intervals.csv",
               Path("bess_optimizer/afrr_capacity_hindsight.py"), Path("experiments/market_scope_reference.py"),
               *(path / name for path in args.runs for name in ("daily.csv", "summary.json")),
               *(paths[date] for date in dates), *earlier, *([tape_path] if tape_path else []))
    signature = {"development_only": True, "scope": scope, "dates": dates, "book_quote_mw": args.book_quote_mw,
                 "solve_seconds": args.seconds, "sources": {str(path): fingerprint(path) for path in sources}}
    manifest = args.output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes()) != signature:
        raise ValueError("Resume with the original decisions and candidate scope")
    write_json(manifest, signature)
    report = args.output / "daily.csv"
    records = pd.read_csv(report).to_dict("records") if report.exists() else []
    completed = {row["date"] for row in records}
    for label, day in zip(dates, dates_utc, strict=True):
        if label in completed:
            continue
        plan = plans[label].reset_index(drop=True)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        recovery = recovery_start(timeline, True)
        book_prices, _ = quote_from_books(books, timeline, prices, args.book_quote_mw) if args.book_quote_mw else (prices, None)
        union = build_union(timeline, prices, (lower, book_prices))
        duty = repeat_call_fractions(pilot.activation_history, timeline)
        if duty is None:
            raise ValueError(f"{label}: recent repeat-call history is incomplete")
        curves = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
        menus = capacity_menus(timeline, curves, clearings[day].set_index(["delivery_utc", "direction"]),
                               np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery,
                               additional_quotes=union)
        reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menus, *pilot.profiles[label],
                               pilot.energy_limits, False, False, 2., repeat_fractions=duty,
                               combine_full_call=True, mode_specific_efficiency=True)
        da = plan.price_eur_mwh.to_numpy()
        tape = {}
        if tape_path is not None:
            with ZipFile(tape_path) as archive:
                sessions = archive_days(archive)
                tape, _ = read_tape(archive, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
        batches = tuple(available_batches(day, timeline, stages, tape, da, battery, auction, continuous, 2. if tape else 0.))
        for order in (False, True):
            start = perf_counter()
            candidates = ledger.loc[ledger.date.eq(label) & ledger.export_first.eq(order) & ledger.missed_mwh.le(1e-6)]
            if candidates.empty or not np.allclose(candidates[CASH].sum(axis=1), candidates.net_eur, atol=.02, rtol=0):
                raise ValueError(f"{label}: the reproduced strategy ledgers do not reconcile")
            known = candidates.loc[candidates.net_eur.idxmax(), CASH].astype(float).to_dict()
            trial = DeliveryDay(day, da, plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(), batches, recovery,
                                plan.opening_soc_mwh.iat[0], plan.target_soc_mwh.iat[-1], sum(known.values()),
                                joint_reserve=replace(reserve, export_first=order))
            cash, upper = solve_window([trial], known, battery, costs, auction.final_import_fee_eur_mwh,
                                       solver, args.seconds, None, None)
            feasible = sum(cash.values())
            if upper < feasible - .02:
                raise ValueError(f"{label}: the reference bound is below a verified feasible schedule")
            records.append({"date": label, "export_first": order, "feasible_eur": feasible, "upper_eur": upper,
                            "seconds": perf_counter() - start, **cash})
        atomic_write(report, pd.DataFrame(records).to_csv(index=False).encode())
        print(f"aFRR bid-menu hindsight verified through {label}", flush=True)
    write_json(args.output / "report.json", {"dates": dates, "reference_sha256": fingerprint(report)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", dest="runs", type=Path, action="append", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--book-quote-mw", type=int, default=0)
    parser.add_argument("--continuous", action="store_true", help="Use the verified summer continuous-trade tape and paired market calendar")
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0. or args.book_quote_mw < 0:
        parser.error("The solve limit must be positive and the reference quote size must be nonnegative")
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    run(args)
