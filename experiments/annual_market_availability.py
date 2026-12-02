"""Replay a year with shared daily market availability for strategy and hindsight."""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import AUCTIONS, fit_auction
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, check_continuous_fills, solve_benchmark
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.market_inputs import read_market_inputs
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_activation import system_profiles
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, ReservePilot, reserve_day


ROOT = Path("runs/_verification/annual_market_availability")
BASELINE = Path("runs/_verification/market_access_study/year_da")
INPUTS = Path("runs/_verification/full_year_inputs")
ACTIVATIONS = Path("runs/_verification/share_readiness_longest_joint/activation_inputs.csv")


@dataclass
class AnnualStudy:
    stages: dict
    costs: TradingCosts
    auction: AuctionAssumptions
    solver: tuple
    settings: dict

    def replay(self, day, plan, battery, **options):
        result, _ = replay_day(plan, day, self.stages, {}, np.zeros(2), battery, self.costs, self.auction,
                               self.auction, self.solver, self.settings["risk_weight"], 2., None, 0., **options)
        return result


def curve_paths():
    paths = sorted(Path("data").rglob("afrr_curves_*.xls"))
    return {p.stem[-10:]: p for p in paths if "2025-11-01" <= p.stem[-10:] <= "2026-10-31"}


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    sources = [Path("runs/_verification/auction_policy_learning/ida2_dispatch/print_archives/trades_202603.zip")]
    sources.extend(Path(f"data/raw/continuous/trades_2026{month:02d}.zip") for month in range(4, 8))
    sources.extend(Path(f"runs/_verification/auction_policy_learning/ida2_dispatch/print_archives/trades_2026{month:02d}.zip")
                   for month in (8, 9))
    seen = set()
    with ZipFile(ROOT / "continuous.zip", "w") as output:
        for path in sources:
            with ZipFile(path) as source:
                for member in archive_days(source).values():
                    if member in seen:
                        raise ValueError(f"Duplicate trade session {member}")
                    seen.add(member)
                    output.writestr(member, source.read(member))
    settings = json.loads((BASELINE / "run.json").read_text(encoding="utf-8-sig"))
    paths = curve_paths()
    forecast_baseline = ROOT / "forecast_baseline"
    forecast_baseline.mkdir(exist_ok=True)
    settings.update(train_end="2026-04-30", calibration_end="2026-06-30",
                    test_start=min(paths), test_end=max(paths))
    write_json(forecast_baseline / "run.json", settings)
    atomic_write(forecast_baseline / "dispatch.csv", (BASELINE / "dispatch.csv").read_bytes())
    write_json(ROOT / "inputs.json", {
        "baseline_sha256": fingerprint(BASELINE / "dispatch.csv"),
        "trade_sources_sha256": {str(p): fingerprint(p) for p in sources},
        "trade_archive_sha256": fingerprint(ROOT / "continuous.zip"),
        "capacity_curve_sha256": {day: fingerprint(p) for day, p in paths.items()},
        "activation_sha256": fingerprint(ACTIVATIONS),
        "activation_source": "Public system indicators; provider-based replacement on July 20 and 28, 2026",
        "availability_rule": "Trade session and prior session required; capacity curve, complete activation, and every public clearing verified",
        "capacity_model_train_end": settings["train_end"], "capacity_model_calibration_end": settings["calibration_end"],
    })
    print(f"Prepared {len(seen)} trade sessions and {len(paths)} capacity curve dates", flush=True)


def reserve_inputs(days, quotes):
    market = pd.read_csv("data/balancing.csv")
    market["delivery_utc"] = pd.to_datetime(market.delivery_utc, utc=True, format="mixed")
    market = market.set_index("delivery_utc", verify_integrity=True)
    profiles, _, compressed = system_profiles(ACTIVATIONS, days[0].date(), days[-1].date())
    curves, availability, menus = {}, {}, {}
    paths = curve_paths()
    for day in days:
        date = day.strftime("%Y-%m-%d")
        if date not in paths:
            availability[date] = "No capacity curve"
            continue
        if date not in profiles:
            availability[date] = "Incomplete activation record"
            continue
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        bids = quotes.reindex(timeline)[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
        curve = read_curves(paths[date])
        clearing = verify_curves(curve, market, bids, round_awards=True)
        if len(clearing) != 2 * len(timeline) or not clearing["matched"].all():
            availability[date] = "Public capacity clearing unverified"
            continue
        availability[date] = "Available"
        curves[day] = curve
        menus[day] = clearing
    pilot = ReservePilot(quotes, market, curves, profiles, read_activation_history(Path("data/balancing.csv")),
                         EnergyPriceLimits(-1000., 1000.), {"compressed_intervals": compressed})
    return pilot, availability, menus


def run(args):
    out = ROOT / args.block
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((BASELINE / "run.json").read_text(encoding="utf-8-sig"))
    paths = {key: INPUTS / f"{stem}_combined.csv" for key, stem in (("auctions", "omie"), ("esios", "esios"), ("gas", "mibgas"))}
    (auctions, esios, gas), hashes = read_market_inputs(**paths, expected=settings["day_ahead_market_inputs_sha256"])
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    forecast_settings = {**settings, "test_start": args.start, "test_end": args.end}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, forecast_settings)[0] for market in AUCTIONS}
    ledger = pd.read_csv(BASELINE / "dispatch.csv", parse_dates=["date"], low_memory=False)
    ledger = ledger.loc[ledger.strategy.eq("Median forecast") & ledger.date.between(args.start, args.end)].copy()
    ledger["delivery_utc"] = pd.to_datetime(ledger.delivery_utc, utc=True, format="mixed")
    ledger = ledger.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    days = pd.date_range(args.start, args.end)
    if not pd.DatetimeIndex(ledger.date.unique()).equals(days):
        raise ValueError("Every annual delivery date needs its saved day-ahead plan")
    costs, asset = TradingCosts(**settings["costs"]), Battery(**settings["battery"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    solver, benchmark = make_solver("gurobi"), make_solver("gurobi")
    for engine in (solver, benchmark):
        engine[1].options["Threads"] = 1
    benchmark[1].options["TimeLimit"] = args.seconds
    study = AnnualStudy(stages, costs, auction, solver, settings)
    history = recovery_history(imbalance, auctions)
    quotes = pd.read_csv(ROOT / "capacity_forecast/intervals.csv")
    quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
    quotes = quotes.set_index("delivery_utc", verify_integrity=True)
    pilot, availability, clearings = reserve_inputs(days, quotes)
    records = []
    with ZipFile(ROOT / "continuous.zip") as book:
        sessions = archive_days(book)
        for day, plan in ledger.groupby("date", sort=True):
            date = day.strftime("%Y-%m-%d")
            plan = plan.reset_index(drop=True)
            battery = battery_for_delivery(asset, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            has_tape = day in sessions and day - pd.Timedelta(days=1) in sessions
            tape, untimed = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)]) if has_tape else ({}, 0)
            active = availability[date] == "Available"
            recovery = len(timeline) - RECOVERY_QUARTERS if active else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            common = (plan, day, stages, tape, recovery_premiums(history, day), battery, costs, auction, continuous,
                      solver, settings["risk_weight"], 2.)
            candidate, orders = replay_day(*common, RECENT if has_tape else None, 2. if has_tape else 0.,
                                          recovery_start=recovery)
            verify_cash(candidate)
            batches = tuple(available_batches(day, timeline, stages, tape, plan.price_eur_mwh.to_numpy(), battery,
                                             auction, continuous, 2. if has_tape else 0.))
            if has_tape:
                recorded_orders = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                check_continuous_fills(day, timeline, plan, candidate, batches, recorded_orders, continuous.fee_eur_mwh)
            daily_cases = None
            menu = None
            if active:
                original = study.replay(day, plan, battery, recovery_start=recovery)
                daily_cases, _, _, _ = reserve_day(pilot, study, day, plan, battery, original, history,
                    continuous=candidate if has_tape else None, common=common, slippage=2. if has_tape else 0.,
                    auction_scenario_policy=None)
                label = "auctions_continuous_afrr" if has_tape else "auctions_afrr"
                daily_cases = {case["export_first"]: case for case in daily_cases if case["case"] == label}
                if any(c["status"] == "unverified clearing" for c in daily_cases.values()):
                    raise ValueError(f"{date}: public clearing changed after availability verification")
                clearing = clearings[day].set_index(["delivery_utc", "direction"])
                books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
                menu = capacity_menus(timeline, books, clearing, np.zeros((len(plan), 2)),
                                      (battery.export_mw, battery.import_mw), recovery)
            for export_first in (True, False) if active else (True,):
                case = daily_cases[export_first] if active else {"net_eur": float(candidate.net_eur.sum()),
                    "capacity_eur": 0., "activation_eur": 0., "status": "aFRR unavailable", "fully_delivered": True}
                reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu, *pilot.profiles[date],
                                       pilot.energy_limits, export_first, False, 2.) if active else None
                options = {"joint_reserve": reserve} if active else {"fallback_solver": solver}
                solution = solve_benchmark(plan.price_eur_mwh.to_numpy(), plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(),
                    batches, recovery, 2., battery, costs, auction.final_import_fee_eur_mwh, benchmark, **options)
                best = max(case["net_eur"], solution.feasible_eur) if solution.feasible_eur is not None else case["net_eur"]
                if solution.upper_eur < best - .02 or not case["fully_delivered"]:
                    raise RuntimeError(f"{date}: benchmark or delivery failed independent verification")
                row = {"date": date, "export_first": export_first, "strategy_eur": case["net_eur"],
                       "foresight_feasible_eur": best, "foresight_upper_eur": max(best, solution.upper_eur),
                       "continuous_available": has_tape, "afrr_available": active, "afrr_availability": availability[date],
                       "afrr_strategy_status": case["status"], "capacity_eur": case["capacity_eur"],
                       "activation_eur": case["activation_eur"], "fully_delivered": case["fully_delivered"],
                       "untimed_trades_excluded": untimed}
                records.append(row)
                if not active:
                    records.append({**row, "export_first": False})
            atomic_write(out / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
            print(f"Replayed {date}, continuous={has_tape}, aFRR={active}", flush=True)
    write_json(out / "run.json", {"dates": [args.start, args.end], "days": len(days), "market_inputs_sha256": hashes,
        "train_end": settings["train_end"], "calibration_end": settings["calibration_end"],
        "capacity_forecast_sha256": fingerprint(ROOT / "capacity_forecast/intervals.csv"),
        "inputs_sha256": fingerprint(ROOT / "inputs.json"), "seconds_per_benchmark_solve": args.seconds,
        "battery": settings["battery"], "costs": settings["costs"], "auction_assumptions": settings["auction_assumptions"]})


def summarize():
    blocks = ["nov_dec", "jan_feb", "mar_apr", "may_jun", "jul_aug", "sep_oct"]
    reports = [json.loads((ROOT / block / "run.json").read_text(encoding="utf-8-sig")) for block in blocks]
    for report in reports:
        for field in ("market_inputs_sha256", "train_end", "calibration_end", "capacity_forecast_sha256", "inputs_sha256",
                      "battery", "costs", "auction_assumptions"):
            if report[field] != reports[0][field]:
                raise ValueError(f"Annual blocks disagree on {field}")
    daily = pd.concat([pd.read_csv(ROOT / block / "daily.csv") for block in blocks], ignore_index=True)
    dates = pd.date_range("2025-11-01", "2026-10-31").strftime("%Y-%m-%d").tolist()
    if daily.duplicated(["date", "export_first"]).any() or len(daily) != 730 or not daily.fully_delivered.all():
        raise ValueError("The annual replay needs both delivered activation orders on each of 365 days")
    fields = ["strategy_eur", "foresight_feasible_eur", "foresight_upper_eur", "capacity_eur", "activation_eur"]
    if not np.isfinite(daily[fields]).all().all():
        raise ValueError("Annual cash and bounds must be finite")
    if not ((daily.strategy_eur <= daily.foresight_feasible_eur + .02)
            & (daily.foresight_feasible_eur <= daily.foresight_upper_eur + .02)).all():
        raise ValueError("Annual benchmark bounds exclude a feasible plan")
    cases = []
    for order, rows in daily.groupby("export_first"):
        if sorted(rows.date) != dates:
            raise ValueError("Every annual date must appear exactly once per activation order")
        values = rows[fields].sum().to_dict()
        values.update(export_first=bool(order), days=len(rows), continuous_available_days=int(rows.continuous_available.sum()),
                      afrr_available_days=int(rows.afrr_available.sum()),
                      strategy_days_with_capacity=int(rows.capacity_eur.gt(0).sum()),
                      profit_capture_lower=values["strategy_eur"] / values["foresight_upper_eur"],
                      profit_capture_upper=values["strategy_eur"] / values["foresight_feasible_eur"])
        cases.append(values)
    inputs = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8-sig"))
    report = {"first": dates[0], "last": dates[-1], "days": 365, "cases": cases,
              "profit_capture_range": [min(c["profit_capture_lower"] for c in cases),
                                       max(c["profit_capture_upper"] for c in cases)],
              "data_availability_counts": daily.loc[daily.export_first].afrr_availability.value_counts().to_dict(),
              "inputs": inputs, "market_inputs_sha256": reports[0]["market_inputs_sha256"],
              "day_ahead_training_end": reports[0]["train_end"], "day_ahead_calibration_end": reports[0]["calibration_end"],
              "daily_charge": "Start and finish at the baseline battery charge target each day",
              "benchmark": "Joint foresight in the same available markets with integer intraday lots and whole-MW reserve",
              "capacity_quotes": "Forecast medians with training through April and calibration through June 2026",
              "reserve_safeguards": "Strategy protects repeated calls and partial fills; hindsight knows realized calls and protects one full quarter-hour call",
              "benchmark_solve_seconds": reports[0]["seconds_per_benchmark_solve"]}
    atomic_write(ROOT / "annual_daily.csv", daily.sort_values(["date", "export_first"]).to_csv(index=False).encode())
    atomic_write(ROOT / "annual_summary.csv", pd.DataFrame(cases).to_csv(index=False).encode())
    write_json(ROOT / "summary.json", report)
    print(pd.DataFrame(cases).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--block")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--seconds", type=float, default=6.)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0:
        parser.error("The solve time must be finite and positive")
    if args.prepare and args.summarize:
        parser.error("Choose preparation or summary")
    if args.prepare:
        prepare()
    elif args.summarize:
        summarize()
    else:
        if not args.block or not args.start or not args.end:
            parser.error("Choose a named date block")
        if Path(args.block).name != args.block or args.block in (".", ".."):
            parser.error("The block name must be a single folder name")
        if not "2025-11-01" <= args.start <= args.end <= "2026-10-31":
            parser.error("Choose dates within the annual replay")
        try:
            pd.Timestamp(args.start)
            pd.Timestamp(args.end)
        except ValueError:
            parser.error("Provide valid calendar dates")
        run(args)
