"""Rebuild the reported strategy results with rolling two-day planning."""

import argparse
import json
import hashlib
import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer import backtest
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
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
from bess_optimizer.overnight_hindsight import DeliveryDay, compare
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from experiments.annual_market_availability import ACTIVATIONS, AnnualStudy, ROOT as HISTORICAL, curve_paths, reserve_inputs
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day


ROOT = Path("runs/two_day_results")
INPUTS = ROOT / "inputs"
BASELINE = Path("runs/two_day_day_ahead")
BLOCKS = ("nov_dec", "jan_feb", "mar_apr", "may_jun", "jul_aug", "sep_oct")


def prepare():
    """Retain the audited annual inputs and append one planning-only delivery day."""
    INPUTS.mkdir(parents=True, exist_ok=True)
    old = Path("runs/_verification/full_year_inputs")
    fresh = Path("data/fresh/shape_holdout")
    manifest = {}
    for label, stem, date_column in (("auctions", "omie", "delivery_date"),
                                     ("esios", "esios", "delivery_utc"), ("gas", "mibgas", "gas_delivery_date")):
        original = old / f"{stem}_combined.csv"
        extra = fresh / f"{stem}_combined.csv"
        if label == "auctions":
            extra = Path("data/omie_2026-11-01_2026-11-15.csv")
        source, addition = pd.read_csv(original), pd.read_csv(extra)
        dates = pd.to_datetime(addition[date_column], utc=label == "esios", format="mixed")
        if label == "esios":
            dates = dates.dt.tz_convert("Europe/Madrid").dt.tz_localize(None)
        addition = addition.loc[dates.dt.normalize().eq(pd.Timestamp("2026-11-01"))]
        if addition.empty:
            raise ValueError(f"Missing the final planning day in {extra}")
        result = pd.concat([source, addition], ignore_index=True)
        path = INPUTS / f"{stem}.csv"
        atomic_write(path, result.to_csv(index=False).encode())
        manifest[label] = {"original": str(original), "original_sha256": fingerprint(original),
                           "extra": str(extra), "extra_sha256": fingerprint(extra), "sha256": fingerprint(path)}
    settings = json.loads(Path("runs/_verification/market_access_study/year_da/run.json").read_text())
    write_json(INPUTS / "asset.json", {key: settings[key] for key in ("battery", "costs", "auction_assumptions")})
    write_json(INPUTS / "manifest.json", manifest)
    write_json(ROOT / "input_manifest.json", input_manifest())


def day_ahead(args):
    options = dict(auctions=INPUTS / "omie.csv", esios=INPUTS / "esios.csv", gas=INPUTS / "mibgas.csv",
                   fundamental_vintages=None, asset_config=INPUTS / "asset.json", output=args.baseline,
                   train_end="2025-09-30", calibration_end="2025-10-31", test_start=args.start, test_end=args.end,
                   allow_hourly_training=True, risk_weight=.1, scenarios=32, solver="gurobi", forecast_mode="fixed",
                   minimum_day_ahead_fill=1., day_ahead_recovery_periods=None, lookahead_days=2)
    for name in ("import_mw", "export_mw", "usable_mwh", "import_cost", "export_cost", "import_tax", "export_tax", "wear_cost"):
        options[name] = None
    backtest.run(SimpleNamespace(**options))


def study_inputs(args, *, with_reserve=True, solver_name="gurobi"):
    settings = json.loads((args.baseline / "run.json").read_text())
    if settings.get("planning", {}).get("lookahead_days") != 2 or not settings["planning"]["carry_soc"]:
        raise ValueError("Select a rolling two-day baseline with a recorded overnight handoff")
    paths = dict(auctions=INPUTS / "omie.csv", esios=INPUTS / "esios.csv", gas=INPUTS / "mibgas.csv")
    (auctions, esios, gas), hashes = read_market_inputs(**paths, expected=settings["day_ahead_market_inputs_sha256"])
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    # Fit once for the complete baseline, then reuse the identical forecasts in
    # annual blocks and hindsight. Cached stages contain no fitted policy changes.
    code = {name: fingerprint(Path("bess_optimizer") / name) for name in (
        "auction_stack.py", "forecast.py", "auction_history.py", "auction_calibration.py", "ida1.py")}
    cache_key = hashlib.sha256(json.dumps({"inputs": hashes, "settings": settings, "code": code}, sort_keys=True).encode()).hexdigest()
    cache = INPUTS / f"stages_{cache_key}.pickle"
    if cache.is_file():
        stages = pickle.loads(cache.read_bytes())
    else:
        stages = {}
        for market in AUCTIONS:
            stages[market] = fit_auction(auctions, esios, gas, market, imbalance, settings)[0]
            print(f"Prepared {market} forecasts", flush=True)
        atomic_write(cache, pickle.dumps(stages, protocol=pickle.HIGHEST_PROTOCOL))
    ledger = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    ledger = ledger.loc[ledger.strategy.eq("Median forecast") & ledger.date.between(args.start, args.end)].copy()
    ledger["delivery_utc"] = pd.to_datetime(ledger.delivery_utc, utc=True, format="mixed")
    ledger = ledger.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="one_to_one")
    if not pd.DatetimeIndex(ledger.date.unique()).equals(pd.date_range(args.start, args.end)):
        raise ValueError("The two-day baseline must cover every requested day")
    costs, asset, auction = TradingCosts(**settings["costs"]), Battery(**settings["battery"]), AuctionAssumptions(**settings["auction_assumptions"])
    solver, benchmark = make_solver(solver_name), make_solver(solver_name)
    for engine in (solver, benchmark):
        engine[1].options["Threads" if engine[0] == "gurobi" else "threads"] = 1
    benchmark[1].options["TimeLimit" if benchmark[0] == "gurobi" else "time_limit"] = args.seconds
    study = AnnualStudy(stages, costs, auction, solver, settings)
    pilot, availability, clearings = None, {}, {}
    if with_reserve:
        quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
        quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
        pilot, availability, clearings = reserve_inputs(pd.date_range(args.start, args.end), quotes.set_index("delivery_utc"))
    return settings, hashes, auctions, imbalance, ledger, asset, auction, study, benchmark, pilot, availability, clearings


def input_manifest():
    paths = [INPUTS / f"{stem}.csv" for stem in ("omie", "esios", "mibgas")]
    paths += [Path("data/balancing.csv"), ACTIVATIONS, HISTORICAL / "continuous.zip", HISTORICAL / "capacity_forecast/intervals.csv"]
    paths += list(curve_paths().values())
    return {str(path): fingerprint(path) for path in paths}


def opportunity_cache(settings):
    code = {name: fingerprint(Path("bess_optimizer") / name) for name in (
        "five_market_benchmark.py", "rolling_continuous.py", "auction_stack.py", "forecast.py", "ida1.py", "market.py")}
    token = hashlib.sha256(json.dumps({"settings": settings, "code": code,
        "inputs": json.loads((ROOT / "input_manifest.json").read_text())}, sort_keys=True).encode()).hexdigest()
    return ROOT / "opportunities" / token


def markets(args):
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    settings, hashes, auctions, imbalance, ledger, asset, auction, study, benchmark, pilot, availability, clearings = study_inputs(args)
    manifest = input_manifest()
    opportunities = opportunity_cache(settings)
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    history = recovery_history(imbalance, auctions)
    records, delivered = [], []
    complete_dates = set()
    if args.resume and (out / "daily.csv").is_file():
        prior = pd.read_csv(out / "daily.csv")
        if (json.loads((ROOT / "input_manifest.json").read_text()) != manifest
                or prior.duplicated(["date", "mode", "export_first"]).any()
                or not prior.fully_delivered.all()):
            raise ValueError("A resumed replay needs unchanged inputs and unique verified checkpoint rows")
        if not prior.groupby("date").size().eq(3).all():
            raise ValueError("Resume only from complete daily market cases")
        records = prior.to_dict("records")
        complete_dates = set(prior.date)
    opening = None
    with ZipFile(HISTORICAL / "continuous.zip") as book:
        sessions = archive_days(book)
        for day, plan in ledger.groupby("date", sort=True):
            date = str(day.date())
            plan = plan.reset_index(drop=True)
            battery = battery_for_delivery(asset, plan)
            if opening is not None and abs(battery.initial_soc_mwh - opening) > 1e-6:
                raise ValueError(f"{date}: broken overnight handoff")
            if date in complete_dates:
                recorded = prior.loc[prior.date.eq(date)]
                if (not np.allclose(recorded.opening_soc_mwh, battery.initial_soc_mwh, atol=1e-6, rtol=0)
                        or not np.allclose(recorded.closing_soc_mwh, battery.target_soc_mwh, atol=1e-6, rtol=0)):
                    raise ValueError("The checkpoint uses different overnight commitments")
                opening = battery.target_soc_mwh
                continue
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            has_tape = day in sessions and day - pd.Timedelta(days=1) in sessions
            tape, untimed = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)]) if has_tape else ({}, 0)
            active = availability[date] == "Available"
            recovery = len(timeline) - RECOVERY_QUARTERS if active else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            common = (plan, day, study.stages, tape, recovery_premiums(history, day), battery, study.costs, auction, continuous,
                      study.solver, settings["risk_weight"], 2.)
            energy, orders = replay_day(*common, RECENT if has_tape else None, 2. if has_tape else 0., recovery_start=recovery)
            auctions_only = study.replay(day, plan, battery, recovery_start=recovery)
            for case in (energy, auctions_only):
                verify_cash(case)
                if abs(case.soc_mwh.iat[-1] - battery.target_soc_mwh) > 1e-6:
                    raise RuntimeError(f"{date}: market replay missed its midnight charge commitment")
            delivered.append(energy.assign(strategy="Two-day energy markets"))
            batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(), battery,
                                             auction, continuous, 2. if has_tape else 0.))
            atomic_write(opportunities / f"{date}.pickle", pickle.dumps(batches, protocol=pickle.HIGHEST_PROTOCOL))
            if has_tape:
                order_frame = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                check_continuous_fills(day, timeline, plan, energy, batches, order_frame, continuous.fee_eur_mwh)
            cases, menu = None, None
            daily_solutions = {}
            if active:
                raw, _, _, _ = reserve_day(pilot, study, day, plan, battery, auctions_only, history,
                    continuous=energy if has_tape else None, common=common, slippage=2. if has_tape else 0., auction_scenario_policy=None)
                label = "auctions_continuous_afrr" if has_tape else "auctions_afrr"
                cases = {case["export_first"]: case for case in raw if case["case"] == label}
                books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
                menu = capacity_menus(timeline, books, clearings[day].set_index(["delivery_utc", "direction"]),
                                      np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery)
            for order in (False, True):
                if order and not active:
                    records.append({**records[-1], "export_first": True})
                    continue
                case = cases[order] if active else {"net_eur": float(energy.net_eur.sum()), "capacity_eur": 0.,
                    "activation_eur": 0., "fully_delivered": True, "status": "aFRR unavailable"}
                if not case["fully_delivered"] or case["status"] == "unverified clearing":
                    raise RuntimeError(f"{date}: aFRR delivery or clearing verification failed")
                reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu, *pilot.profiles[date],
                                       pilot.energy_limits, order, False, 2.) if active else None
                for mode in ("auctions", "all_markets"):
                    if mode == "auctions" and order:
                        continue
                    selected = tuple(batch for batch in batches if batch.market in AUCTIONS) if mode == "auctions" else batches
                    joint = reserve if mode == "all_markets" else None
                    net = float(auctions_only.net_eur.sum()) if mode == "auctions" else case["net_eur"]
                    key = (mode if has_tape or joint is not None else "energy", order if joint is not None else False)
                    if key not in daily_solutions:
                        daily_solutions[key] = solve_benchmark(plan.price_eur_mwh.to_numpy(), plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(),
                            selected, recovery, 2., battery, study.costs, auction.final_import_fee_eur_mwh, benchmark,
                            joint_reserve=joint, fallback_solver=study.solver if joint is None else None)
                    result = daily_solutions[key]
                    best = max(net, result.feasible_eur) if result.feasible_eur is not None else net
                    if result.upper_eur < best - .02:
                        raise RuntimeError(f"{date}: hindsight excludes a delivered strategy")
                    records.append({"date": date, "mode": mode, "export_first": order, "strategy_eur": net,
                        "conditional_foresight_feasible_eur": best, "conditional_foresight_upper_eur": max(best, result.upper_eur),
                        "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                        "continuous_available": has_tape, "afrr_available": active, "afrr_availability": availability[date],
                        "capacity_eur": case["capacity_eur"] if mode == "all_markets" else 0.,
                        "activation_eur": case["activation_eur"] if mode == "all_markets" else 0., "fully_delivered": True})
            opening = battery.target_soc_mwh
            atomic_write(out / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
            print(f"Replayed {date}", flush=True)
    if delivered:
        filename = "dispatch_continued.csv" if complete_dates else "dispatch.csv"
        atomic_write(out / filename, pd.concat(delivered).to_csv(index=False).encode())
    write_json(out / "replay.json", {**settings, "test_start": args.start, "test_end": args.end,
        "market": "Two-day multi-market replay", "market_input_sha256": hashes,
        "baseline_sha256": fingerprint(args.baseline / "dispatch.csv"),
        "seconds_per_benchmark_solve": args.seconds, "conditional_reference": "Fixed strategy overnight targets",
        "capacity_forecast_sha256": fingerprint(HISTORICAL / "capacity_forecast/intervals.csv"),
        "historical_availability_manifest_sha256": fingerprint(HISTORICAL / "inputs.json")})
    write_json(out / "inputs.json", manifest)


def linked(args):
    settings, _, auctions, imbalance, ledger, asset, auction, study, benchmark, pilot, availability, clearings = study_inputs(args)
    daily = pd.read_csv(args.output / "daily.csv")
    saved_manifest = args.output / "inputs.json"
    if not saved_manifest.is_file():
        saved_manifest = ROOT / "input_manifest.json"
    if not saved_manifest.is_file() or json.loads(saved_manifest.read_text()) != input_manifest():
        raise ValueError("Linked hindsight needs exactly the same recorded inputs as the strategy")
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    opportunities = opportunity_cache(settings)
    cases = (("auctions", False), ("all_markets", False), ("all_markets", True))
    for mode, order in cases:
        if args.mode is not None and args.mode != f"{mode}_{order}":
            continue
        candidate = None
        active = daily.loc[daily["mode"].eq("all_markets") & ~daily.export_first]
        if mode == "all_markets" and not active.afrr_available.any():
            if order:
                candidate = args.output / "linked_all_markets_False.csv"
            elif not active.continuous_available.any():
                candidate = args.output / "linked_auctions_False.csv"
        if candidate is not None and candidate.is_file():
            atomic_write(args.output / f"linked_{mode}_{order}.csv", candidate.read_bytes())
            continue
        days = []
        with ZipFile(HISTORICAL / "continuous.zip") as book:
            sessions = archive_days(book)
            for day, plan in ledger.groupby("date", sort=True):
                plan = plan.reset_index(drop=True)
                date = str(day.date())
                battery = battery_for_delivery(asset, plan)
                timeline = pd.DatetimeIndex(plan.delivery_utc)
                observed = daily.loc[daily.date.eq(date) & daily["mode"].eq(mode) & daily.export_first.eq(order)].iloc[0]
                tape = {}
                active = mode == "all_markets" and observed.afrr_available
                recovery = len(timeline) - RECOVERY_QUARTERS if observed.afrr_available else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
                cached = opportunities / f"{date}.pickle"
                if cached.is_file():
                    batches = pickle.loads(cached.read_bytes())
                    if mode == "auctions":
                        batches = tuple(batch for batch in batches if batch.market in AUCTIONS)
                else:
                    if mode == "all_markets" and observed.continuous_available:
                        tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
                    batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(), battery,
                                                     auction, continuous, 2. if tape else 0.))
                    if mode == "all_markets":
                        atomic_write(cached, pickle.dumps(batches, protocol=pickle.HIGHEST_PROTOCOL))
                menu, reserve = None, None
                if active:
                    books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
                    menu = capacity_menus(timeline, books, clearings[day].set_index(["delivery_utc", "direction"]),
                                          np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery)
                    reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu, *pilot.profiles[date],
                                           pilot.energy_limits, order, False, 2.)
                days.append(DeliveryDay(day, plan.price_eur_mwh.to_numpy(), plan.imbalance_up.to_numpy(),
                    plan.imbalance_down.to_numpy(), batches, recovery, battery.initial_soc_mwh, battery.target_soc_mwh,
                    float(observed.strategy_eur), joint_reserve=reserve))
        # Linked feasible blocks meet at the strategy's recorded boundary charge;
        # priced relaxed cuts cancel, bounding a fully free full-period optimum.
        first, last = pd.Timestamp(args.start), pd.Timestamp(args.end)
        left = float(np.median(days[0].prices[:16])) * asset.discharge_efficiency if str(first.date()) != settings["test_start"] else None
        right = None
        if str(last.date()) != settings["test_end"]:
            next_day = last + pd.Timedelta(days=1)
            prices = auctions.loc[auctions.market.eq(Market.DAY_AHEAD) & auctions.delivery_date.eq(str(next_day.date())), "price_eur_mwh"].to_numpy()
            if not len(prices):
                raise ValueError("The next block's boundary price is required")
            right = float(np.median(prices[:16])) * asset.discharge_efficiency
        report = compare(days, args.block_days, (0., asset.usable_mwh), asset, study.costs,
                         auction.final_import_fee_eur_mwh, 2., benchmark, opening_mark=left, closing_mark=right,
                         checkpoint=args.output / "reference_checkpoints" / hashlib.sha256(json.dumps({
                             "settings": settings, "inputs": json.loads(saved_manifest.read_text()),
                             "baseline": fingerprint(args.baseline / "dispatch.csv"),
                             "code": {name: fingerprint(Path("bess_optimizer") / name) for name in (
                                 "overnight_hindsight.py", "five_market_benchmark.py", "afrr_capacity_hindsight.py",
                                 "reserve_activation.py", "activation_risk.py")},
                             "mode": mode, "export_first": order, "dates": [args.start, args.end],
                             "seconds": args.seconds, "block_days": args.block_days}, sort_keys=True).encode()).hexdigest()
                             / "blocks.csv")
        atomic_write(args.output / f"linked_{mode}_{order}.csv", report.to_csv(index=False).encode())


def summarize():
    recorded_inputs = json.loads((ROOT / "input_manifest.json").read_text())
    if recorded_inputs != input_manifest():
        raise ValueError("The source inputs changed during annual validation")
    settings = json.loads((BASELINE / "run.json").read_text())
    expected = pd.date_range(settings["test_start"], settings["test_end"]).strftime("%Y-%m-%d").tolist()
    records, reports = [], []
    source_files = {}
    for block in BLOCKS:
        folder = ROOT / block
        report = json.loads((folder / "replay.json").read_text())
        for key in ("battery", "costs", "auction_assumptions", "train_end", "calibration_end", "planning"):
            if report[key] != settings[key]:
                raise ValueError(f"{block}: incompatible {key}")
        if report["baseline_sha256"] != fingerprint(BASELINE / "dispatch.csv"):
            raise ValueError("An annual block used a different day-ahead baseline")
        reports.append(report)
        records.append(pd.read_csv(folder / "daily.csv"))
        for path in folder.glob("*.csv"):
            source_files[str(path)] = fingerprint(path)
    daily = pd.concat(records, ignore_index=True)
    if daily.duplicated(["date", "mode", "export_first"]).any() or not daily.fully_delivered.all():
        raise ValueError("Each market case needs one fully delivered record per date")
    result = []
    annual = pd.read_csv(BASELINE / "dispatch.csv")
    strategy = float(annual.loc[annual.strategy.eq("Median forecast"), "net_eur"].sum())
    reference = float(annual.loc[annual.strategy.eq("Perfect foresight"), "net_eur"].sum())
    result.append({"markets": "Day-ahead", "strategy_eur": strategy, "foresight_feasible_eur": reference,
                   "foresight_upper_eur": reference, "capture_min_percent": 100 * strategy / reference,
                   "capture_max_percent": 100 * strategy / reference, "capture_percent": f"{100 * strategy / reference:.1f}"})
    cases = []
    for (mode, order), rows in daily.groupby(["mode", "export_first"]):
        rows = rows.sort_values("date")
        if rows.date.tolist() != expected:
            raise ValueError("Every annual case must retain all delivery dates")
        if (not np.isfinite(rows[["strategy_eur", "conditional_foresight_feasible_eur", "conditional_foresight_upper_eur"]]).all().all()
                or not np.allclose(rows.closing_soc_mwh.iloc[:-1], rows.opening_soc_mwh.iloc[1:], atol=1e-6, rtol=0)
                or abs(rows.opening_soc_mwh.iat[0] - settings["battery"]["initial_soc_mwh"]) > 1e-6
                or abs(rows.closing_soc_mwh.iat[-1] - Battery(**settings["battery"]).target_soc_mwh) > 1e-6):
            raise ValueError("Annual results require finite cash and a continuous physical charge path")
        feasible = upper = 0.
        linked_records = []
        for block, report in zip(BLOCKS, reports, strict=True):
            path = ROOT / block / f"linked_{mode}_{order}.csv"
            linked = pd.read_csv(path)
            selected = rows.loc[rows.date.between(report["test_start"], report["test_end"])]
            if abs(linked.strategy_eur.sum() - selected.strategy_eur.sum()) > .02:
                raise ValueError("Linked hindsight used a different strategy replay")
            feasible += max(float(selected.conditional_foresight_feasible_eur.sum()), float(linked.hindsight_feasible_eur.sum()))
            upper += float(linked.priced_upper_eur.sum())
            linked_records.append(linked)
            source_files[str(path)] = fingerprint(path)
        linked_all = pd.concat(linked_records, ignore_index=True)
        if (not np.allclose(linked_all.closing_mark_eur_mwh.iloc[:-1], linked_all.opening_mark_eur_mwh.iloc[1:], atol=1e-8, rtol=0)
                or not pd.isna(linked_all.opening_mark_eur_mwh.iat[0]) or not pd.isna(linked_all.closing_mark_eur_mwh.iat[-1])):
            raise ValueError("The annual hindsight boundary prices do not cancel")
        actual = float(rows.strategy_eur.sum())
        if not actual <= feasible + .02 <= upper + .04:
            raise ValueError("Full-year hindsight bounds exclude a feasible schedule")
        cases.append({"mode": mode, "export_first": bool(order), "strategy_eur": actual,
                      "foresight_feasible_eur": feasible, "foresight_upper_eur": max(feasible, upper)})
    for mode, label in (("auctions", "Day-ahead + IDA1-3"),
                        ("all_markets", "Day-ahead + IDA1-3 + continuous + aFRR")):
        group = [case for case in cases if case["mode"] == mode]
        if max(case["strategy_eur"] for case in group) - min(case["strategy_eur"] for case in group) > .02:
            raise ValueError("Report activation orders separately when their strategy profits differ")
        actual = group[0]["strategy_eur"]
        feasible = min(case["foresight_feasible_eur"] for case in group)
        upper = max(case["foresight_upper_eur"] for case in group)
        low, high = 100 * actual / upper, 100 * actual / feasible
        result.append({"markets": label, "strategy_eur": actual, "foresight_feasible_eur": feasible,
                       "foresight_upper_eur": upper, "capture_min_percent": low, "capture_max_percent": high,
                       "capture_percent": f"{low:.1f}-{high:.1f}"})
    summary = pd.DataFrame(result)
    summary["gap_min_percent"] = 100 - summary.capture_max_percent
    summary["gap_max_percent"] = 100 - summary.capture_min_percent
    atomic_write(ROOT / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(ROOT / "summary.csv", summary.to_csv(index=False).encode())
    write_json(ROOT / "report.json", {"test_start": settings["test_start"], "test_end": settings["test_end"],
        "delivery_days": len(expected), "planning": settings["planning"], "battery": settings["battery"], "costs": settings["costs"],
        "train_end": settings["train_end"], "calibration_end": settings["calibration_end"],
        "baseline_sha256": fingerprint(BASELINE / "dispatch.csv"), "sources_sha256": source_files,
        "inputs_sha256": recorded_inputs,
        "code_sha256": {str(path): fingerprint(path) for path in [*Path("bess_optimizer").glob("*.py"), Path(__file__)]},
        "continuous_days": int(daily.loc[daily["mode"].eq("all_markets") & ~daily.export_first].continuous_available.sum()),
        "afrr_eligible_days": int(daily.loc[daily["mode"].eq("all_markets") & ~daily.export_first].afrr_available.sum()),
        "benchmark": "Full-period perfect foresight bounded by linked feasible schedules and canceling priced cuts",
        "cases": cases, "summary": result})
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "day-ahead", "forecasts", "markets", "linked", "summarize"))
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--seconds", type=float, default=8.)
    parser.add_argument("--block-days", type=int, default=7)
    parser.add_argument("--mode", choices=("auctions_False", "all_markets_False", "all_markets_True"))
    parser.add_argument("--resume", action="store_true", help="Reuse complete verified daily market checkpoints")
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds <= 0 or args.block_days < 1:
        parser.error("Use a positive solve budget and block length")
    if args.phase == "prepare":
        prepare()
    elif args.phase == "day-ahead":
        day_ahead(args)
    elif args.phase == "markets":
        markets(args)
    elif args.phase == "forecasts":
        study_inputs(args)
    elif args.phase == "summarize":
        summarize()
    else:
        linked(args)


if __name__ == "__main__":
    main()
