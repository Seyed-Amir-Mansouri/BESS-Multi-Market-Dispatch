"""Test volume-specific aFRR capacity bids on the weekend strategy that skips IDA1."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers
from bess_optimizer.rolling_continuous import recovery_history
from experiments.afrr_annual_backfill import read_market
from experiments.afrr_annual_replay import (
    ROOT, annual_capacity_market, annual_profiles, different_day_ahead, load_coverage, reserve_forecasts,
)
from experiments.afrr_annual_report import retain_feasible_reference, write_comparison
from experiments.afrr_bid_evaluation import RECOVERY_PREMIUM_EUR_MWH, load_study_inputs, lower_capacity_quote
from experiments.afrr_book_input_validation import read_validated_capacity_books
from experiments.afrr_capacity_book_replay import apply_book_bids, book_reference_day, solve_reference_days
from experiments.afrr_headroom_trial import signed_scenarios
from experiments.afrr_ida1_headroom import END, HANDOFFS, KEYS, SKIP, START, evaluate, input_paths
from experiments.afrr_ida1_reference import TRIALS, load_month, without_ida1
from experiments.afrr_weekend_headroom import WEEKEND_TAIL, weekend_planning_forecasts
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.linked_afrr_pilot import ReservePilot
from experiments.market_scope_replay import CASH
from experiments.recovery_budget_study import BudgetStudy


BOOKS = "skip_ida1_with_book_bids"
CONTROL = "control"
RESTRICTED = ROOT / "report-ida1-restricted-hindsight-v1"
SHARDS = ROOT / "replay-ida1-book-bids-v1"
REPORT = ROOT / "report-ida1-book-bids-full-year-v1"


def load_reference():
    ledger = RESTRICTED / "restricted-hindsight.csv"
    receipt = json.loads((RESTRICTED / "report.json").read_bytes())
    if fingerprint(ledger) != receipt["restricted_hindsight_sha256"]:
        raise ValueError("The archived no-IDA1 reference changed")
    return pd.read_csv(ledger), receipt


def verify_strategy(parent, replayed, tested):
    archived = parent.set_index(KEYS).sort_index()
    control = pd.DataFrame(replayed).set_index(KEYS).sort_index()
    candidate = pd.DataFrame(tested).set_index(KEYS).sort_index()
    if not (archived.index.is_unique and archived.index.equals(control.index) and control.index.equals(candidate.index)
            and len(archived) == 2 and set(archived.index.get_level_values("export_first")) == {False, True}):
        raise ValueError("All strategies must cover the same day and both activation orders")
    if not (archived.status.equals(control.status)
            and np.allclose(archived[CASH], control[CASH], atol=.02, rtol=0)
            and np.allclose(archived[["requested_mwh", "missed_mwh"]], control[["requested_mwh", "missed_mwh"]],
                            atol=1e-6, rtol=0)):
        raise ValueError(f"{archived.index[0][0]}: the reproduced control differs from the archived policy")
    for frame in (control, candidate):
        if (not np.allclose(archived[HANDOFFS], frame[HANDOFFS], atol=1e-8, rtol=0)
                or not np.allclose(archived[["cash_DA", "cash_IDA1", "cash_Continuous"]],
                                   frame[["cash_DA", "cash_IDA1", "cash_Continuous"]], atol=.02, rtol=0)
                or not np.allclose(frame[CASH].sum(axis=1), frame.net_eur, atol=.02, rtol=0)
                or frame.status.eq("unverified clearing").any()):
            raise ValueError("The capacity bid replay changed a fixed position, charge handoff or market scope")


def match_reference(fresh, archived, strategy):
    matched = retain_feasible_reference(fresh, archived)
    if (not np.isfinite(matched[["feasible_eur", "upper_eur", *CASH]]).all().all()
            or matched["cash_IDA1"].abs().gt(.02).any()
            or matched["cash_Continuous"].abs().gt(.02).any()
            or not np.allclose(matched[CASH].sum(axis=1), matched.feasible_eur, atol=.02, rtol=0)
            or matched.feasible_eur.gt(matched.upper_eur + .02).any()):
        raise ValueError("The expanded reference needs a valid cash ledger in the same market scope")
    paired = strategy.merge(matched[KEYS + ["feasible_eur"]], on=KEYS, how="left", validate="many_to_one")
    if paired.feasible_eur.isna().any() or paired.loc[paired.fully_delivered].eval("net_eur > feasible_eur + .02").any():
        raise ValueError("The expanded reference fails to enclose a verified strategy schedule")
    return matched


def reference_for_day(day, plan, signed, battery, study, profiles, curve, menu, price, capacity_market,
                      duty, rows, auctions, oracle, seconds, archived):
    if not any(menu.values()) or not archived.capacity_access.any():
        return archived.assign(expanded_menu=False, reference_seconds=0.)
    if not archived.capacity_access.all():
        raise ValueError("The capacity gate must be the same for both activation orders")
    started = perf_counter()
    zero = price[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
    clearing = verify_curves(curve, capacity_market, zero, round_awards=True)
    if not clearing.matched.all():
        raise ValueError(f"{day.date()}: capacity no longer reconciles with the original clearing")
    energy = {f"cash_{market}": amount for market, amount in replay_market_cash(auctions).items()}
    ordinary = [row for row in rows if row["fully_delivered"] and row["status"] != "awarded"]
    if ordinary:
        best = max(ordinary, key=lambda row: row["net_eur"])
        if best["net_eur"] > sum(energy.values()):
            energy = {key: best[key] for key in CASH}
    plain, reserved = book_reference_day(day, signed, energy, battery, study, profiles, curve, menu, price, clearing,
                                         duty, extra_prices=(lower_capacity_quote(price),))
    _, earlier = book_reference_day(day, signed, energy, battery, study, profiles, curve, {}, price, clearing,
                                    duty, extra_prices=(lower_capacity_quote(price),))
    if earlier.joint_reserve.menus == reserved.joint_reserve.menus:
        return archived.assign(expanded_menu=False, reference_seconds=perf_counter() - started)
    solved = solve_reference_days(plain, reserved, plan, energy, battery, study, rows, oracle, seconds, True)
    return pd.DataFrame(solved).assign(expanded_menu=True, reference_seconds=perf_counter() - started)


def run(month, output, selected, bid_seconds, reference_seconds):
    paths = input_paths()
    coverage, _, _ = load_coverage(paths["coverage"], paths["clears"], START, END)
    parent, _, curves = load_month(TRIALS, month, paths, coverage)
    reference, receipt = load_reference()
    labels = sorted(set(selected) if selected else curves)
    if not labels or not set(labels) <= curves.keys():
        raise ValueError("Select verified delivery days within one registered historical month")
    lookback = {(pd.Timestamp(label) - pd.Timedelta(days=lag)).date().isoformat()
                for label in labels for lag in range(CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS + 1)}
    history = pd.read_csv(paths["coverage"])
    earlier = history.loc[history.date.isin(lookback) & history.capacity_status.eq("Verified")]
    history_curves = earlier.curve.map(Path)
    source_paths = [*paths.values(), *history_curves, *(curves[label] for label in labels),
                    TRIALS / month / "daily.csv", TRIALS / month / "manifest.json",
                    Path(__file__), Path("experiments/afrr_capacity_book_replay.py"),
                    Path("experiments/afrr_fixed_quote_book_sizing.py"), Path("experiments/afrr_book_input_validation.py"),
                    Path("bess_optimizer/reserve_acceptance.py"), Path("bess_optimizer/afrr_capacity_hindsight.py")]
    archive = json.loads((TRIALS / month / "manifest.json").read_bytes())
    manifest = {"month": month, "dates": labels, "historical_development_only": True, "bid_seconds": bid_seconds,
                "reference_seconds": reference_seconds, "planning_seconds": archive["planning_budget_seconds"],
                "restricted_reference_sha256": receipt["restricted_hindsight_sha256"],
                "sources": {str(path): fingerprint(path) for path in dict.fromkeys(source_paths)}}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Resume the capacity book comparison with its original inputs and solver budgets")
    write_json(manifest_path, manifest)
    dates = pd.DatetimeIndex(pd.to_datetime(labels))
    clearings = pd.read_csv(paths["clears"])
    clearings["delivery_utc"] = pd.to_datetime(clearings.delivery_utc, utc=True, format="mixed")
    market = read_market(paths["market"])
    capacity_market = annual_capacity_market(market, clearings)
    market_input = output / "audited-capacity-market.csv"
    atomic_write(market_input, capacity_market.reset_index().to_csv(index=False).encode())
    books = read_validated_capacity_books(history_curves, market_input) if len(history_curves) else {}
    profiles = annual_profiles(market, paths["activation"], paths["provider"], dates)
    before_da, at_capacity, _ = reserve_forecasts(market, dates, paths["capacity_forecasts"].parent)
    weekend, _ = weekend_planning_forecasts(market, dates, before_da)
    activation = read_activation_history(paths["market"])
    imbalance = pd.read_csv(paths["esios"], usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    auctions = pd.read_csv(paths["omie"], usecols=["delivery_utc", "market", "price_eur_mwh"])
    dispatch = pd.read_csv(paths["dispatch"])
    for frame in (imbalance, auctions, dispatch):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    history = recovery_history(imbalance.set_index("delivery_utc"), auctions)
    guarded = history.assign(imbalance_up=history.imbalance_up - RECOVERY_PREMIUM_EUR_MWH,
                             imbalance_down=history.imbalance_down + RECOVERY_PREMIUM_EUR_MWH)
    plans = dict(tuple(dispatch.loc[dispatch.date.isin(labels)].groupby("date")))
    settings, stages = load_study_inputs()
    asset = Battery(**settings["battery"])
    solver, planning, oracle = (make_solver("gurobi") for _ in range(3))
    solver[1].options["Threads"] = 1
    planning[1].options.update({"Threads": 1, "TimeLimit": manifest["planning_seconds"]})
    oracle[1].options.update({"Threads": 1, "TimeLimit": reference_seconds})
    study = without_ida1(BudgetStudy(stages, TradingCosts(**settings["costs"]),
                                    AuctionAssumptions(**settings["auction_assumptions"]), solver, settings), dates)
    scenarios = signed_scenarios(plans, labels, settings)
    records, references = [], []
    for day, label in zip(dates, labels, strict=True):
        checkpoint = output / "days" / f"{label}.json"
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_bytes())
        else:
            signed = plans[label].reset_index(drop=True)
            timeline = pd.DatetimeIndex(signed.delivery_utc)
            battery = battery_for_delivery(asset, signed)
            duty = repeat_call_fractions(activation, timeline)
            if duty is None or label not in profiles:
                raise ValueError(f"{label}: missing activation assumptions")
            started = perf_counter()
            plan, _ = different_day_ahead(signed, battery, study, weekend[WEEKEND_TAIL].loc[timeline],
                                         scenarios[label], duty, planning)
            planning_time = perf_counter() - started
            price = at_capacity.loc[timeline]
            curve = read_curves(curves[label])
            pilot = ReservePilot(price, market, {day: curve}, profiles, activation, EnergyPriceLimits(-1000., 1000.),
                                 {}, initial_capacity_market=capacity_market)
            base, ordinary = evaluate(day, plan, battery, study, replace(pilot, prices=lower_capacity_quote(price)),
                                      guarded, SKIP, planning_time)
            base = [dict(row, policy=CONTROL, planning_seconds=planning_time) for row in base]
            started = perf_counter()
            quantiles = np.stack([price[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
            offers = capacity_offers(books, timeline, quantiles, (battery.export_mw, battery.import_mw))
            menu, evidence = offers if offers is not None else ({}, {})
            menu_seconds = perf_counter() - started
            trial = apply_book_bids(day, plan, battery, study, pilot, duty, guarded, menu, bid_seconds, base, BOOKS, menu_seconds)
            if not menu:
                trial = [dict(row, seconds=row["seconds"] + menu_seconds) for row in trial]
            verify_strategy(parent.loc[parent.date.eq(label)], base, trial)
            rows = base + trial
            archived = reference.loc[reference.date.eq(label)].copy()
            expanded = reference_for_day(day, plan, signed, battery, study, profiles, curve, menu, price,
                                         capacity_market, duty, rows, ordinary, oracle, reference_seconds, archived)
            matched = match_reference(expanded, archived, pd.DataFrame(rows))
            saved = {"strategy": rows, "hindsight": matched.to_dict("records"), "earlier_books": evidence}
            write_json(checkpoint, saved)
            print(f"{label} {trial[0]['book_bid_status']}, net change €{trial[0]['net_eur'] - base[0]['net_eur']:+.2f}", flush=True)
        records.extend(saved["strategy"])
        references.extend(saved["hindsight"])
    files = {"daily.csv": records, "hindsight.csv": references}
    for name, rows in files.items():
        atomic_write(output / name, pd.DataFrame(rows).to_csv(index=False).encode())
    write_json(output / "summary.json", {name: fingerprint(output / name) for name in files})


def report(shards, output):
    archived, receipt = load_reference()
    manifests, daily, hindsight = [], [], []
    for path in shards:
        manifest = json.loads((path / "manifest.json").read_bytes())
        summary = json.loads((path / "summary.json").read_bytes())
        if (manifest["restricted_reference_sha256"] != receipt["restricted_hindsight_sha256"]
                or any(fingerprint(path / name) != summary[name] for name in ("daily.csv", "hindsight.csv"))):
            raise ValueError("A capacity book comparison shard differs from its manifest")
        manifests.append(manifest)
        daily.append(pd.read_csv(path / "daily.csv"))
        hindsight.append(pd.read_csv(path / "hindsight.csv"))
    strategy, reference = pd.concat(daily, ignore_index=True), pd.concat(hindsight, ignore_index=True)
    labels = sorted(strategy.date.unique())
    if (sorted(label for manifest in manifests for label in manifest["dates"]) != labels
            or strategy.duplicated(KEYS + ["policy"]).any()
            or not strategy.groupby("date").policy.apply(lambda series: sorted(series) == sorted([CONTROL, BOOKS] * 2)).all()):
        raise ValueError("Supply both policies on disjoint delivery days")
    archive = archived.loc[archived.date.isin(labels)]
    reference = match_reference(reference, archive, strategy)
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("daily.csv", strategy), ("expanded-hindsight.csv", reference), ("parent-hindsight.csv", archive)):
        atomic_write(output / name, frame.to_csv(index=False).encode())
    write_comparison(strategy, reference, output, {"control": "weekend reserve headroom without IDA1",
                     "registered_calendar_complete": labels == receipt["dates"],
                     "expanded_menu_days": reference.loc[reference.expanded_menu, "date"].nunique(),
                     "comparison_sources": {str(path): fingerprint(path / "summary.json") for path in shards}})


if __name__ == "__main__":
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    replay = commands.add_parser("run")
    replay.add_argument("month")
    replay.add_argument("--output", type=Path)
    replay.add_argument("--date", action="append", default=[])
    replay.add_argument("--bid-seconds", type=float, default=6.)
    replay.add_argument("--reference-seconds", type=float, default=4.)
    comparison = commands.add_parser("report")
    comparison.add_argument("--shard", type=Path, action="append", required=True)
    comparison.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    if args.action == "run":
        run(args.month, args.output or SHARDS / args.month, args.date, args.bid_seconds, args.reference_seconds)
    else:
        report(args.shard, args.output)
