"""Backtest provisional aFRR protection at IDA1 against the same day-ahead dispatch."""

import argparse
import json
import logging
from dataclasses import replace
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import read_curves
from bess_optimizer.auction_history import confirmed_issues
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import auction_order
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import reserve_plan
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.rolling_continuous import recovery_history
from experiments.afrr_annual_backfill import END as HISTORY_END, START as HISTORY_START, read_market
from experiments.afrr_annual_replay import (
    ROOT, annual_capacity_market, annual_profiles, confirmed_recovery_conflict, different_day_ahead, load_coverage,
    reserve_forecasts,
)
from experiments.afrr_annual_report import load_shard, write_comparison
from experiments.afrr_bid_evaluation import CALIBRATION, RECOVERY_PREMIUM_EUR_MWH, load_study_inputs, lower_capacity_quote
from experiments.afrr_headroom_trial import signed_scenarios
from experiments.afrr_weekend_headroom import WEEKEND_MEDIAN, WEEKEND_TAIL, weekend_planning_forecasts
from experiments.annual_market_availability import ROOT as HISTORICAL
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import verify_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, TOLERANCE_MWH, ReservePilot, reserve_day, without_reserve
from experiments.market_scope_replay import CASH, recovery_start
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay, verify_independent_fills
from experiments.two_day_results import INPUTS


POLICIES = {"ida1_half_protection": .5, "ida1_full_protection": 1.}
SKIP = "skip_ida1"
START, END = HISTORY_START.isoformat(), HISTORY_END.isoformat()
ARCHIVE = ROOT / "replay-annual-coordinated-v1"
WEEKEND_ARCHIVE = ROOT / "replay-weekend-headroom-v1"
KEYS = ["date", "export_first"]
HANDOFFS = ["opening_mwh", "closing_mwh"]


def known_day_ahead(day, rows, timeline):
    issues = confirmed_issues(rows.volume_report_issued_at.reindex(timeline), Market.DAY_AHEAD.auction_gate(day.date()))
    gate = pd.Timestamp(Market.IDA1.intraday_gate(day.date()))
    return issues.max() if issues.notna().all() and (issues < gate).all() else pd.NaT


def protect_ida1(day, study, plan, battery, valuation, duty):
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    stage = study.stages[Market.IDA1][day]
    known = known_day_ahead(day, stage[0], timeline)
    if pd.isna(known) or stage[2] is None:
        return None, "no verified day-ahead position or IDA1 forecast"
    schedule = (plan.exported_mwh - plan.imported_mwh).to_numpy()
    hours = np.full(len(timeline), .25)
    zeros = np.zeros(len(timeline))
    recovery = recovery_start(timeline, True)
    if not ReserveCommitment(zeros, zeros, 1, TOLERANCE_MWH).baseline_is_feasible(schedule, hours, battery, recovery, None):
        return None, "day-ahead position needs longer charge recovery"
    quantiles = np.stack([valuation[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    weights = expected_capacity_payment(quantiles)
    up, down, _ = reserve_plan(schedule, weights, battery, 1, TOLERANCE_MWH, study.solver,
                               recovery_periods=RECOVERY_QUARTERS, repeat_fractions=duty, combine_full_call=True,
                               mode_specific_efficiency=True)
    return (up, down, known), "provisionally valued"


def protected_order(study, day, battery, commitment, market, timeline, schedule, offered, limits):
    if not (commitment.up_mw.any() or commitment.down_mw.any()):
        return offered, limits
    recovery = recovery_start(timeline, True)
    hours = np.full(len(timeline), .25)
    if not commitment.baseline_is_feasible(schedule, hours, battery, recovery, TOLERANCE_MWH):
        raise ValueError(f"{day.date()}: the provisional reserve basket cannot be delivered from the known position")
    revised, quotes = auction_order(study.stages[market][day], timeline, schedule, battery, study.costs, study.auction,
                                    study.solver, study.settings["risk_weight"], TOLERANCE_MWH,
                                    recovery_start=recovery, reserve=commitment, market=market)
    verify_independent_fills(schedule, revised, battery, recovery_start(timeline, False), TOLERANCE_MWH)
    for filled in (np.maximum(revised, 0), np.minimum(revised, 0)):
        if not commitment.baseline_is_feasible(schedule + filled * hours, hours, battery, recovery, TOLERANCE_MWH):
            raise ValueError(f"{day.date()}: an adverse IDA1 fill failed provisional reserve protection")
    return revised, quotes


class ProtectedStudy(BudgetStudy):
    def __init__(self, base, commitment):
        super().__init__(base.stages, base.costs, base.auction, base.solver, base.settings)
        self.commitment = commitment

    def order_policies(self, day, battery):
        return {Market.IDA1: partial(protected_order, self, day, battery, self.commitment)}


def no_ida1_snapshot(plan):
    return plan[["delivery_utc"]].assign(
        scheduled_mwh=plan.exported_mwh - plan.imported_mwh, ida1_bid_mw=0., ida1_limit_eur_mwh=np.nan,
        ida1_filled_mwh=0., ida1_trade_eur=0., ida1_fee_eur=0., ida1_revenue_tax_eur=0., ida1_position_known_at=pd.NaT,
    )


def evaluate(day, plan, battery, study, pilot, guarded_history, policy, planning_seconds):
    started = perf_counter()
    ordinary = recovery_start(pd.DatetimeIndex(plan.delivery_utc), False)
    skipped = no_ida1_snapshot(plan) if policy == SKIP else None
    auctions = study.replay(day, plan, battery, recovery_start=ordinary, ida1_snapshot=skipped)
    verify_auction_replay(study, day, plan, auctions, battery, ordinary)
    if confirmed_recovery_conflict(day, plan, auctions, battery, study):
        cases = without_reserve(day.date().isoformat(), {"auctions_afrr": auctions}, "short recovery unavailable")
    else:
        cases, _, _, _ = reserve_day(pilot, study, day, plan, battery, auctions, guarded_history, pending_ida1=True,
                                    auction_scenario_policy=None, include_settled_metrics=True)
    elapsed = planning_seconds + perf_counter() - started
    if len(cases) != 2 or any(case["status"] == "unverified clearing" for case in cases):
        raise ValueError(f"{day.date()}: every policy needs both verified activation orders")
    normal_cash = replay_market_cash(auctions)
    report = []
    for case in cases:
        cash = case.get("settled_market_cash", normal_cash)
        if not np.isfinite(case["net_eur"]) or abs(sum(cash.values()) - case["net_eur"]) > .02:
            raise ValueError(f"{day.date()}: settlement differs from the market cash ledger")
        report.append({"date": day.date().isoformat(), "policy": policy, "export_first": case["export_first"],
                       "status": case["status"], "fully_delivered": case["fully_delivered"], "net_eur": case["net_eur"],
                       "missed_mwh": case["missed_mwh"], "requested_mwh": case["requested_mwh"],
                       "opening_mwh": battery.initial_soc_mwh, "closing_mwh": battery.target_soc_mwh, "seconds": elapsed,
                       "continuous_available": False, **{f"cash_{market}": amount for market, amount in cash.items()}})
    return report, auctions


def trial_day(day, plan, battery, study, pilot, guarded, valuation, duty, plan_seconds):
    base, standard = evaluate(day, plan, battery, study, pilot, guarded, "weekend_headroom_parent", plan_seconds)
    started = perf_counter()
    provision, status = protect_ida1(day, study, plan, battery, valuation, duty)
    preparation = perf_counter() - started
    diagnostics = {"date": day.date().isoformat(), "status": status, "seconds_to_size_provisional_reserve": preparation,
                   "ida1_gate": pd.Timestamp(Market.IDA1.intraday_gate(day.date())).isoformat()}
    output = list(base)
    for policy, fraction in POLICIES.items():
        if provision is not None:
            up, down, known = provision
            commitment = ReserveCommitment(np.floor(fraction * up), np.floor(fraction * down), 1, TOLERANCE_MWH,
                                           repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)
        else:
            commitment, known = None, None
        has_provision = commitment is not None and (commitment.up_mw.any() or commitment.down_mw.any())
        if has_provision:
            rows, auctions = evaluate(day, plan, battery, ProtectedStudy(study, commitment), pilot, guarded, policy,
                                      plan_seconds + preparation)
        else:
            rows = [{**row, "policy": policy, "seconds": row["seconds"] + preparation} for row in base]
            auctions = standard
        output.extend(rows)
        diagnostics["da_observed_before_ida1"] = None if known is None else known.isoformat()
        diagnostics[f"{policy}_mw_quarters"] = int(commitment.up_mw.sum() + commitment.down_mw.sum()) if has_provision else 0
        diagnostics[f"{policy}_changed_bids"] = int((~np.isclose(auctions.ida1_bid_mw, standard.ida1_bid_mw)).sum())
        diagnostics[f"{policy}_changed_fills"] = int((~np.isclose(auctions.ida1_filled_mwh, standard.ida1_filled_mwh)).sum())
    diagnostics["standard_ida1_bids"] = int(standard.ida1_bid_mw.ne(0.).sum())
    diagnostics["standard_ida1_fills"] = int(standard.ida1_filled_mwh.ne(0.).sum())
    if diagnostics["standard_ida1_bids"]:
        skipped, _ = evaluate(day, plan, battery, study, pilot, guarded, SKIP, plan_seconds)
    else:
        skipped = [{**row, "policy": SKIP} for row in base]
    output.extend(skipped)
    return output, diagnostics


def input_paths():
    verified = ROOT / "verified-year"
    return {"coverage": ROOT / "first-reconciled-coverage/coverage.csv", "clears": verified / "capacity-clears.csv",
            "market": verified / "market-filled.csv", "activation": verified / "activation-filled.csv",
            "provider": verified / "provider-activation.csv", "dispatch": verify_prepared() / "dispatch_annual.csv",
            "omie": INPUTS / "omie.csv", "esios": INPUTS / "esios.csv", "gas": INPUTS / "mibgas.csv",
            "stages": CALIBRATION / "prepared/stages_current.pickle", "settings": CALIBRATION / "prepared/settings.json",
            "forecast_audit": CALIBRATION / "prepared/audit.json",
            "capacity_screen": HISTORICAL / "capacity_forecast/screen.json",
            "capacity_forecasts": HISTORICAL / "capacity_forecast/intervals.csv"}


def inputs_match(manifest, sources):
    archived = {Path(path.replace("\\", "/")).name: sha for path, sha in manifest["sources"].items()}
    optional = {"mibgas.csv", "stages_current.pickle"}
    if any(archived.get(Path(path).name) != sha for path, sha in sources.items()
           if Path(path).name not in optional or Path(path).name in archived):
        raise ValueError("Current and archived replay inputs differ")


def run(start, end, selected, output, planning_seconds):
    if not START <= start <= end <= END:
        raise ValueError("IDA1 development is limited to the registered annual historical window")
    paths = input_paths()
    coverage, eligible, _ = load_coverage(paths["coverage"], paths["clears"], START, END)
    dates = eligible[(eligible >= start) & (eligible <= end)]
    if selected:
        if not set(selected).issubset(dates):
            raise ValueError("Explicit dates must have verified capacity and activation within the delivery window")
        dates = pd.Index(sorted(set(selected)))
    if not len(dates):
        raise ValueError("No matched delivery days in the requested period")
    dated = pd.DatetimeIndex(pd.to_datetime(dates))
    sources = {str(path): fingerprint(path) for path in paths.values()}
    manifest = {"development_only": True, "eligible_dates": dates.tolist(), "sources": sources,
                "curves": {label: fingerprint(Path(coverage.loc[label, "curve"])) for label in dates},
                "runner_sha256": fingerprint(Path(__file__)),
                "protection_fractions": POLICIES, "planning_budget_seconds": planning_seconds,
                "capacity_valuation": "28 prior delivery days, three-day lag, separate weekend distribution"}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("The IDA1 replay must retain its original settings and dated inputs")
    write_json(manifest_path, manifest)
    market = read_market(paths["market"])
    market_clears = pd.read_csv(paths["clears"])
    market_clears["delivery_utc"] = pd.to_datetime(market_clears.delivery_utc, utc=True, format="mixed")
    capacity_market = annual_capacity_market(market, market_clears)
    capacity_history = read_activation_history(paths["market"])
    profiles = annual_profiles(market, paths["activation"], paths["provider"], dated)
    before_da, at_capacity, _ = reserve_forecasts(market, dated, paths["capacity_forecasts"].parent)
    weekends, _ = weekend_planning_forecasts(market, dated, before_da)
    imbalance = pd.read_csv(paths["esios"], usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    auctions = pd.read_csv(paths["omie"], usecols=["delivery_utc", "market", "price_eur_mwh"])
    dispatch = pd.read_csv(paths["dispatch"])
    for frame in (imbalance, auctions, dispatch):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    history = recovery_history(imbalance.set_index("delivery_utc"), auctions)
    guarded = history.assign(imbalance_up=history.imbalance_up - RECOVERY_PREMIUM_EUR_MWH,
                             imbalance_down=history.imbalance_down + RECOVERY_PREMIUM_EUR_MWH)
    plans = dict(tuple(dispatch.loc[dispatch.date.isin(dates)].groupby("date")))
    settings, stages = load_study_inputs()
    asset = Battery(**settings["battery"])
    solver, planning = make_solver("gurobi"), make_solver("gurobi")
    solver[1].options["Threads"] = 1
    planning[1].options.update({"Threads": 1, "TimeLimit": planning_seconds})
    study = BudgetStudy(stages, TradingCosts(**settings["costs"]), AuctionAssumptions(**settings["auction_assumptions"]),
                        solver, settings)
    scenarios = signed_scenarios(plans, dates, settings)
    daily, diagnostics = [], []
    for day in dated:
        label = day.date().isoformat()
        path = output / "days" / f"{label}.json"
        if path.exists():
            saved = json.loads(path.read_bytes())
            daily.extend(saved["strategy"])
            diagnostics.append(saved["ida1"])
            continue
        plan = plans[label].reset_index(drop=True)
        battery = battery_for_delivery(asset, plan)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        duty = repeat_call_fractions(capacity_history, timeline)
        if duty is None or label not in profiles:
            raise ValueError(f"{label}: verified activation profile or lagged call forecast is missing")
        started = perf_counter()
        plan, _ = different_day_ahead(plan, battery, study, weekends[WEEKEND_TAIL].loc[timeline], scenarios[label], duty, planning)
        planning_time = perf_counter() - started
        curve = read_curves(Path(coverage.loc[label, "curve"]))
        pilot = ReservePilot(lower_capacity_quote(at_capacity.loc[timeline]), market, {day: curve}, profiles,
                             capacity_history, EnergyPriceLimits(-1000., 1000.), {}, initial_capacity_market=capacity_market)
        rows, audit = trial_day(day, plan, battery, study, pilot, guarded, weekends[WEEKEND_MEDIAN].loc[timeline], duty, planning_time)
        write_json(path, {"strategy": rows, "ida1": audit})
        daily.extend(rows)
        diagnostics.append(audit)
        print(f"Checked provisional IDA1 reserve on {label}", flush=True)
    daily_path = output / "daily.csv"
    atomic_write(daily_path, pd.DataFrame(daily).to_csv(index=False).encode())
    atomic_write(output / "ida1.csv", pd.DataFrame(diagnostics).to_csv(index=False).encode())
    write_json(output / "summary.json", {"dates": dates.tolist(), "daily_sha256": fingerprint(daily_path)})


def report(shards, output):
    required = {"weekend_headroom_parent", SKIP, *POLICIES}
    reports = []
    evidence = []
    curves = {}
    for shard in shards:
        summary = json.loads((shard / "summary.json").read_bytes())
        manifest = json.loads((shard / "manifest.json").read_bytes())
        if fingerprint(shard / "daily.csv") != summary["daily_sha256"] or manifest["eligible_dates"] != summary["dates"]:
            raise ValueError("The replay does not match the finalized strategy ledger")
        if manifest["runner_sha256"] != fingerprint(Path(__file__)) or set(curves).intersection(manifest["curves"]):
            raise ValueError("Use one IDA1 runner revision and distinct delivery dates for all shards")
        curves.update(manifest["curves"])
        daily = pd.read_csv(shard / "daily.csv")
        reports.append(daily)
        evidence.append(manifest["sources"])
    daily = pd.concat(reports, ignore_index=True)
    if (daily.duplicated([*KEYS, "policy"]).any() or set(daily.policy) != required
            or daily.groupby(KEYS).policy.nunique().ne(len(required)).any()
            or daily.groupby("date").export_first.nunique().ne(2).any()
            or not np.allclose(daily[CASH].sum(axis=1), daily.net_eur, rtol=0, atol=.02)
            or any(paths != evidence[0] for paths in evidence)):
        raise ValueError("Inconsistent replay dates, policies, activation orders, input files or cash")
    references, controls = [], []
    for month, rows in daily.groupby(daily.date.str[:7]):
        dated = set(rows.date)
        manifest, _, archive, reference = load_shard(ARCHIVE / month)
        inputs_match(manifest, evidence[0])
        inputs_match(manifest, {f"afrr_curves_{label}.xls": curves[label] for label in dated})
        weekends = {label for label in dated if pd.Timestamp(label).day_of_week >= 5}
        control = archive.loc[archive.date.isin(dated) & archive.policy.eq("control")]
        parent = archive.loc[archive.date.isin(dated - weekends) & archive.policy.eq("coordinated")]
        if weekends:
            manifest, _, prior, _ = load_shard(WEEKEND_ARCHIVE / month)
            inputs_match(manifest, evidence[0])
            parent = pd.concat([parent, prior.loc[prior.date.isin(weekends) & prior.policy.eq(WEEKEND_TAIL)]])
        parent = parent.set_index(KEYS).sort_index()
        replicated = rows.loc[rows.policy.eq("weekend_headroom_parent")].set_index(KEYS).sort_index()
        fields = [*CASH, *HANDOFFS, "requested_mwh", "missed_mwh"]
        if not replicated.index.equals(parent.index) or not np.allclose(replicated[fields], parent[fields], rtol=0, atol=.02):
            raise ValueError(f"{month}: the paired run did not reproduce the archived weekend headroom parent")
        fixed = rows.merge(parent[["cash_DA", *HANDOFFS]], on=KEYS, suffixes=("", "_parent"), validate="many_to_one")
        fields = ["cash_DA", *HANDOFFS]
        if not np.allclose(fixed[fields], fixed[[f"{name}_parent" for name in fields]], rtol=0, atol=.02):
            raise ValueError(f"{month}: an IDA1 policy changed day-ahead cash or charge handoffs")
        references.append(reference.loc[reference.date.isin(dated)])
        controls.append(control)
    reference = pd.concat(references, ignore_index=True)
    witness = daily.merge(reference[[*KEYS, "feasible_eur"]], on=KEYS, validate="many_to_one")
    if len(witness) != len(daily) or witness.net_eur.gt(witness.feasible_eur + .02).any():
        raise ValueError("Recalculate hindsight for an unverified strategy or a new feasible schedule")
    write_comparison(pd.concat([daily, *controls], ignore_index=True), reference, output,
                     {"study": "IDA1 provisional reserve protection", "unchanged_joint_hindsight": True,
                      "shards": [str(path) for path in shards]})
    atomic_write(output / "ida1.csv", pd.concat([pd.read_csv(shard / "ida1.csv") for shard in shards]).to_csv(index=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    replay = commands.add_parser("run")
    replay.add_argument("--start", default=START)
    replay.add_argument("--end", default=END)
    replay.add_argument("--date", action="append", default=[])
    replay.add_argument("--output", type=Path, required=True)
    replay.add_argument("--planning-seconds", type=float, default=6.)
    compare = commands.add_parser("report")
    compare.add_argument("--shard", action="append", type=Path, required=True)
    compare.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    require_local_execution()
    if args.action == "run":
        run(args.start, args.end, args.date, args.output, args.planning_seconds)
    else:
        report(args.shard, args.output)
