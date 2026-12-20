"""Recalculate historical portfolio hindsight with IDA1 unavailable to the optimizer."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import PRICE_FIELDS
from experiments.afrr_annual_backfill import read_market
from experiments.afrr_annual_replay import (
    annual_capacity_market, annual_profiles, load_coverage, reference_summary, reserve_forecasts,
)
from experiments.afrr_annual_report import load_shard
from experiments.afrr_bid_evaluation import load_study_inputs, lower_capacity_quote
from experiments.afrr_capacity_book_replay import book_reference_day, solve_reference_days
from experiments.afrr_ida1_headroom import (
    ARCHIVE, END, HANDOFFS, KEYS, ROOT, SKIP, START, input_paths, inputs_match,
)
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.market_scope_replay import CASH, recovery_start
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay


TRIALS = ROOT / "replay-ida1-headroom-v2"
SECONDS = 4.


def without_ida1(study, dates):
    """Keep the auction calendar and day-ahead publication evidence, removing executable IDA1 orders."""
    stages = study.stages[Market.IDA1]
    masked = dict(stages)
    for day in dates:
        rows, estimates, _ = stages[day]
        masked[day] = (rows, estimates, None)
    return replace(study, stages={**study.stages, Market.IDA1: masked})


def checked_reference(observed, restricted, full):
    expected = observed[KEYS].sort_values(KEYS).reset_index(drop=True)
    for frame in (restricted, full):
        if not frame[KEYS].sort_values(KEYS).reset_index(drop=True).equals(expected):
            raise ValueError("Every delivery day needs both matching activation orders and a hindsight certificate")
        if (not np.isfinite(frame[["feasible_eur", "upper_eur", *CASH]].to_numpy()).all()
                or not np.allclose(frame[CASH].sum(axis=1), frame.feasible_eur, rtol=0, atol=.02)
                or frame.upper_eur.lt(frame.feasible_eur - .02).any()):
            raise ValueError("Invalid hindsight cash ledger or solver bound")
    checks = restricted.merge(full[[*KEYS, "upper_eur"]], on=KEYS, suffixes=("", "_full"), validate="one_to_one")
    checks = checks.merge(observed[[*KEYS, "net_eur"]], on=KEYS, validate="one_to_one")
    if (checks["cash_IDA1"].abs().gt(.02).any() or checks.net_eur.gt(checks.feasible_eur + .02).any()
            or checks.feasible_eur.gt(checks.upper_eur_full + .02).any()):
        raise ValueError("The restricted reference includes IDA1 or fails to enclose a verified schedule")
    return checks.drop(columns=["upper_eur_full", "net_eur"]).assign(upper_eur=checks[["upper_eur", "upper_eur_full"]].min(axis=1))


def load_month(trials, month, paths, coverage):
    trial = trials / month
    manifest = json.loads((trial / "manifest.json").read_bytes())
    summary = json.loads((trial / "summary.json").read_bytes())
    if fingerprint(trial / "daily.csv") != summary["daily_sha256"]:
        raise ValueError("The IDA1 strategy ledger differs from its manifest")
    inputs_match(manifest, {str(path): fingerprint(path) for path in paths.values()})
    _, _, _, full = load_shard(ARCHIVE / month)
    observed = pd.read_csv(trial / "daily.csv")
    observed = observed.loc[observed.policy.eq(SKIP)].reset_index(drop=True)
    dates = sorted(observed.date.unique())
    if (dates != summary["dates"] or dates != manifest["eligible_dates"] or set(dates) != set(full.date)
            or observed.duplicated(KEYS).any() or len(observed) != 2 * len(dates)
            or observed["cash_IDA1"].abs().gt(.02).any() or not observed.fully_delivered.all()
            or not np.allclose(observed[CASH].sum(axis=1), observed.net_eur, rtol=0, atol=.02)):
        raise ValueError("The skip strategy and full hindsight must have the same verified calendar and handoffs")
    curves = {label: Path(coverage.at[label, "curve"]) for label in dates}
    if manifest["curves"] != {label: fingerprint(path) for label, path in curves.items()}:
        raise ValueError("The capacity curves differ from those verified in the IDA1 strategy replay")
    return observed, full, curves


def run(trials, month, output, seconds):
    paths = input_paths()
    coverage, _, _ = load_coverage(paths["coverage"], paths["clears"], START, END)
    observed, full, curves = load_month(trials, month, paths, coverage)
    dates = pd.DatetimeIndex(pd.to_datetime(sorted(curves)))
    manifest = {"runner_sha256": fingerprint(Path(__file__)), "month": month,
                "shared_sources": {str(path): fingerprint(path) for path in paths.values()},
                "strategy_sha256": fingerprint(trials / month / "daily.csv"),
                "full_reference_sha256": fingerprint(ARCHIVE / month / "hindsight.csv"),
                "solver_seconds": seconds, "dates": dates.strftime("%Y-%m-%d").tolist()}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Resume the restricted reference with its original data and solver settings")
    write_json(manifest_path, manifest)
    capacity_market_rows = pd.read_csv(paths["clears"])
    capacity_market_rows["delivery_utc"] = pd.to_datetime(capacity_market_rows.delivery_utc, utc=True, format="mixed")
    market = read_market(paths["market"])
    capacity_market = annual_capacity_market(market, capacity_market_rows)
    profiles = annual_profiles(market, paths["activation"], paths["provider"], dates)
    _, prices, _ = reserve_forecasts(market, dates, paths["capacity_forecasts"].parent)
    activation = read_activation_history(paths["market"])
    dispatch = pd.read_csv(paths["dispatch"])
    dispatch["delivery_utc"] = pd.to_datetime(dispatch.delivery_utc, utc=True, format="mixed")
    plans = dict(tuple(dispatch.loc[dispatch.date.isin(curves)].groupby("date")))
    settings, stages = load_study_inputs()
    asset = Battery(**settings["battery"])
    strategy, oracle = make_solver("gurobi"), make_solver("gurobi")
    strategy[1].options["Threads"] = 1
    oracle[1].options.update({"Threads": 1, "TimeLimit": seconds})
    study = BudgetStudy(stages, TradingCosts(**settings["costs"]), AuctionAssumptions(**settings["auction_assumptions"]),
                        strategy, settings)
    restricted = without_ida1(study, dates)
    reference = []
    for day in dates:
        started = perf_counter()
        label = day.date().isoformat()
        checkpoint = output / "days" / f"{label}.json"
        replayed, common = observed.loc[observed.date.eq(label)], full.loc[full.date.eq(label)]
        if checkpoint.is_file():
            reference.extend(json.loads(checkpoint.read_bytes()))
            continue
        plan = plans[label].reset_index(drop=True)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        battery = battery_for_delivery(asset, plan)
        if not np.allclose(replayed[HANDOFFS], [[battery.initial_soc_mwh, battery.target_soc_mwh]] * 2, rtol=0, atol=1e-8):
            raise ValueError(f"{label}: the restricted hindsight must use the strategy charge handoffs")
        batches = available_batches(day, timeline, study.stages, {}, plan.price_eur_mwh.to_numpy(),
                                    battery, study.auction, study.auction, 0.)
        needs_solve = any(batch.market == Market.IDA1.value for batch in batches)
        if needs_solve:
            curve = read_curves(curves[label])
            price = prices.loc[timeline]
            zeros = price[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
            clearing = verify_curves(curve, capacity_market, zeros, round_awards=True)
            if not clearing.matched.all():
                raise ValueError(f"{label}: the archived capacity curve failed clearing reconciliation")
            recovery = recovery_start(timeline, False)
            ordinary = restricted.replay(day, plan, battery, recovery_start=recovery)
            verify_auction_replay(restricted, day, plan, ordinary, battery, recovery)
            energy = {f"cash_{market}": value for market, value in replay_market_cash(ordinary).items()}
            ordinary_candidates = replayed.loc[~replayed.status.eq("awarded")]
            if not ordinary_candidates.empty:
                best = ordinary_candidates.loc[ordinary_candidates.net_eur.idxmax()]
                if best.net_eur > sum(energy.values()):
                    energy = best[CASH].to_dict()
            duty = repeat_call_fractions(activation, timeline)
            if duty is None or common.capacity_access.nunique() != 1:
                raise ValueError(f"{label}: the restricted reference lacks verified reserve access or activation data")
            plain, reserve = book_reference_day(day, plan, energy, battery, restricted, profiles, curve, {}, price, clearing,
                                                duty, extra_prices=(lower_capacity_quote(price),))
            solved = solve_reference_days(plain, reserve, plan, energy, battery, restricted, replayed.to_dict("records"),
                                           oracle, seconds, bool(common.capacity_access.iat[0]))
            print(f"Recalculated no-IDA1 hindsight on {label}", flush=True)
        else:
            solved = common.to_dict("records")
        elapsed = perf_counter() - started
        solved = [{**row, "seconds": elapsed, "reused_unaffected_reference": not needs_solve} for row in solved]
        recovered = checked_reference(replayed, pd.DataFrame(solved), common)
        saved = recovered.to_dict("records")
        write_json(checkpoint, saved)
        reference.extend(saved)
    ledger = output / "hindsight.csv"
    atomic_write(ledger, pd.DataFrame(reference).to_csv(index=False).encode())
    write_json(output / "summary.json", {"hindsight_sha256": fingerprint(ledger), "dates": manifest["dates"]})


def report(trials, shards, output):
    observed, full, restricted = [], [], []
    months = []
    for shard in shards:
        manifest = json.loads((shard / "manifest.json").read_bytes())
        summary = json.loads((shard / "summary.json").read_bytes())
        month = manifest["month"]
        _, _, _, common = load_shard(ARCHIVE / month)
        if (fingerprint(shard / "hindsight.csv") != summary["hindsight_sha256"]
                or fingerprint(trials / month / "daily.csv") != manifest["strategy_sha256"]
                or fingerprint(ARCHIVE / month / "hindsight.csv") != manifest["full_reference_sha256"]):
            raise ValueError("A historical reference or strategy ledger changed")
        replay = pd.read_csv(trials / month / "daily.csv")
        observed.append(replay.loc[replay.policy.eq(SKIP)])
        full.append(common)
        restricted.append(pd.read_csv(shard / "hindsight.csv"))
        months.append(month)
    replay, common, limited = pd.concat(observed), pd.concat(full), pd.concat(restricted)
    if len(set(months)) != len(months) or replay.duplicated(KEYS).any():
        raise ValueError("The restricted report requires distinct calendar months")
    limited = checked_reference(replay, limited, common)
    output.mkdir(parents=True, exist_ok=True)
    atomic_write(output / "restricted-hindsight.csv", limited.to_csv(index=False).encode())
    write_json(output / "report.json", {"months": sorted(months), "dates": sorted(replay.date.unique()),
               "restricted_hindsight_sha256": fingerprint(output / "restricted-hindsight.csv"),
               "reused_days": limited.loc[limited.reused_unaffected_reference, "date"].nunique(),
               "full_market": reference_summary(replay, common), "ida1_unavailable": reference_summary(replay, limited)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    replay = commands.add_parser("run")
    replay.add_argument("--month", required=True)
    replay.add_argument("--seconds", type=float, default=SECONDS)
    compare = commands.add_parser("report")
    compare.add_argument("--shard", action="append", type=Path, required=True)
    for command in (replay, compare):
        command.add_argument("--trials", type=Path, default=TRIALS)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    require_local_execution()
    if args.action == "run":
        run(args.trials, args.month, args.output, args.seconds)
    else:
        report(args.trials, args.shard, args.output)
