"""Compare aFRR capacity quotes and recovery pricing on the signed auction dispatch."""

import argparse
import json
import pickle
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS, replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.omie import atomic_write
from experiments.annual_market_availability import ACTIVATIONS, curve_paths
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, preparation_manifest, require_local_execution
from experiments.forecast_coordination_study import reserve_context
from experiments.linked_afrr_pilot import reserve_day
from experiments.market_scope_replay import CASH, ROOT as SIGNED, recovery_start, scope_inputs
from experiments.recovery_budget_report import tail_mean
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay


PLAN = Path("docs/afrr-strategy-study.json")
PERIOD = "reserve_long"
RECOVERY_PREMIUM_EUR_MWH = 10.
POLICIES = ("control", "capacity_q25", "activation_recovery_guard", "both_bids", "pending_ida1")
BENCHMARK = Path("bess_optimizer/five_market_benchmark.py")


def load_study_inputs():
    folder = CALIBRATION / "prepared"
    frozen = json.loads((folder / "manifest.json").read_bytes())
    live = preparation_manifest()
    if any(frozen[key] != live[key] for key in ("plan_sha256", "inputs", "baseline_sha256")):
        raise ValueError("The prepared auction forecast inputs changed")
    # The prepared forecast artifact lock predates changes to the hindsight solver.
    # This experiment uses the current cash ledger helper and independently
    # compares its control cash in every market against the signed replay.
    if any(live["code"].get(path) != digest for path, digest in frozen["code"].items() if Path(path) != BENCHMARK):
        raise ValueError("Prepared auction forecast code changed")
    audit = json.loads((folder / "audit.json").read_bytes())["prepared_files"]
    for name in ("settings.json", "stages_current.pickle"):
        if fingerprint(folder / name) != audit[name]:
            raise ValueError(f"Prepared calibration artifact changed: {name}")
    settings = json.loads((folder / "settings.json").read_bytes())
    return settings, pickle.loads((folder / "stages_current.pickle").read_bytes())


def lower_capacity_quote(prices):
    """Use q25 for the quote, retaining the registered forecasts above the median.

    The frozen planner also integrates the curve from its quote anchor. This
    experiment changes that weight along with the quote and keeps the original
    probability grid. It is a conservative bid rule, not a recalibrated forecast.
    """
    trial = prices.copy()
    for fields in CAPACITY_QUANTILE_FIELDS:
        trial[fields[4]] = trial[fields[3]]
    return trial


def signed_rows():
    paths = sorted((SIGNED / "replay").glob(f"{PERIOD}-*/daily.csv"))
    daily = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    reserve = daily.loc[daily.case.eq("C") & daily.afrr_available].set_index(["date", "export_first"])
    if not reserve.index.is_unique or not reserve.groupby(level="date").size().eq(2).all():
        raise ValueError("The signed reserve ledger needs both activation orders on each eligible date")
    return reserve, paths


def summaries(daily):
    reference = daily.loc[daily.policy.eq("control")].set_index(["date", "export_first"])
    records = []
    for (policy, order), rows in daily.groupby(["policy", "export_first"], sort=False):
        rows = rows.set_index(["date", "export_first"])
        control = reference.loc[rows.index]
        change = rows.net_eur - control.net_eur
        downside = tail_mean(rows.net_eur)
        records.append({"policy": policy, "export_first": order, "days": len(rows),
                        "net_eur": rows.net_eur.sum(), "change_eur": change.sum(),
                        "change_pct": 100 * change.sum() / control.net_eur.sum(),
                        "worst_day_eur": rows.net_eur.min(), "worst_decile_eur": downside,
                        "worst_decile_change_eur": downside - tail_mean(control.net_eur),
                        "monthly_change_eur": change.groupby(rows.index.get_level_values("date").str[:7]).sum().to_dict(),
                        "awarded_days": int(rows.status.eq("awarded").sum()),
                        "unconfirmed_days": int(rows.status.eq("position unconfirmed").sum()),
                        "missed_days": int(rows.missed_mwh.gt(1e-6).sum()), "missed_mwh": rows.missed_mwh.sum(),
                        "seconds": rows.seconds.sum(), "runtime_p95_seconds": rows.seconds.quantile(.95),
                        "market_cash_eur": rows[CASH].sum().to_dict(),
                        "market_change_eur": (rows[CASH] - control[CASH]).sum().to_dict()})
    return records


def run(args):
    spec, plans, _, dispatch = scope_inputs(PERIOD)
    if not spec["dates"][0] <= args.start <= args.end <= spec["dates"][1]:
        raise ValueError("The historical bid study is limited to the registered Case C archive")
    signed, signed_files = signed_rows()
    dates = sorted(date for date in signed.index.get_level_values("date").unique() if args.start <= date <= args.end)
    if not dates:
        raise ValueError("No signed aFRR-eligible dates in the selected window")
    history, pilot = reserve_context(pd.DatetimeIndex(pd.to_datetime(dates)))
    guarded_recovery = history.assign(imbalance_up=history.imbalance_up - RECOVERY_PREMIUM_EUR_MWH,
                                      imbalance_down=history.imbalance_down + RECOVERY_PREMIUM_EUR_MWH)
    lower = replace(pilot, prices=lower_capacity_quote(pilot.prices))
    strategies = {"control": (pilot, history, False), "capacity_q25": (lower, history, False),
                  "activation_recovery_guard": (pilot, guarded_recovery, False),
                  "both_bids": (lower, guarded_recovery, False), "pending_ida1": (pilot, history, True)}
    settings, stages = load_study_inputs()
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    solver = make_solver("gurobi")
    solver[1].options["Threads"] = 1
    study = BudgetStudy(stages, costs, auction, solver, settings, 2.)
    curves = curve_paths()
    sources = (Path(__file__), PLAN, dispatch, Path("data/balancing.csv"), ACTIVATIONS,
               Path("runs/_verification/annual_market_availability/capacity_forecast/intervals.csv"),
               CALIBRATION / "prepared/manifest.json", CALIBRATION / "prepared/audit.json", BENCHMARK,
               Path("experiments/linked_afrr_pilot.py"), Path("bess_optimizer/afrr_energy.py"),
               Path("bess_optimizer/reserve.py"), *signed_files, *(curves[date] for date in dates))
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = args.output / "manifest.json"
    signature = {"development_only": True, "requested_dates": [args.start, args.end], "eligible_dates": dates,
                 "policies": list(POLICIES), "recovery_premium_eur_mwh": RECOVERY_PREMIUM_EUR_MWH,
                 "sources": {str(path): fingerprint(path) for path in sources}}
    if manifest.exists() and json.loads(manifest.read_bytes()) != signature:
        raise ValueError("Use a fresh output directory when changing decision inputs or parameters")
    write_json(manifest, signature)
    ledger = args.output / "daily.csv"
    records = pd.read_csv(ledger).to_dict("records") if ledger.exists() else []
    completed = {row["date"] for row in records}
    for label in dates:
        if label in completed:
            continue
        day = pd.Timestamp(label)
        plan = plans[label].reset_index(drop=True)
        asset = battery_for_delivery(battery, plan)
        recovery = recovery_start(pd.DatetimeIndex(plan.delivery_utc), True)
        original = study.replay(day, plan, asset, recovery_start=recovery)
        verify_auction_replay(study, day, plan, original, asset, recovery)
        base_cash = replay_market_cash(original)
        for policy, (inputs, pricing_history, pending) in strategies.items():
            start = perf_counter()
            cases, _, _, _ = reserve_day(inputs, study, day, plan, asset, original, pricing_history,
                                         pending_ida1=pending, auction_scenario_policy=None, include_settled_metrics=True)
            seconds = perf_counter() - start
            for case in cases:
                order = case["export_first"]
                if case["status"] == "unverified clearing":
                    raise ValueError(f"{label}: {policy} reserve clearing could not be verified")
                cash = case.get("settled_market_cash", base_cash)
                verify = signed.loc[(label, order), :]
                if abs(case["net_eur"] - sum(cash.values())) > .02 or (policy == "control" and (
                        case["status"] != verify.reserve_status or not np.allclose(
                            [cash[market] for market in MARKET_CASH_FIELDS], verify[CASH].astype(float), atol=.02, rtol=0))):
                    raise ValueError(f"{label}: {policy} failed the signed settlement check")
                records.append({"date": label, "policy": policy, "export_first": order, "status": case["status"],
                                "net_eur": case["net_eur"], "requested_mwh": case["requested_mwh"],
                                "missed_mwh": case["missed_mwh"], "seconds": seconds,
                                **{f"cash_{market}": cash[market] for market in MARKET_CASH_FIELDS}})
        atomic_write(ledger, pd.DataFrame(records).to_csv(index=False).encode())
        print(f"aFRR bid cases verified through {label}", flush=True)
    write_json(args.output / "summary.json", {"development_only": True, "eligible_dates": dates,
               "daily_sha256": fingerprint(ledger), "cases": summaries(pd.DataFrame(records))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-07-18")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--output", type=Path, required=True)
    require_local_execution()
    run(parser.parse_args())
