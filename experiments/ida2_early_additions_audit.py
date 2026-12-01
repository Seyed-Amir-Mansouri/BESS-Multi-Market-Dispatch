"""Settle every shortlisted early pair using the archived market outcomes."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import AuctionScenarios
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, PATHS, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_early_additions import FORECAST, PROBE, code_fingerprint, early_pairs
from experiments.ida2_market_prints import earlier_prints
from experiments.ida2_move_execution import prepare_paths
from experiments.ida2_paired_cycles import known_paths
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import settlement_exposure


def settle_shortlists(study, day, schedule, battery, stage, later, joint):
    saved = {}

    def capture(_market, delivery, position, offered, limits):
        saved.update(timeline=delivery, committed_mwh=position.copy(), offered=offered, limits=limits)
        return offered, limits

    original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: capture})
    opportunities = market_opportunities(study, day, schedule, battery)
    verify_auction_execution(study, day, schedule, original, battery, opportunities)
    reference = float(original["net_eur"].sum())
    if not saved:
        return reference, []
    timeline = saved["timeline"]
    if not timeline.equals(stage[0].index):
        raise ValueError("IDA2 orders must align with the fixed charge plan")
    eligible = np.arange(len(timeline))
    context = SimpleNamespace(market=ROOT, battery=battery, eligible=eligible, **saved)
    paths, pool, _, _ = joint
    setups = [(FORECAST, paths)]
    observed = known_paths(stage)
    if observed is not None and stage[0]["ida_published_at"].notna().all():
        repeated = AuctionScenarios(np.repeat(observed.prices, PATHS, axis=0), np.repeat(observed.opposing_volume_mw, PATHS, axis=0))
        setups.append((PROBE, {**paths, ROOT: repeated}))
    results, settled = [], {}
    actual_base = counterfactual(study, day, schedule, context, original, (context.offered, context.limits), opportunities, settled)
    if abs(actual_base - reference) > .02:
        raise ValueError(f"{day:%Y-%m-%d}: settlement from the IDA2 gate differs from the fixed reference")
    recovery = recovery_index(timeline)
    for source, prices in setups:
        inputs = study, context.committed_mwh, battery, recovery, stage, later, prices, pool
        cache = {}
        _, initial = settlement_exposure(*inputs, context.offered, context.limits, cache)
        allowance = float(np.abs(initial).sum(axis=1).mean()) + MAX_EXTRA_RECOVERY_MWH
        for order, limit, retained, buy, sell in early_pairs(study, timeline, context.committed_mwh, battery, stage,
                                                            prices[ROOT], context.offered, context.limits):
            settled_eur = counterfactual(study, day, schedule, context, original, (order, limit), opportunities, settled)
            _, change = settlement_exposure(*inputs, order, limit, cache)
            recovery_mwh = float(np.abs(change).sum(axis=1).mean())
            results.append({"date": day.strftime("%Y-%m-%d"), "source": source, "buy_quarter": buy, "sell_quarter": sell,
                            "retained_original_fraction": retained, "within_forecast_recovery_limit": recovery_mwh <= allowance,
                            "gain_eur": settled_eur - reference})
    return reference, results


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    history, forwards, history_audit = recourse_inputs(study)
    tape, tape_audit = earlier_prints(study, args.print_archives)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, day in enumerate(study.dates):
        stage, future = study.stages[ROOT][day], forwards.get(day)
        snapshot = tape.get(day, {}).get("wide")
        if stage[2] is None or future is None or future[2] is None or snapshot is None:
            continue
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
            raise ValueError("The IDA3 forecast must be available before IDA2")
        joint = prepare_paths(history, stage, future, snapshot)
        if joint is None:
            continue
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        original, alternatives = settle_shortlists(study, day, schedule, battery, stage, future, joint)
        if abs(original - fixed.at[day.strftime("%Y-%m-%d"), "net_eur"]) > .02:
            raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the fixed four-auction settlement")
        records.extend(alternatives)
        if i % 7 == 0 or i == len(study.dates) - 1:
            print(f"Audited early-pair settlements through {day:%Y-%m-%d}", flush=True)
    if not records:
        raise ValueError("No eligible early-pair alternatives")
    results = pd.DataFrame(records)
    qualified = results.loc[results["within_forecast_recovery_limit"]]
    descriptions = {}
    for label, days in (("every_shortlisted_pair", results), ("within_recovery_limit", qualified)):
        best = days.groupby(["date", "source"])["gain_eur"].max().unstack().clip(lower=0.).fillna(0.)
        best = best.reindex(index=study.dates.strftime("%Y-%m-%d"), columns=[FORECAST, PROBE], fill_value=0.).rename_axis("date")
        best["either"] = best.max(axis=1)
        descriptions[label] = {"candidates": len(days), "positive_per_day_eur": best.sum().to_dict(),
                               "days_with_gain": best.gt(.02).sum().to_dict()}
        atomic_write(args.output / f"{label}.csv", best.to_csv().encode())
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "uses_settled_outcomes": True, "pair_code_sha256": code_fingerprint(),
               "source_trade_archives_sha256": [fingerprint(p) for p in args.print_archives],
               "forecast_audit": {**audits, "joint_history": history_audit, "earlier_trade_cutoffs": tape_audit},
               "results": descriptions})
    atomic_write(args.output / "counterfactuals.csv", results.to_csv(index=False).encode())
    print(descriptions)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
