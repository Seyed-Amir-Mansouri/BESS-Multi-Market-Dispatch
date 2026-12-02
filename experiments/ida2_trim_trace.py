"""Attribute selected held-out IDA2 reductions without changing the frozen rule."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import PRIMARY_DATES, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT, LIKELY, review_orders, settings
from experiments.ida2_charge_trace import trace
from experiments.ida2_dispatch_study import check_earlier_auctions, day_plan
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_replacement_attribution import reconstruct_gate


def trace_day(study, day, schedule, battery, stage, later, history, fixed, candidate):
    original, gate, draws, pool, _, _, opportunities = reconstruct_gate(
        study, day, schedule, battery, stage, later, history, fixed)
    (offers, limits), audit = review_orders(study, gate.timeline, gate.position, battery, (gate.offered, gate.limits),
                                           stage, later, draws, pool)

    def submit(_market, delivery, position, _orders, _limits):
        if not delivery.equals(gate.timeline):
            raise ValueError("The review cannot change the delivery calendar")
        np.testing.assert_allclose(position, gate.position, atol=1e-8, rtol=0.)
        return offers, limits

    revised = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: submit})
    check_earlier_auctions(original, revised)
    verify_auction_execution(study, day, schedule, revised, battery, opportunities)
    before, after = trace(schedule, original, battery), trace(schedule, revised, battery)
    np.testing.assert_allclose([before["net_eur"], after["net_eur"]], [fixed, candidate], atol=.002, rtol=0.)
    cash_components = ("ida2_eur", "ida3_eur", "imbalance_eur", "delivery_cost_eur")
    np.testing.assert_allclose(sum(after[key] - before[key] for key in cash_components), candidate - fixed, atol=.002, rtol=0.)
    fills, _ = project_joint_fills(ROOT, np.arange(len(offers)), gate.offered, gate.limits, draws[ROOT], study.costs, study.auction)
    dates = {"date": day.date().isoformat(), **audit}
    changed = [{**dates, "delivery_utc": gate.timeline[i].isoformat(), "position_before_ida2_mwh": gate.position[i],
                "original_mw": gate.offered[i], "revised_mw": offers[i], "original_limit_eur_mwh": gate.limits[i],
                "forecast_price_median_eur_mwh": stage[1][i, 4], "forecast_fill_probability": np.mean(fills[:, i] != 0.),
                "forecast_abs_fill_mwh": np.mean(np.abs(fills[:, i])),
                "clearing_price_eur_mwh": original["ida2_price_eur_mwh"].iat[i],
                "original_fill_mwh": original["ida2_filled_mwh"].iat[i], "revised_fill_mwh": revised["ida2_filled_mwh"].iat[i]}
               for i in np.flatnonzero(gate.offered != offers)]
    deltas = {f"change_{key}": after[key] - before[key] for key in before}
    return {**dates, **deltas}, changed


def run(args):
    args.start, args.end = PRIMARY_DATES
    study = load_study(args)
    report = read_json(args.replay / "replay.json")
    if (report["selection"] != settings(args.solver) or report["dates"] != list(PRIMARY_DATES)
            or report["fixed_replay_sha256"] != fingerprint(args.control_replay / "daily.csv")
            or any(report[key] != value for key, value in study.contract.items())):
        raise ValueError("Trace the same matched replay and frozen rule")
    read_control(study, args.control_replay)
    profits = pd.read_csv(args.replay / "daily.csv").pivot(index="date", columns="policy", values="net_eur")
    if not profits.index.equals(pd.Index(study.dates.strftime("%Y-%m-%d"))):
        raise ValueError("The replay must contain every registered delivery date")
    history, forwards, _ = recourse_inputs(replace(study, dates=pd.date_range(DEVELOPMENT[0], study.dates[-1])))
    forecasts, _ = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    daily, orders = [], []
    for label in sorted(set(args.date)):
        day = pd.Timestamp(label)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        delta, changed = trace_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day], history,
                                   profits.at[label, CONTROL], profits.at[label, LIKELY])
        daily.append(delta)
        orders.extend(changed)
        print(f"Traced IDA2 reductions on {label}: {delta['change_net_eur']:+.2f} EUR", flush=True)
    atomic_write(args.output / "cash_and_charge.csv", pd.DataFrame(daily).to_csv(index=False).encode())
    atomic_write(args.output / "changed_orders.csv", pd.DataFrame(orders).to_csv(index=False).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--date", nargs="+", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
