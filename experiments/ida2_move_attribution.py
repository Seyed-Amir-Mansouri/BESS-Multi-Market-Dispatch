"""Measure the development value of nearby IDA2 moves with settled outcomes."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_fill_balance import NEARBY_QUARTERS, order_menu


def compare_orders(study, day, schedule, battery):
    market = Market.IDA2
    saved = {}

    def capture(_market, delivery, position, offered, limits):
        saved.update(timeline=delivery, committed_mwh=position.copy(), offered=offered, limits=limits)
        return offered, limits

    original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={market: capture})
    opportunities = market_opportunities(study, day, schedule, battery)
    verify_auction_execution(study, day, schedule, original, battery, opportunities)
    reference = float(original["net_eur"].sum())
    if not saved:
        return reference, []
    rows, forecast, (depth, _, _) = study.stages[market][day]
    timeline = saved["timeline"]
    if not timeline.equals(rows.index):
        raise ValueError("IDA2 orders must align with the fixed charge plan")
    cap_mw = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(forecast, study.auction))
    context = SimpleNamespace(market=market, battery=battery, eligible=np.arange(len(timeline)), **saved)
    positions = order_menu(context.offered, context.limits, timeline, context.committed_mwh, cap_mw, quotes, battery, True)
    results, cache = [], {}
    for action, proposed, limit in positions:
        realized = counterfactual(study, day, schedule, context, original, (proposed, limit), opportunities, cache)
        if action == "current" and abs(realized - reference) > .02:
            raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the reference from the IDA2 gate")
        changed = np.flatnonzero(context.offered != proposed)
        results.append({"date": day.strftime("%Y-%m-%d"), "action": action, "gain_eur": realized - reference,
                        "order_changes": ", ".join(f"{timeline[i].isoformat()} {context.offered[i]:+.1f} -> {proposed[i]:+.1f} MW" for i in changed)})
    return reference, results


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    candidates = []
    for i, day in enumerate(study.dates):
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        reference, rows = compare_orders(study, day, schedule, battery)
        if abs(reference - fixed.at[day.strftime("%Y-%m-%d"), "net_eur"]) > .02:
            raise ValueError(f"{day:%Y-%m-%d}: the audit must reproduce the fixed four-auction settlement")
        candidates.extend(rows)
        if i % 7 == 0 or i == len(study.dates) - 1:
            print(f"Audited alternate IDA2 order settlements through {day:%Y-%m-%d}", flush=True)
    outcomes = pd.DataFrame(candidates)
    daily = outcomes.groupby(["date", "action"])["gain_eur"].max().unstack().fillna(0.).clip(lower=0.)
    daily = daily.reindex(study.dates.strftime("%Y-%m-%d"), fill_value=0.).rename_axis("date")
    daily["any_alternative"] = daily.drop(columns="current").max(axis=1)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "uses_settled_outcomes": True, "nearby_quarters": NEARBY_QUARTERS,
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"), "forecast_audit": audits,
               "scored_alternatives": int(outcomes["action"].ne("current").sum()),
               "days_with_gain": (daily.gt(.02).sum()).to_dict(), "best_per_day_gain_eur": daily.sum().to_dict(),
               "monthly_best_per_day_gain_eur": {month: table.sum().to_dict() for month, table in daily.groupby(daily.index.str[:7])}})
    atomic_write(args.output / "counterfactuals.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "daily.csv", daily.to_csv().encode())
    print(daily.sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
