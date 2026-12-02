"""Screen existing IDA2 trims for the charge shortage their lost purchases could cause."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import PATHS, ROOT, SHORTAGE_MWH
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_limit_review import LIKELY, PROTECT_FILL_PROBABILITY, SIZE, bid_options
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_replacement_attribution import choices, inventory_impact, reconstruct_gate


PROBABILITY, WITH_SALES, EXPECTED = "guard_shortfall_probability", "guard_buys_and_sales", "guard_expected_extra_shortfall"
POLICIES = (SIZE, LIKELY, PROBABILITY, WITH_SALES, EXPECTED)


def shortage(position, battery):
    closing = battery.initial_soc_mwh + charge_change(position, battery).sum(axis=-1)
    return np.maximum(battery.target_soc_mwh - closing, 0.)


def guard_scores(original, changed, size_score, sale_score):
    increase = np.maximum(changed - original, 0.)
    probability = float(np.mean(increase >= SHORTAGE_MWH - 1e-8))
    expected = float(increase.mean())
    passes = probability < PROTECT_FILL_PROBABILITY
    return {PROBABILITY: size_score if passes else 0., WITH_SALES: sale_score if passes else 0.,
            EXPECTED: sale_score if expected <= SHORTAGE_MWH + 1e-8 else 0.,
            "probability_extra_shortage": probability, "expected_extra_shortage_mwh": expected}


def matched_size_options(gate, stage, assumptions, archived):
    previous = archived.set_index(["variant", "changed_orders"])
    if not previous.index.is_unique:
        raise ValueError("Archived size options must be unique within the delivery day")
    results = []
    for kind, variant, bids, limits in bid_options(gate.offered, gate.limits, stage[1], assumptions):
        if kind != SIZE:
            continue
        changed = np.flatnonzero(bids != gate.offered)
        description = ", ".join(f"{gate.timeline[i].isoformat()} {gate.offered[i]:+.1f} MW at {gate.limits[i]:.2f} to "
                                f"{bids[i]:+.1f} MW at {limits[i]:.2f}" for i in changed)
        saved = previous.loc[(variant, description), :].to_dict()
        results.append((bids, limits, {**saved, "variant": variant, "changed_orders": description}))
    if len(results) != len(archived):
        raise ValueError("All archived size options must be reproduced")
    return results


def screen_day(study, day, schedule, battery, stage, later, history, expected, archived):
    _, gate, draws, _, _, _, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    periods = np.arange(len(gate.offered))

    def projected_shortfall(offers, limits):
        fills, _ = project_joint_fills(ROOT, periods, offers, limits, draws[ROOT], study.costs, study.auction)
        return shortage(gate.position + fills, battery)

    original = projected_shortfall(gate.offered, gate.limits)
    return [{**saved, **guard_scores(original, projected_shortfall(bids, limits), saved[SIZE], saved[LIKELY])}
            for bids, limits, saved in matched_size_options(gate, stage, study.auction, archived)]


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    report = read_json(args.archived / "summary.json")
    if (report["dates"] != list(DEVELOPMENT) or not report["protect_charge_sales"] or report["fixed_replay_sha256"] != fixed_hash
            or any(report[key] != value for key, value in study.contract.items())):
        raise ValueError("The archived alternatives must use the matched development replay")
    original_control = read_control(study, args.control_replay)
    fixed = original_control.loc[original_control["policy"].eq(CONTROL)].set_index("date").sort_index()
    source = args.archived / "alternatives.csv"
    menu = pd.read_csv(source)
    menu = menu[menu["variant"].str.startswith("retain_")]
    if len(menu) != sum(count for key, count in report["alternatives"].items() if key.startswith("retain_")):
        raise ValueError("The archived size alternatives are incomplete")
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for label, archived in menu.groupby("date", sort=True):
        day = pd.Timestamp(label)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(screen_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day], history,
                                  fixed.at[label, "net_eur"], archived))
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, POLICIES, "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    for current in (SIZE, LIKELY):
        np.testing.assert_allclose(totals[current], report["gain_eur"][current], atol=.002, rtol=0.)
    write_json(args.output / "summary.json", {**study.contract, "dates": list(DEVELOPMENT), "paths": PATHS,
               "shortage_mwh": SHORTAGE_MWH, "maximum_shortage_probability": PROTECT_FILL_PROBABILITY,
               "fixed_replay_sha256": fixed_hash, "alternatives_sha256": fingerprint(source),
               "forecast_audit": {**audits, "stages": history_audit}, "gain_eur": totals.to_dict(),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "archived", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
