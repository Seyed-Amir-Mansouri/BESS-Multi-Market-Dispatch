"""Measure the value of one new IDA2 order while retaining every original bid."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import counterfactual, load_study
from bess_optimizer.auction_lsmc import robust_portfolio
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import MAX_EXTRA_RECOVERY_MWH, PATHS, ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_early_additions import spare_caps
from experiments.ida2_paired_cycles import known_paths
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_recovery_search import batch_value
from experiments.ida2_replacement_attribution import choices, inventory_impact, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states


FORECAST, KNOWN, ORACLE = POLICIES = "forecast_rank", "known_ida2_rank", "best_settled_choice"
FRACTIONS = (.5, 1.)
SHORTLIST_PER_SIDE = 4
WINDOW = "ida2"


def additions(offers, room):
    lots = np.floor(np.asarray(FRACTIONS)[:, None, None] * room[None, :, :] / LOT_MWH + 1e-8).astype(int)
    scale, side, period = np.nonzero(lots)
    portfolio = np.broadcast_to(offers, (len(scale), len(offers))).copy()
    portfolio[np.arange(len(scale)), period] = (2 * side - 1) * 4. * LOT_MWH * lots[scale, side, period]
    keep = np.unique(portfolio, axis=0, return_index=True)[1]
    return portfolio[keep], side[keep], period[keep]


def shortlist(study, gate, battery, recovery, anchor, premium, quotes, paths, offers, sides):
    original, _ = batch_value(study, gate.position, battery, recovery, anchor, premium, quotes, paths, gate.offered[None, :])
    value, _ = batch_value(study, gate.position, battery, recovery, anchor, premium, quotes, paths, offers)
    gain = value - original[0]
    return {i for side in (0, 1) for i in np.flatnonzero(sides == side)[np.argsort(-gain[sides == side], kind="stable")[:SHORTLIST_PER_SIDE]]}


def evaluate_day(study, day, schedule, battery, stage, later, history, expected):
    original, gate, draws, pool, recovery, rates, opportunities = reconstruct_gate(
        study, day, schedule, battery, stage, later, history, expected)
    rows, quantiles, (volume, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    quotes = auction_quote_limits(quantiles, study.auction)
    cap = np.asarray(submitted_caps(volume, battery, study.auction)) / 4.
    room = spare_caps(gate.position, gate.offered, cap, battery, recovery)
    proposals, sides, periods = additions(gate.offered, room)
    if not len(proposals):
        return []
    candidates = {FORECAST: draws}
    observed = known_paths(stage)
    if observed is not None and rows["ida_published_at"].notna().all():
        known = AuctionScenarios(np.repeat(observed.prices, PATHS, axis=0), np.repeat(observed.opposing_volume_mw, PATHS, axis=0))
        candidates[KNOWN] = {**draws, ROOT: known}
    lists = {case: shortlist(study, gate, battery, recovery, anchor, premium, quotes, paths[ROOT], proposals, sides)
             for case, paths in candidates.items()}
    context = SimpleNamespace(market=ROOT, battery=battery, timeline=gate.timeline, committed_mwh=gate.position,
                              eligible=np.arange(len(gate.timeline)))
    settled, projected = {}, {}

    def settle(offers, limits):
        return counterfactual(study, day, schedule, context, original, (offers, limits), opportunities, settled)

    def project(offers, limits, paths):
        states = half_response_states(study, gate, battery, stage, later, paths, pool, recovery, offers, limits, projected)
        return half_response_paths(*states, *rates), np.abs(states[3]).sum(axis=1).mean()

    fixed = settle(gate.offered, gate.limits)
    np.testing.assert_allclose(fixed, expected, atol=.02, rtol=0.)
    baseline = {case: project(gate.offered, gate.limits, paths) for case, paths in candidates.items()}
    records = []
    for i in sorted(set().union(*lists.values())):
        offer, side, period = proposals[i], sides[i], periods[i]
        if not robust_portfolio(gate.position, offer, battery, recovery):
            raise ValueError("An addition must protect every independent partial fill")
        limits = gate.limits.copy()
        limits[period] = quotes[side][period]
        settled_gain = settle(offer, limits) - fixed
        record = {"date": day.date().isoformat(), "window": WINDOW, "side": "sell" if side else "buy",
                  "quarter": int(rows["quarter"].iat[period]), "delivery_utc": gate.timeline[period].isoformat(),
                  "added_mw": offer[period], "limit_eur_mwh": limits[period],
                  "changed_orders": f"{gate.timeline[period].isoformat()} {offer[period]:+.1f} MW at {limits[period]:.2f}",
                  "settled_gain_eur": settled_gain, FORECAST: 0., KNOWN: 0., ORACLE: 0.}
        for case, paths in candidates.items():
            value, volume = project(offer, limits, paths)
            prior, prior_volume = baseline[case]
            fits = volume <= prior_volume + MAX_EXTRA_RECOVERY_MWH + 1e-8
            gain = risk_adjusted_gain(value - prior, np.ones(1), study.settings["risk_weight"])
            record[case] = gain if fits and i in lists[case] else 0.
            if fits:
                record[ORACLE] = settled_gain
        records.append(record)
    return records


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date").sort_index()
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, day in enumerate(study.dates):
        stage, later = study.stages[ROOT].get(day), forwards.get(day)
        if stage is None or stage[2] is None or later is None or later[2] is None:
            continue
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(evaluate_day(study, day, schedule, battery, stage, later, history, fixed.at[day.date().isoformat(), "net_eur"]))
        if i % 7 == 0:
            print(f"Checked extra IDA2 orders through {day:%Y-%m-%d}", flush=True)
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, POLICIES, "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    write_json(args.output / "summary.json", {**study.contract, "dates": list(DEVELOPMENT), "paths": PATHS,
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"), "forecast_audit": {**audits, "stages": history_audit},
               "size_fractions": FRACTIONS, "shortlist_per_side": SHORTLIST_PER_SIDE, "alternatives": outcomes.groupby("side").size().to_dict(),
               "gain_eur": totals.to_dict(), "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                                                  for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
