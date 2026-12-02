"""Test moving part of an IDA2 buy and sale while keeping the rest at the original quotes."""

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
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import MAX_EXTRA_RECOVERY_MWH, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states
from experiments.ida2_replacement_scenario_check import read_repriced_replacements, updated_rates, weather_prices
from experiments.ida2_settlement_forecast import UPDATED
from experiments.ida2_value_waterfall import describe_changes


FULL, PARTIAL, MIXED = POLICIES = "full_replacement", "partial_replacement", "either_size"
FRACTIONS = (.25, .50, .75)
SHORTLIST = 4


def partial_bid(original, limits, replacement, replacement_limits, fraction):
    base = np.rint(original * 10).astype(int)
    target = np.rint(replacement * 10).astype(int)
    change = target - base
    shifted = np.trunc(change * fraction).astype(int)
    # Each original and replacement leg must have a nonzero change at the exchange increment.
    if np.any((change != 0) & (shifted == 0)):
        return None
    quantity = (base + shifted) / 10.
    quote = np.where(quantity == 0., np.nan, np.where(base != 0, limits, replacement_limits))
    return quantity, quote


def audit_day(study, day, schedule, battery, archived, stage, later, history, expected, fitted, receipt):
    original, gate, draws, pool, recovery, rates, opportunities = reconstruct_gate(
        study, day, schedule, battery, stage, later, history, expected)
    rates = updated_rates(stage, day, recovery, rates, fitted, receipt)
    quotes = auction_quote_limits(stage[1], study.auction)
    context = SimpleNamespace(market=ROOT, battery=battery, timeline=gate.timeline, committed_mwh=gate.position,
                              eligible=np.arange(len(gate.timeline)))
    projected_cache, settled_cache = {}, {}

    def project(order, quote):
        state = half_response_states(study, gate, battery, stage, later, draws, pool, recovery, order, quote, projected_cache)
        return half_response_paths(*state, *rates), float(np.abs(state[3]).sum(axis=1).mean())

    def settle(order, quote):
        return counterfactual(study, day, schedule, context, original, (order, quote), opportunities, settled_cache)

    reference, reference_recovery = project(gate.offered, gate.limits)
    reference_cash = settle(gate.offered, gate.limits)
    np.testing.assert_allclose(reference_cash, expected, atol=.02, rtol=0.)
    results = []
    for window, candidates in archived.groupby("window", sort=True):
        forecast_rank = candidates.nlargest(SHORTLIST, UPDATED)
        seen = set()
        for rank, candidate in enumerate(forecast_rank.itertuples(index=False), 1):
            full_order = bid_from_changes(gate, candidate.changed_orders, quotes)
            full_cash = settle(*full_order) - reference_cash
            np.testing.assert_allclose(full_cash, candidate.settled_gain_eur, atol=.002, rtol=0.)
            score = getattr(candidate, UPDATED)
            result = {"date": candidate.date, "window": window, "rank_of_full_replacement": rank,
                      "full_changes": candidate.changed_orders}
            results.append({**result, "fraction": 1., "changed_orders": candidate.changed_orders,
                            "forecast_gain_eur": score, "settled_gain_eur": full_cash,
                            FULL: score, PARTIAL: 0., MIXED: score})
            for fraction in FRACTIONS:
                bid = partial_bid(gate.offered, gate.limits, *full_order, fraction)
                if bid is None or tuple(bid[0]) in seen:
                    continue
                if not robust_portfolio(gate.position, bid[0], battery, recovery):
                    continue
                seen.add(tuple(bid[0]))
                expected_paths, required_recovery = project(*bid)
                score = risk_adjusted_gain(expected_paths - reference, np.ones(1), study.settings["risk_weight"])
                extra = required_recovery - reference_recovery
                eligible = extra <= MAX_EXTRA_RECOVERY_MWH + 1e-8
                results.append({**result, "fraction": fraction, "changed_orders": describe_changes(gate.timeline, gate.offered, bid[0]),
                                "forecast_gain_eur": score, "settled_gain_eur": settle(*bid) - reference_cash,
                                "extra_recovery_mwh": extra, FULL: 0., PARTIAL: score if eligible else 0.,
                                MIXED: score if eligible else 0.})
    return results


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date").sort_index()
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    archived, hashes, previous, prior_scores_hash = read_repriced_replacements(study, args, fixed_hash)
    fitted, receipt = weather_prices(study, args, previous)
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, (date, candidates) in enumerate(archived.groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(audit_day(study, day, schedule, battery, candidates, study.stages[ROOT][day], forwards[day], history,
                                 fixed.at[date, "net_eur"], fitted, receipt))
        if i % 7 == 0:
            print(f"Checked partial IDA2 sizes through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, POLICIES, "settled_gain_eur")
    totals = daily.groupby(["window", "information"])["settled_gain_eur"].sum().unstack()
    for window in totals.index:
        np.testing.assert_allclose(totals.at[window, FULL], previous["gain_eur"][window][UPDATED], atol=.002, rtol=0.)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fixed_hash, "replacement_sha256": hashes,
               "prior_scores_sha256": prior_scores_hash, "shortlist": SHORTLIST, "fractions": FRACTIONS,
               "alternatives": {f"{window} {fraction}": len(rows) for (window, fraction), rows in outcomes.groupby(["window", "fraction"])},
               "gain_eur": totals.to_dict(orient="index"),
               "monthly_gain_eur": {f"{window} {month}": rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for (window, month), rows in daily.groupby(["window", daily["date"].str[:7]])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "nearby", "all-day", "repricing", "morning-weather", "afternoon-weather", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
