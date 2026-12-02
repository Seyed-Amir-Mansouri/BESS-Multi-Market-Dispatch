"""Replay independent trim sizes on the original IDA2 bids."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_learning_study import counterfactual, load_study
from bess_optimizer.auction_lsmc import robust_portfolio
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import read_control
from experiments.ida2_buyback_guard import MAX_EXTRA_RECOVERY_MWH, MIN_RISK, PATHS, ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_learned_trim_review import load_menu
from experiments.ida2_limit_review import PROTECT_FILL_PROBABILITY, SIZE, bid_options, charge_sales
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_states
from experiments.ida2_value_waterfall import describe_changes


ARCHIVED, MIXED = "archived_forecast_rank", "mixed_forecast_rank"
PROTECTED, MIXED_PROTECTED, EARLIER = "original_sale_protection", "mixed_sale_protection", "mixed_confirmed_ida1"
POLICIES = (ARCHIVED, MIXED, PROTECTED, MIXED_PROTECTED, EARLIER)
LOT_STEPS = (0, 1, 2, 3, 4)


def bid_lots(offer):
    return tuple(np.rint(10. * offer).astype(int))


def mixed_sizes(offer):
    """Use 0%, 25%, 50%, 75% or 100% of each order, rounded toward zero."""
    active = np.flatnonzero(offer)
    original = np.asarray(bid_lots(offer))
    sizes = [np.unique(np.sign(lots) * (np.abs(lots) * np.asarray(LOT_STEPS) // 4)) for lots in original[active]]
    for combination in product(*sizes):
        proposal = np.zeros(len(offer), dtype=int)
        proposal[active] = combination
        if not np.array_equal(proposal, original):
            yield proposal / 10.


def ida1_confirms(position, offered, limits, ida1_price, recovery):
    """Identify a late offset the previous auction's price could have cleared."""
    after_recovery = np.arange(len(offered)) >= recovery
    offsets_scheduled_energy = (position * offered < 0.) & (np.abs(offered) / 4. <= np.abs(position) + 1e-8)
    clears_at_previous_price = np.sign(offered) * (ida1_price - limits) >= 0.
    return after_recovery & offsets_scheduled_energy & clears_at_previous_price


def evaluate_day(study, day, schedule, battery, stage, later, history, expected, archived):
    original, gate, draws, pool, recovery, rates, opportunities = reconstruct_gate(
        study, day, schedule, battery, stage, later, history, expected)
    rows, quantiles, _ = stage
    quotes = auction_quote_limits(quantiles, study.auction)
    normal = {bid_lots(offer) for kind, _, offer, _ in bid_options(gate.offered, gate.limits, quantiles, study.auction) if kind == SIZE}
    menu = {}
    for candidate in archived.itertuples(index=False):
        offer, limit = bid_from_changes(gate, candidate.changes, quotes)
        menu[bid_lots(offer)] = offer, limit, candidate
    for offer in mixed_sizes(gate.offered):
        key = bid_lots(offer)
        if key not in menu and robust_portfolio(gate.position, offer, battery, recovery):
            menu[key] = offer, np.where(offer != 0., gate.limits, np.nan), None

    eligible = np.arange(len(gate.timeline))
    context = SimpleNamespace(market=ROOT, battery=battery, timeline=gate.timeline, committed_mwh=gate.position, eligible=eligible)
    fills, _ = project_joint_fills(ROOT, eligible, gate.offered, gate.limits, draws[ROOT], study.costs, study.auction)
    likely = (np.abs(fills) > 0.).mean(axis=0) >= PROTECT_FILL_PROBABILITY
    sale = likely & charge_sales(gate.offered, gate.position, recovery)
    ida1_price = rows["da_price"].to_numpy() + rows["ida1_known_spread"].to_numpy()
    confirmed = likely & ida1_confirms(gate.position, gate.offered, gate.limits, ida1_price, recovery)
    projected, settled = {}, {}

    def project(offer, limit):
        before, deviation_before, after, deviation_after = half_response_states(
            study, gate, battery, stage, later, draws, pool, recovery, offer, limit, projected)
        a = cash_under_prices(before, deviation_before, *rates)
        b = cash_under_prices(after, deviation_after, *rates)
        return b, .5 * (a + b), np.abs(deviation_after).sum(axis=1).mean()

    def settle(offer, limit):
        return counterfactual(study, day, schedule, context, original, (offer, limit), opportunities, settled)

    full_base, half_base, base_recovery = project(gate.offered, gate.limits)
    reference = settle(gate.offered, gate.limits)
    np.testing.assert_allclose(reference, expected, atol=.02, rtol=0.)
    records = []
    for key, (offer, limit, prior) in menu.items():
        full, half, volume = project(offer, limit)
        full_score = risk_adjusted_gain(full - full_base, np.ones(1), MIN_RISK)
        half_score = risk_adjusted_gain(half - half_base, np.ones(1), study.settings["risk_weight"])
        gain = settle(offer, limit) - reference
        if prior is not None:
            np.testing.assert_allclose([full_score, gain], [prior.forecast_all, prior.settled_gain_eur], atol=.002, rtol=0.)
        fit = volume <= base_recovery + MAX_EXTRA_RECOVERY_MWH + 1e-8
        keeps_sales = np.array_equal(offer[sale], gate.offered[sale])
        keeps_confirmed = np.array_equal(offer[confirmed], gate.offered[confirmed])
        records.append({"date": day.date().isoformat(), "window": "ida2", "changed_orders": describe_changes(gate.timeline, gate.offered, offer),
                        "settled_gain_eur": gain, "archived": prior is not None, "original_sale_menu": key in normal,
                        "extra_recovery_mwh": volume - base_recovery, "confirmed_buys": int((confirmed & (gate.offered < 0.)).sum()),
                        "confirmed_sales": int((confirmed & (gate.offered > 0.)).sum()),
                        ARCHIVED: full_score if prior is not None else 0., MIXED: full_score,
                        PROTECTED: half_score if fit and keeps_sales and key in normal else 0.,
                        MIXED_PROTECTED: half_score if fit and keeps_sales else 0.,
                        EARLIER: half_score if fit and keeps_confirmed and keeps_sales else 0.})
    return records


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    candidates, fixed, audit, hashes = load_menu(args.attribution, args.control_replay, DEVELOPMENT)
    if any(audit[key] != value for key, value in study.contract.items()):
        raise ValueError("The archived alternatives must use this replay's asset and controls")
    read_control(study, args.control_replay)
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, (date, daily) in enumerate(candidates.loc[candidates["action"].ne("current")].groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(evaluate_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day],
                                    history, fixed.at[date, "net_eur"], daily))
        if i % 8 == 0:
            print(f"Checked combinations of IDA2 bid sizes through {date}", flush=True)
    scores = pd.DataFrame(records)
    daily = choices(scores, POLICIES, "settled_gain_eur")
    gains = daily.groupby("information")["settled_gain_eur"].sum()
    original_ceiling = scores.loc[scores["archived"]].groupby("date")["settled_gain_eur"].max().clip(lower=0.)
    expanded_ceiling = scores.groupby("date")["settled_gain_eur"].max().clip(lower=0.)
    write_json(args.output / "summary.json", {**study.contract, **hashes, "dates": list(DEVELOPMENT), "paths": PATHS, "size_steps_quarters": LOT_STEPS,
               "forecast_audit": {**audits, "stages": history_audit}, "rows": len(scores), "archive_rows": int(scores["archived"].sum()),
               "gain_eur": gains.to_dict(), "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                                               for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"]),
               "menu_hindsight_gain_eur": {"archived": original_ceiling.sum(), "expanded": expanded_ceiling.sum()},
               "new_opportunity_dates": (expanded_ceiling - original_ceiling).loc[lambda gains: gains > .02].to_dict()})
    atomic_write(args.output / "scores.csv", scores.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(gains.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "attribution", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
