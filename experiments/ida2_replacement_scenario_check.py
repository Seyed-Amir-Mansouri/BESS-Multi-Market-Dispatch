"""Recheck IDA2 replacement gains across independent draws from the same forecast."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_paired_replacements import FORECAST
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_regime import partial_market_context, recent_conditions
from experiments.ida2_recovery_risk import risk_adjusted_gain, spread_library
from experiments.ida2_recovery_signal import published_context
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, load_replacements, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states
from experiments.ida2_settlement_forecast import UPDATED, forecasts as fit_settlement, prices_for_gate
from experiments.ida2_weather_recovery import AFTERNOON, MORNING, weather_context


ORIGINAL, MAJORITY, LIMIT_UPSIDE, POOLED, CONFIRMED = POLICIES = (
    "original_32", "majority_of_active_paths", "limit_largest_gains", "pooled_96", "positive_in_each_batch",
)
EXTRA_SEEDS = (7919, 104729)
ACTIVE_EUR = .02
UPPER_QUANTILE = .90


def scenario_scores(profit, extra_recovery, risk):
    def utility(values):
        return risk_adjusted_gain(values[:, None], np.ones(1), risk)

    original = profit[0]
    original_score = utility(original)
    active = np.abs(original) > ACTIVE_EUR
    win = float((original[active] > ACTIVE_EUR).mean()) if active.any() else 0.
    cap = max(0., float(np.quantile(original, UPPER_QUANTILE)))
    per_batch = [utility(row) for row in profit]
    pooled_score = utility(profit.ravel())
    positive = np.sort(np.maximum(original, 0.))
    top_count = int(np.ceil(len(positive) * (1. - UPPER_QUANTILE)))
    concentration = float(positive[-top_count:].sum() / positive.sum()) if positive.sum() > 0. else 0.
    fits = extra_recovery <= MAX_EXTRA_RECOVERY_MWH + 1e-8
    return {ORIGINAL: original_score, MAJORITY: original_score if win >= .5 else 0.,
            LIMIT_UPSIDE: utility(np.minimum(original, cap)), POOLED: pooled_score if fits else 0.,
            CONFIRMED: pooled_score if fits and min(per_batch) > MIN_GAIN_EUR else 0.,
            "active_paths": int(active.sum()), "winning_share": win, "top_upside_share": concentration,
            "positive_batches": sum(value > MIN_GAIN_EUR for value in per_batch), "pooled_extra_recovery_mwh": extra_recovery}


def updated_rates(stage, day, recovery, rates, fitted, receipt):
    if day in fitted:
        gate = stage[0]["gate"].iat[0]
        morning = receipt[MORNING, day]
        afternoon = receipt.get((AFTERNOON, day))
        if morning >= gate or (afternoon is not None and afternoon >= gate):
            raise ValueError("Use weather runs available before IDA2")
        rows = stage[0]
        up, down, _ = prices_for_gate(fitted[day], rows["da_price"].to_numpy()[recovery:],
                                    rows["quarter"].to_numpy()[recovery:])[UPDATED]
        return up, down
    return rates


def score_day(study, day, schedule, battery, archived, stage, later, history, expected, fitted, receipt):
    _, context, draws, pool, recovery, rates, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rates = updated_rates(stage, day, recovery, rates, fitted, receipt)
    stages = {ROOT: stage, LATER: later}
    batches = [draws, *(draw_paths(history, stages, ROOT, PATHS, seed_offset=seed) for seed in EXTRA_SEEDS)]
    quotes = auction_quote_limits(stage[1], study.auction)
    cache = {}

    def projected(offers, limits):
        values, volumes = [], []
        for sample in batches:
            state = half_response_states(study, context, battery, stage, later, sample, pool, recovery, offers, limits, cache)
            values.append(half_response_paths(*state, *rates).ravel())
            volumes.append(np.abs(state[3]).sum(axis=1))
        return np.stack(values), float(np.mean(volumes))

    reference, reference_recovery = projected(context.offered, context.limits)
    records = []
    for candidate in archived.itertuples(index=False):
        values, volume = projected(*bid_from_changes(context, candidate.changed_orders, quotes))
        scores = scenario_scores(values - reference, volume - reference_recovery, study.settings["risk_weight"])
        if abs(scores[ORIGINAL] - getattr(candidate, UPDATED)) > .002:
            raise ValueError(f"{candidate.date}: the original scenario score did not reproduce")
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "settled_gain_eur": candidate.settled_gain_eur, **scores})
    return records


def read_repriced_replacements(study, args, fixed_hash):
    archived, hashes = load_replacements(study, args.nearby, args.all_day, fixed_hash, FORECAST)
    previous = read_json(args.repricing / "summary.json")
    if previous["dates"] != [START, DESIGN_END] or previous["fixed_replay_sha256"] != fixed_hash or previous["replacement_sha256"] != hashes:
        raise ValueError("Require the afternoon-weather scores for this exact list of bid changes")
    key = ["date", "window", "changed_orders"]
    score_file = args.repricing / "alternatives.csv"
    scores = pd.read_csv(score_file, usecols=[*key, UPDATED])
    archived = archived.merge(scores, on=key, validate="one_to_one")
    if len(archived) != len(scores) or archived.groupby("window").size().to_dict() != previous["alternatives"]:
        raise ValueError("The archived bid scores are incomplete")
    return archived, hashes, previous, fingerprint(score_file)


def weather_prices(study, args, previous):
    complete, panel = published_context(study.market_inputs[0], args.end)
    market = partial_market_context(panel, complete)
    library = spread_library(panel, study.market_inputs[1])
    conditions = recent_conditions(library, market.index)
    weather, weather_hashes, receipt = weather_context(panel, args.morning_weather, args.afternoon_weather)
    if weather_hashes != previous["weather_sha256"]:
        raise ValueError("The weather cache differs from the original ranking")
    fitted = fit_settlement(library, market, conditions, weather[MORNING], weather[AFTERNOON])
    return fitted, receipt


def replay_repriced_replacements(args, policies, scorer, metadata, progress):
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
        records.extend(scorer(study, day, schedule, battery, candidates, study.stages[ROOT][day], forwards[day], history,
                              fixed.at[date, "net_eur"], fitted, receipt))
        if i % 7 == 0:
            print(f"{progress} through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, policies, "settled_gain_eur")
    totals = daily.groupby(["window", "information"])["settled_gain_eur"].sum().unstack()
    for window in totals.index:
        np.testing.assert_allclose(totals.at[window, ORIGINAL], previous["gain_eur"][window][UPDATED], atol=.002, rtol=0.)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fixed_hash, "replacement_sha256": hashes,
               "prior_scores_sha256": prior_scores_hash, **metadata,
               "alternatives": outcomes.groupby("window").size().to_dict(), "gain_eur": totals.to_dict(orient="index"),
               "monthly_gain_eur": {f"{window} {month}": rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for (window, month), rows in daily.groupby(["window", daily["date"].str[:7]])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


def study_args(description):
    parser = argparse.ArgumentParser(description=description)
    for name in ("baseline", "control", "control-replay", "nearby", "all-day", "repricing", "morning-weather", "afternoon-weather", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    return parser.parse_args()


if __name__ == "__main__":
    replay_repriced_replacements(study_args(__doc__), POLICIES, score_day,
                                 {"extra_scenario_seed_offsets": EXTRA_SEEDS, "paths_per_batch": PATHS,
                                  "active_eur": ACTIVE_EUR, "upper_quantile": UPPER_QUANTILE},
                                 "Checked IDA2 scenario sensitivity")
