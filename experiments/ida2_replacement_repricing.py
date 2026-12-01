"""Reprice half-weighted IDA3 response with earlier charge-recovery settlements."""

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
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_paired_cycles import physical_cost
from experiments.ida2_paired_replacements import FORECAST
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_regime import REGIME, partial_market_context, recent_conditions, regime_ensembles
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain, settlement_exposure, spread_library
from experiments.ida2_recovery_search import ordinary_delivery
from experiments.ida2_recovery_signal import PUBLICATION_BUFFER_DAYS, published_context
from experiments.ida2_replacement_attribution import HALF_RESPONSE, bid_from_changes, choices, inventory_impact, load_replacements, reconstruct_gate
from experiments.ida2_settlement_forecast import POLICIES as FIT_POLICIES, SETTINGS as FIT_SETTINGS, UPDATED, forecasts as fit_settlement, prices_for_gate
from experiments.ida2_weather_recovery import AFTERNOON, MORNING, weather_context


FIXED, MEAN, DISTRIBUTION, BLEND = POLICIES = ("fixed_settlement", "matched_settlement_mean", "matched_settlement_paths", "blended_settlement_paths")
ACTUAL = "actual_settlement_prices_diagnostic"
BLEND_WEIGHT = .50


def price_variants(projected_rates, ensemble):
    fixed_rate = (*projected_rates, np.ones(1))
    if ensemble is None:
        return dict.fromkeys(POLICIES, fixed_rate)
    historical, weights = ensemble
    up, down = historical[:, 0], historical[:, 1]
    mean = (weights @ up)[None, :], (weights @ down)[None, :], np.ones(1)
    blended = tuple((1. - BLEND_WEIGHT) * fixed + BLEND_WEIGHT * paths for fixed, paths in zip(projected_rates, (up, down), strict=True))
    return dict(zip(POLICIES, (fixed_rate, mean, (up, down, weights), (*blended, weights)), strict=True))


def price_ensemble(day, stage, recovery, previous, context, conditions):
    nearby, members = regime_ensembles(day, previous, context, conditions)
    if REGIME not in nearby:
        return None, None, 0
    spreads, weights, earlier = nearby[REGIME]
    if earlier > day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS):
        raise ValueError("Settlement outcomes must respect the publication buffer")
    labels = previous.columns.get_level_values("quarter").unique()
    loc = labels.get_indexer(stage[0]["quarter"].to_numpy()[recovery:])
    if (loc < 0).any():
        raise ValueError("Earlier settlement paths do not cover the permitted recovery window")
    anchor = stage[0]["da_price"].to_numpy()[recovery:]
    return (spreads[:, :, loc] + anchor, weights), earlier, len(members)


def half_response_paths(cash_without, deviation_without, cash_with, deviation_with, up, down):
    before = cash_under_prices(cash_without, deviation_without, up, down)
    after = cash_under_prices(cash_with, deviation_with, up, down)
    return .5 * (before + after)


def half_response_states(study, context, battery, stage, later, draws, pool, recovery, offers, limits, cache):
    eligible = np.arange(len(context.timeline))
    fills, immediate = project_joint_fills(ROOT, eligible, offers, limits, draws[ROOT], study.costs, study.auction)
    commitment = context.position + fills
    physical = ordinary_delivery(commitment, battery, recovery)
    costs = physical_cost(physical, study.costs, 0.) + study.auction.final_import_fee_eur_mwh * np.maximum(0., -commitment)
    cash = immediate - costs.sum(axis=1)
    deviation = physical[:, recovery:] - commitment[:, recovery:]
    repaired_cash, repaired_deviation = settlement_exposure(study, context.position, battery, recovery, stage, later, draws,
                                                            pool, offers, limits, cache)
    return cash, deviation, repaired_cash, repaired_deviation


def score_day(study, day, schedule, battery, archived, stage, later, history, expected, library, market, conditions,
              *, audit_actual=False, fitted_prices=None):
    _, context, draws, pool, recovery, projected_rates, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    quotes = auction_quote_limits(stage[1], study.auction)
    ensemble, latest, dates = price_ensemble(day, stage, recovery, library, market, conditions)
    methods = price_variants(projected_rates, ensemble)
    latest_training, training_days, error_days = None, 0, 0
    updated_weather = False
    if fitted_prices is not None:
        fitted, morning, afternoon, policies = fitted_prices
        if fitted is None:
            methods.update(dict.fromkeys(policies, methods[FIXED]))
        else:
            gate = stage[0]["gate"].iat[0]
            if morning >= gate or (afternoon is not None and afternoon >= gate):
                raise ValueError("The weather forecasts must be available before IDA2")
            updated_weather = afternoon is not None
            _, latest_training, training_days, error_days = fitted
            anchor = stage[0]["da_price"].to_numpy()[recovery:]
            quarters = stage[0]["quarter"].to_numpy()[recovery:]
            methods.update(prices_for_gate(fitted, anchor, quarters))
    actual_available = False
    if audit_actual:
        actual = tuple(schedule[column].to_numpy()[None, recovery:] for column in ("imbalance_up", "imbalance_down"))
        actual_available = all(np.isfinite(price).all() for price in actual)
        methods[ACTUAL] = (*actual, np.ones(1)) if actual_available else methods[FIXED]
    cache = {}

    def values(offers, limits):
        state = half_response_states(study, context, battery, stage, later, draws, pool, recovery, offers, limits, cache)
        return {name: half_response_paths(*state, up, down)
                for name, (up, down, _) in methods.items()}

    baseline = values(context.offered, context.limits)
    records = []
    for candidate in archived.itertuples(index=False):
        revised = values(*bid_from_changes(context, candidate.changed_orders, quotes))
        gains = {name: risk_adjusted_gain(path - baseline[name], methods[name][2], study.settings["risk_weight"])
                 for name, path in revised.items()}
        if abs(gains[FIXED] - candidate.half_estimated_response) > .002:
            raise ValueError(f"{candidate.date}: repricing must reproduce the archived fixed settlement score")
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "settled_gain_eur": candidate.settled_gain_eur, "settlement_analog_days": dates,
                        "latest_settlement_day": latest, "model_training_days": training_days, "latest_training_day": latest_training,
                        "model_error_days": error_days, "afternoon_weather_used": updated_weather,
                        "actual_delivery_prices_available": actual_available, **gains})
    return records


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date").sort_index()
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    archive, hashes = load_replacements(study, args.nearby, args.all_day, fixed_hash, FORECAST)
    report = read_json(args.attribution / "summary.json")
    score_file = args.attribution / "alternatives.csv"
    if report["fixed_replay_sha256"] != fixed_hash or report["replacement_sha256"] != hashes or report["dates"] != [START, DESIGN_END]:
        raise ValueError("Use the gate-time half-response audit of the same bid menu")
    keys = ["date", "window", "changed_orders"]
    prior = pd.read_csv(score_file, usecols=[*keys, HALF_RESPONSE])
    archive = archive.merge(prior, on=keys, validate="one_to_one")
    if len(archive) != len(prior) or archive.groupby("window").size().to_dict() != report["alternatives"]:
        raise ValueError("The archived half-response scores are incomplete")
    history, forwards, stage_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    context, panel = published_context(study.market_inputs[0], args.end)
    context = partial_market_context(panel, context)
    library = spread_library(panel, study.market_inputs[1])
    conditions = recent_conditions(library, context.index)
    fitted, receipt, weather_hashes = {}, {}, {}
    fit_policies = ()
    if args.morning_weather is not None:
        weather, weather_hashes, receipt = weather_context(panel, args.morning_weather, args.afternoon_weather)
        afternoon = weather[AFTERNOON] if args.afternoon_weather is not None else None
        fitted = fit_settlement(library, context, conditions, weather[MORNING], afternoon)
        fit_policies = (*FIT_POLICIES, UPDATED) if afternoon is not None else FIT_POLICIES
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, (date, candidates) in enumerate(archive.groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        prices = (fitted.get(day), receipt.get((MORNING, day)), receipt.get((AFTERNOON, day)), fit_policies) if fit_policies else None
        records.extend(score_day(study, day, schedule, battery, candidates, study.stages[ROOT][day], forwards[day], history,
                                 fixed.at[date, "net_eur"], library, context, conditions,
                                 audit_actual=args.audit_actual_prices, fitted_prices=prices))
        if i % 7 == 0:
            print(f"Repriced charge-recovery cash through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    policies = (*POLICIES, *fit_policies)
    if args.audit_actual_prices:
        policies = (*policies, ACTUAL)
    daily = choices(outcomes, policies, "settled_gain_eur")
    totals = daily.groupby(["window", "information"])["settled_gain_eur"].sum().unstack()
    for window in totals.index:
        np.testing.assert_allclose(totals.at[window, FIXED], report["gain_eur"][window][HALF_RESPONSE], atol=.002, rtol=0.)
    support = outcomes.loc[outcomes["settlement_analog_days"].gt(0)].groupby("window")["date"].nunique()
    fit_support = outcomes.loc[outcomes["model_training_days"].gt(0)].groupby("window")["date"].nunique()
    later_weather = outcomes.loc[outcomes["afternoon_weather_used"]].groupby("window")["date"].nunique()
    delivered = outcomes.loc[outcomes["actual_delivery_prices_available"]].groupby("window")["date"].nunique()
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": stage_audit}, "fixed_replay_sha256": fixed_hash, "replacement_sha256": hashes,
               "prior_scores_sha256": fingerprint(score_file), "settlement_buffer_days": PUBLICATION_BUFFER_DAYS, "blend_weight": BLEND_WEIGHT,
               "alternatives": outcomes.groupby("window").size().to_dict(), "historical_price_days": support.to_dict(),
               "fitted_price_days": fit_support.to_dict(), "weather_sha256": weather_hashes,
               "afternoon_weather_days": later_weather.to_dict(),
               "forecast_fit_settings": FIT_SETTINGS if fit_policies else None,
               "uses_actual_delivery_prices": [ACTUAL] if args.audit_actual_prices else [], "actual_price_days": delivered.to_dict(),
               "gain_eur": totals.to_dict(orient="index"),
               "monthly_gain_eur": {f"{window} {month}": rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for (window, month), rows in daily.groupby(["window", daily["date"].str[:7]])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "nearby", "all-day", "attribution", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--morning-weather", type=Path, help="Use archived morning runs for the matched settlement regressions")
    parser.add_argument("--afternoon-weather", type=Path, help="Also apply the morning-trained model to the later weather runs")
    parser.add_argument("--audit-actual-prices", action="store_true", help="Test ideal delivery prices in a separate hindsight case")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    if args.afternoon_weather is not None and args.morning_weather is None:
        parser.error("--afternoon-weather requires --morning-weather")
    run(args)


if __name__ == "__main__":
    main()
