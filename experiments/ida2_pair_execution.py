"""Audit the forecast that both sides of an IDA2 replacement will clear."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import clear_auction_at_gate
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_paired_replacements import FORECAST
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, load_replacements, reconstruct_gate
from experiments.ida2_settlement_forecast import UPDATED, ridge_prices


BASE, STOCK, PAIRED = POLICIES = ("price_only", "protect_unmatched_charge", "protect_matched_and_unmatched_charge")
CALIBRATED, ACTUAL_GUARD = "calibrated_charge_protection", "actual_fills_diagnostic"
FILL_TOLERANCE = 1e-8
TRAINING_MIN_DAYS = 15
TRAINING_BUFFER_DAYS = 3
CALIBRATION_WEIGHT = .50
QUANTITIES = ("matched_mwh", "unmatched_mwh")
CAPS = ("max_matched_mwh", "max_unmatched_mwh")
FEATURES = ("both", "one_side", "independent_both", *QUANTITIES, *CAPS)


def pair_locations(original, proposed):
    removed = (proposed == 0.) & (original != 0.)
    added = (proposed != 0.) & (original == 0.)
    if removed.sum() != 2 or added.sum() != 2 or not np.array_equal(original[~(removed | added)], proposed[~(removed | added)]):
        raise ValueError("An execution comparison must replace exactly one buy and one sale")
    sides = ((removed, original), (added, proposed))
    return tuple(tuple(np.flatnonzero(mask & (bids * side > 0.)).item() for side in (-1, 1)) for mask, bids in sides)


def fill_statistics(fills, position, battery, pair):
    selected = np.atleast_2d(fills)[:, list(pair)]
    accepted = np.abs(selected) > FILL_TOLERANCE
    scheduled = position[list(pair)]
    charge = np.abs(charge_change(scheduled + selected, battery) - charge_change(scheduled, battery))
    buy, sale = charge.T
    both = float(accepted.all(axis=1).mean())
    one = float((accepted.sum(axis=1) == 1).mean())
    return {"both": both, "one_side": one, "independent_both": float(accepted.mean(axis=0).prod()),
            "matched_mwh": float(np.minimum(buy, sale).mean()), "unmatched_mwh": float(np.abs(buy - sale).mean())}


def guarded_scores(gain, original, replacement):
    protects_charge = replacement["unmatched_mwh"] <= original["unmatched_mwh"] + FILL_TOLERANCE
    protects_match = replacement["matched_mwh"] >= original["matched_mwh"] - FILL_TOLERANCE
    return {BASE: gain, STOCK: gain if protects_charge else 0., PAIRED: gain if protects_charge and protects_match else 0.}


def pair_limits(context, battery, offered, pair):
    prior = context.position[list(pair)]
    volumes = offered[list(pair)]
    sizes = np.abs(charge_change(prior + volumes / 4., battery) - charge_change(prior, battery))
    key = ",".join(f"{time}:{volume:.1f}" for time, volume in zip(pair, volumes, strict=True))
    return {"pair_key": key, "max_matched_mwh": float(sizes.min()), "max_unmatched_mwh": float(sizes.max())}


def score_day(study, day, schedule, battery, archived, stage, later, history, expected):
    original, context, scenarios, _, _, _, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rows, estimate, _ = stage
    quotes = auction_quote_limits(estimate, study.auction)
    eligible = np.arange(len(context.timeline))
    prior = original["ida1_position_known_at"].iat[0]
    template = original["ida2_filled_mwh"].to_numpy()
    base_fills, _ = project_joint_fills(ROOT, eligible, context.offered, context.limits, scenarios[ROOT], study.costs, study.auction)
    latest = rows["ida_published_at"].max() if rows["ida_published_at"].notna().all() else pd.NaT
    records = []
    for candidate in archived.itertuples(index=False):
        offers, limits = bid_from_changes(context, candidate.changed_orders, quotes)
        old, new = pair_locations(context.offered, offers)
        forecast, _ = project_joint_fills(ROOT, eligible, offers, limits, scenarios[ROOT], study.costs, study.auction)
        actual, _, _, _, _, _ = clear_auction_at_gate(rows, eligible, offers, limits, ROOT, study.costs, study.auction, prior)
        stats = {"old_forecast": fill_statistics(base_fills, context.position, battery, old),
                 "new_forecast": fill_statistics(forecast, context.position, battery, new),
                 "old_actual": fill_statistics(template, context.position, battery, old),
                 "new_actual": fill_statistics(actual, context.position, battery, new)}
        stats["old_forecast"].update(pair_limits(context, battery, context.offered, old))
        stats["new_forecast"].update(pair_limits(context, battery, offers, new))
        fields = {f"{name}_{field}": value for name, result in stats.items() for field, value in result.items()}
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "settled_gain_eur": candidate.settled_gain_eur, "gate_utc": rows["gate"].iat[0],
                        "outcome_published_utc": latest, **fields,
                        **guarded_scores(getattr(candidate, UPDATED), stats["old_forecast"], stats["new_forecast"])})
    return records


def calibrate(outcomes):
    """Estimate forecast corrections from earlier distinct pairs and cleared outcomes."""
    date, gate = pd.to_datetime(outcomes["date"]), pd.to_datetime(outcomes["gate_utc"], utc=True)
    issued = pd.to_datetime(outcomes["outcome_published_utc"], utc=True)
    keys, diagnostics = ("pair_key", *FEATURES), ("actual_matched_mwh", "actual_unmatched_mwh")
    inputs = {}
    for role in ("old", "new"):
        earlier = outcomes[[f"{role}_forecast_{field}" for field in keys]].copy()
        earlier.columns = list(keys)
        for field in QUANTITIES:
            earlier[f"actual_{field}"] = outcomes[f"{role}_actual_{field}"]
        inputs[role] = earlier.assign(date=date, issued=issued)
    labels = pd.concat(list(inputs.values()), ignore_index=True).dropna(subset=["issued"]).drop_duplicates(["date", "pair_key"])
    scored = outcomes.copy()
    scored[CALIBRATED] = scored[PAIRED]
    scored["calibration_days"] = 0
    scored["latest_calibration_date"] = pd.NaT
    for day in date.unique():
        today = date.eq(day)
        earlier = labels.loc[labels["date"].le(day - pd.Timedelta(days=TRAINING_BUFFER_DAYS)) & labels["issued"].lt(gate[today].min())]
        n = earlier["date"].nunique()
        if n < TRAINING_MIN_DAYS:
            continue
        weights = 1. / earlier["date"].map(earlier["date"].value_counts()).to_numpy()
        weights /= weights.sum()
        y = earlier[list(diagnostics)].to_numpy() - earlier[list(QUANTITIES)].to_numpy()
        predictions = {}
        for role, frame in inputs.items():
            selected = frame.loc[today]
            correction = ridge_prices(earlier[list(FEATURES)].to_numpy(), y, selected[list(FEATURES)].to_numpy(), weights)
            estimate = selected[list(QUANTITIES)].to_numpy() + CALIBRATION_WEIGHT * correction
            predictions[role] = np.clip(estimate, 0., selected[list(CAPS)].to_numpy())
        difference = predictions["new"] - predictions["old"]
        valid = (difference[:, 0] >= -FILL_TOLERANCE) & (difference[:, 1] <= FILL_TOLERANCE)
        scored.loc[today, CALIBRATED] = scored.loc[today, BASE].where(valid, 0.)
        scored.loc[today, "calibration_days"] = n
        scored.loc[today, "latest_calibration_date"] = earlier["date"].max()
    verified = issued.notna()
    preserves = scored["new_actual_matched_mwh"].ge(scored["old_actual_matched_mwh"] - FILL_TOLERANCE)
    balanced = scored["new_actual_unmatched_mwh"].le(scored["old_actual_unmatched_mwh"] + FILL_TOLERANCE)
    scored[ACTUAL_GUARD] = scored[PAIRED].where(~verified, scored[BASE].where(preserves & balanced, 0.))
    return scored


def accuracy(outcomes):
    valid = outcomes.loc[outcomes["outcome_published_utc"].notna()]
    fields = ["new_actual_both", "new_forecast_both", "new_actual_one_side", "new_forecast_one_side",
              "new_actual_unmatched_mwh", "new_forecast_unmatched_mwh"]
    vals = valid[fields].copy()
    vals["joint_brier"] = valid["new_actual_both"].sub(valid["new_forecast_both"]).pow(2)
    vals["independent_brier"] = valid["new_actual_both"].sub(valid["new_forecast_independent_both"]).pow(2)
    vals["unmatched_abs_error_mwh"] = valid["new_actual_unmatched_mwh"].sub(valid["new_forecast_unmatched_mwh"]).abs()
    return vals.groupby([valid["window"], valid["date"]]).mean().groupby("window").mean().to_dict(orient="index")


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    daily = read_control(study, args.control_replay)
    fixed = daily.loc[daily["policy"].eq(CONTROL)].set_index("date").sort_index()
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    archived, hashes = load_replacements(study, args.nearby, args.all_day, fixed_hash, FORECAST)
    prices = read_json(args.repricing / "summary.json")
    if prices["fixed_replay_sha256"] != fixed_hash or prices["replacement_sha256"] != hashes or prices["dates"] != [START, DESIGN_END]:
        raise ValueError("Use the same gate-time weather forecasts and archived candidate menu")
    prior_file = args.repricing / "alternatives.csv"
    keys = ["date", "window", "changed_orders"]
    prior = pd.read_csv(prior_file, usecols=[*keys, UPDATED])
    archived = archived.merge(prior, on=keys, validate="one_to_one")
    if len(archived) != len(prior) or archived.groupby("window").size().to_dict() != prices["alternatives"]:
        raise ValueError("Require the complete weather-forecast shortlist")
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, (date, candidates) in enumerate(archived.groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(score_day(study, day, schedule, battery, candidates, study.stages[ROOT][day], forwards[day], history, fixed.at[date, "net_eur"]))
        if i % 7 == 0:
            print(f"Compared joint IDA2 fills through {date}", flush=True)
    outcomes = calibrate(pd.DataFrame(records))
    decisions = choices(outcomes, (*POLICIES, CALIBRATED, ACTUAL_GUARD), "settled_gain_eur")
    totals = decisions.groupby(["window", "information"])["settled_gain_eur"].sum().unstack()
    for window in totals.index:
        np.testing.assert_allclose(totals.at[window, BASE], prices["gain_eur"][window][UPDATED], atol=.002, rtol=0.)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fixed_hash, "replacement_sha256": hashes,
               "repricing_sha256": fingerprint(prior_file), "alternatives": outcomes.groupby("window").size().to_dict(),
               "uses_actual_clearing": [ACTUAL_GUARD], "calibration_buffer_days": TRAINING_BUFFER_DAYS,
               "minimum_calibration_days": TRAINING_MIN_DAYS, "calibration_weight": CALIBRATION_WEIGHT,
               "calibrated_dates": outcomes.loc[outcomes["calibration_days"].gt(0)].groupby("window")["date"].nunique().to_dict(),
               "executable_pairs": accuracy(outcomes), "gain_eur": totals.to_dict(orient="index"),
               "monthly_gain_eur": {f"{window} {month}": rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for (window, month), rows in decisions.groupby(["window", decisions["date"].str[:7]])},
               "weakest_days_change_eur": inventory_impact(decisions, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", decisions.to_csv(index=False).encode())
    print(totals.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "nearby", "all-day", "repricing", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
