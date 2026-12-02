"""Replay an IDA3 response estimate learned on earlier exact IDA2 fills."""

import argparse
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import read_control
from experiments.ida2_buyback_guard import LATER, PATHS, ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_delivery_calibration import LABEL_DELAY_DAYS, bid_features, eligible_days
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_learned_trim_review import MATCHED_SETTINGS, WINTER_DATES, load_menu
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, reconstruct_gate
from experiments.ida2_value_waterfall import COMPONENTS, MIN_RISK, forecast_delivery, repair_value


BASE, AVERAGE, PATHWISE = "forecast_rank", "average_filled_state", "response_per_scenario"
FILLED_ONLY = "response_only_for_changed_fills"
KNOWN, KNOWN_LEARNED = "known_ida2_rank", "known_ida2_learned_response"
POLICIES = (BASE, AVERAGE, PATHWISE, FILLED_ONLY, KNOWN, KNOWN_LEARNED)
ORDER_FIELDS = ["changed_quarters", "changed_offered_mwh", "offered_net_change_mwh", "skip", "resize_down", "trim"]
CONDITIONAL_FIELDS = [f"conditional_{field}" for field in COMPONENTS]
EXPECTED_FIELDS = [f"predicted_{field}" for field in COMPONENTS]
MAX_LABEL_EUR = 80.
MAX_CORRECTION_EUR = 25.
CORRECTION_WEIGHT = .5
ROUNDS = 48
MODEL = {"objective": "regression", "num_leaves": 5, "min_data_in_leaf": 16, "learning_rate": .055,
         "lambda_l2": 12., "verbosity": -1, "deterministic": True, "force_col_wise": True, "num_threads": 1}


def fit_before(day, labels):
    ready = eligible_days(pd.to_datetime(labels["date"]), day)
    history = labels.loc[ready].drop_duplicates(["date", *CONDITIONAL_FIELDS])
    dates = history["date"]
    weights = 1. / dates.map(dates.value_counts()).to_numpy(dtype=float)
    design = history[[*CONDITIONAL_FIELDS, *ORDER_FIELDS]].to_numpy(dtype=float)
    target = (history["actual_ida3_response"] - history["conditional_ida3_response"]).clip(-MAX_LABEL_EUR, MAX_LABEL_EUR)
    data = lgb.Dataset(design, label=target, weight=weights / weights.mean())
    return lgb.train(MODEL, data, num_boost_round=ROUNDS), {"training_days": int(dates.nunique()), "latest_label": dates.max(), "rows": len(dates)}


def response_correction(model, position, order):
    values = np.column_stack((position, np.broadcast_to(order, (len(position), len(order)))))
    estimate = model.predict(values, num_threads=1)
    return CORRECTION_WEIGHT * np.clip(estimate, -MAX_CORRECTION_EUR, MAX_CORRECTION_EUR)


def replay_day(study, day, schedule, battery, stage, later, history, expected, archived, model):
    _, gate, draws, pool, recovery, _, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rows, quantiles, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    up, down = anchor - premium[1], anchor + premium[0]
    quotes = auction_quote_limits(quantiles, study.auction)
    periods = np.arange(len(gate.offered))
    buybacks, conditioned = {}, {}

    def components(orders, limits):
        fills, now = project_joint_fills(ROOT, periods, orders, limits, draws[ROOT], study.costs, study.auction)
        nominal = gate.position + fills
        costs, imbalance = forecast_delivery(study, nominal, battery, recovery, up, down)
        late = repair_value(study, nominal, battery, recovery, stage, later, draws[LATER], pool, costs + imbalance, buybacks)
        average = []
        for position, base in zip(nominal, costs + imbalance, strict=True):
            key = position.tobytes()
            if key not in conditioned:
                fixed = np.broadcast_to(position, (PATHS, len(position)))
                values = repair_value(study, fixed, battery, recovery, stage, later, draws[LATER], pool,
                                      np.full(PATHS, base), buybacks)
                conditioned[key] = values.mean()
            average.append(conditioned[key])
        return nominal, np.column_stack((now, costs, imbalance, late)), np.column_stack((now, costs, imbalance, average))

    def score(paths):
        return risk_adjusted_gain(paths[:, None], np.ones(1), MIN_RISK)

    original_nominal, base, conditional_base = components(gate.offered, gate.limits)
    results = []
    for candidate in archived.itertuples(index=False):
        nominal, values, conditional = components(*bid_from_changes(gate, candidate.changes, quotes))
        position = values - base
        average = position.mean(axis=0)
        np.testing.assert_allclose(average, [getattr(candidate, field) for field in EXPECTED_FIELDS], atol=.002, rtol=0.)
        original = score(position.sum(axis=1))
        np.testing.assert_allclose(original, candidate.forecast_all, atol=.002, rtol=0.)
        features = [getattr(candidate, field) for field in ORDER_FIELDS]
        scalar = response_correction(model, average[None, :], features).item()
        corrected = response_correction(model, conditional - conditional_base, features)
        changed_fills = np.any(np.abs(nominal - original_nominal) > 1e-8, axis=1)
        # The same cleared position elicits exactly the same IDA3 response.
        only_changed = np.where(changed_fills, corrected, 0.)
        learned_known = response_correction(model, np.array([[getattr(candidate, field) for field in CONDITIONAL_FIELDS]]), features).item()
        results.append({"date": candidate.date, "window": "ida2", "changed_orders": candidate.changes,
                        "settled_gain_eur": candidate.settled_gain_eur, BASE: original, AVERAGE: original + scalar,
                        "paths_with_changed_fills": int(changed_fills.sum()),
                        PATHWISE: score(position.sum(axis=1) + corrected),
                        FILLED_ONLY: score(position.sum(axis=1) + only_changed), KNOWN: candidate.known_root,
                        KNOWN_LEARNED: candidate.known_root + learned_known})
    return results


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    control, fixed, audit, development_hash = load_menu(args.attribution, args.control_replay, DEVELOPMENT)
    early, _, warm, history_hash = load_menu(args.winter_attribution, args.winter_control_replay, WINTER_DATES)
    if not warm.get("winter_trim_labels") or any(warm[key] != audit[key] for key in MATCHED_SETTINGS):
        raise ValueError("Training alternatives must share the same markets and cash assumptions")
    if any(audit[key] != value for key, value in study.contract.items()):
        raise ValueError("The archived alternatives must use this replay's asset and controls")
    read_control(study, args.control_replay)
    archived = pd.concat([early, control], ignore_index=True)
    archived = archived.loc[archived["action"].ne("current")].copy()
    archived[ORDER_FIELDS] = bid_features(archived)[ORDER_FIELDS]
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, training = [], {}
    for i, (date, candidates) in enumerate(archived.loc[archived["date"].between(*DEVELOPMENT)].groupby("date", sort=True)):
        day = pd.Timestamp(date)
        model, training[date] = fit_before(day, archived)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(replay_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day], history, fixed.at[date, "net_eur"], candidates, model))
        if i % 8 == 0:
            print(f"Checked learned IDA3 response through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, POLICIES, "settled_gain_eur")
    gains = daily.groupby("information")["settled_gain_eur"].sum()
    selected = daily.groupby("information")["selected"].sum()
    write_json(args.output / "summary.json", {**study.contract, "dates": list(DEVELOPMENT), "history": list(WINTER_DATES), "training": training,
               "forecast_audit": {**audits, "stages": history_audit}, "label_delay_days": LABEL_DELAY_DAYS, "model": MODEL, "rounds": ROUNDS,
               "history_sha256": history_hash, "development_sha256": development_hash, "rows": len(outcomes),
               "max_training_error_eur": MAX_LABEL_EUR, "max_correction_eur": MAX_CORRECTION_EUR, "correction_weight": CORRECTION_WEIGHT,
               "gain_eur": gains.to_dict(), "bidding_days_changed": selected.to_dict(),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                                               for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "scores.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(gains.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "winter-control-replay", "attribution", "winter-attribution", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
