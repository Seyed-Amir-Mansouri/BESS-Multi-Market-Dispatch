"""Test whether older delivery settlements improve the ranking of IDA2 bid revisions."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_lsmc import ridge_fit
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END
from experiments.auction_timing_confidence import CONTROL
from experiments.ida2_buyback_guard import MIN_GAIN_EUR
from experiments.ida2_curve_replay import START
from experiments.ida2_move_execution import MOVE
from experiments.ida2_value_waterfall import COMPONENTS


REFERENCE = "original_bids"
FORECAST = "forecast_rank"
CORRECTIONS = ("ridge_delivery", "boosted_delivery")
MIN_HISTORY_DAYS = 18
LABEL_DELAY_DAYS = 7
MAX_CORRECTION_EUR = 25.
CORRECTION_WEIGHT = .50
RIDGE_PENALTY = .10
BOOST_ROUNDS = 60
BOOST_SETTINGS = {"objective": "regression", "learning_rate": .04, "num_leaves": 7, "min_data_in_leaf": 32,
                  "lambda_l2": 12., "verbosity": -1, "seed": 2026, "num_threads": 1}


def bid_features(frame):
    forecast = frame[[f"predicted_{name}" for name in COMPONENTS]].copy()
    forecast["risk_discount_eur"] = forecast.sum(axis=1) - frame["forecast_all"]
    changes = [MOVE.findall(value) for value in frame["changes"]]
    forecast["changed_quarters"] = [len(row) for row in changes]
    forecast["changed_offered_mwh"] = [sum(abs(float(after) - float(before)) / 4. for _, before, after in row) for row in changes]
    forecast["offered_net_change_mwh"] = [sum((float(after) - float(before)) / 4. for _, before, after in row) for row in changes]
    for action in ("skip", "move", "trim", "resize_up", "resize_down"):
        forecast[action] = frame["action"].eq(action).astype(float)
    return forecast


def eligible_days(dates, date):
    # The decision is the evening before delivery. Conservatively allow at least
    # a full week after each earlier delivery day before learning from settlement.
    return dates < date - pd.Timedelta(days=LABEL_DELAY_DAYS)


def corrected_scores(frame):
    dates = pd.to_datetime(frame["date"])
    active = frame["action"].ne("current")
    features = bid_features(frame)
    base = frame["forecast_all"]
    target = sum(frame[f"actual_{name}"] - frame[f"predicted_{name}"] for name in COMPONENTS[1:])
    scores = pd.DataFrame({FORECAST: base, **{name: base.copy() for name in CORRECTIONS}})
    training = {}
    for date in dates.unique():
        current = dates.eq(date) & active
        history = eligible_days(dates, date) & active
        older_dates = dates[history]
        if not current.any() or older_dates.nunique() < MIN_HISTORY_DAYS:
            continue
        weights = 1. / older_dates.map(older_dates.value_counts()).to_numpy()
        weights /= weights.mean()
        design, outcome = features.loc[history], target[history]
        sqrt_weight = np.sqrt(weights)
        ridge = ridge_fit(design.to_numpy() * sqrt_weight[:, None], outcome.to_numpy() * sqrt_weight, RIDGE_PENALTY)
        boost = lgb.train(BOOST_SETTINGS, lgb.Dataset(design, label=outcome, weight=weights), num_boost_round=BOOST_ROUNDS)
        estimates = features.loc[current].to_numpy() @ ridge, boost.predict(features.loc[current], num_threads=1)
        for policy, estimate in zip(CORRECTIONS, estimates, strict=True):
            scores.loc[current, policy] += CORRECTION_WEIGHT * np.clip(estimate, -MAX_CORRECTION_EUR, MAX_CORRECTION_EUR)
        training[date.strftime("%Y-%m-%d")] = {"days": int(older_dates.nunique()), "rows": int(history.sum()),
                                                 "last_delivery": older_dates.max().strftime("%Y-%m-%d")}
    return scores, training


def choices(frame, scores, training):
    picks = []
    for date, rows in frame.groupby("date", sort=True):
        reference = rows.loc[rows["action"].eq("current")].index.item()
        for policy in (REFERENCE, *scores.columns):
            chosen, value = reference, 0.
            if policy != REFERENCE and date in training:
                ranked = scores.loc[rows.index, policy]
                best = ranked.idxmax()
                if ranked.at[best] > MIN_GAIN_EUR:
                    chosen, value = best, ranked.at[best]
            row = frame.loc[chosen]
            picks.append({"date": date, "policy": policy, "action": row["action"], "order": int(row["order"]),
                          "forecast_gain_eur": float(value), "gain_eur": float(row["settled_gain_eur"])})
    return pd.DataFrame(picks)


def run(args):
    replay_file = args.control_replay / "daily.csv"
    source = read_json(args.attribution / "summary.json")
    if source["dates"] != [START, DESIGN_END] or source["fixed_replay_sha256"] != fingerprint(replay_file):
        raise ValueError("Use the matching March–April settlement and order attribution")
    candidates = args.attribution / "alternatives.csv"
    frame = pd.read_csv(candidates, keep_default_na=False)
    control = pd.read_csv(replay_file)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date")
    if not frame["date"].between(START, DESIGN_END).all() or not frame["date"].isin(fixed.index).all():
        raise ValueError("The calibration must use only matched development days")
    scores, training = corrected_scores(frame)
    daily = choices(frame, scores, training)
    gains = daily.pivot(index="date", columns="policy", values="gain_eur").reindex(fixed.index).fillna(0.)
    cash, inventory = gains.add(fixed["net_eur"], axis=0), gains.add(fixed["net_with_inventory_eur"], axis=0)
    weakest = np.clip(.10 * len(fixed) - np.arange(len(fixed)), 0., 1.)
    worst = pd.Series(weakest @ np.sort(inventory, axis=0) / weakest.sum(), index=inventory.columns)
    monthly = gains.groupby(gains.index.str[:7]).sum()
    summary = {"dates": source["dates"], "alternatives_sha256": fingerprint(candidates), "control_daily_sha256": fingerprint(replay_file),
               "label_delay_days": LABEL_DELAY_DAYS, "minimum_history_days": MIN_HISTORY_DAYS, "correction_weight": CORRECTION_WEIGHT,
               "ridge_penalty": RIDGE_PENALTY, "boost_rounds": BOOST_ROUNDS, "boost_settings": BOOST_SETTINGS,
               "max_unweighted_correction_eur": MAX_CORRECTION_EUR, "minimum_score_eur": MIN_GAIN_EUR, "training": training,
               "net_eur": cash.sum().to_dict(), "gain_eur": gains.sum().to_dict(), "monthly_gain_eur": monthly.to_dict(),
               "weakest_days_change_eur": worst.sub(worst[REFERENCE]).to_dict()}
    write_json(args.output / "summary.json", summary)
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(gains.sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("control-replay", "attribution", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
