"""Learn to rank feasible IDA2 trims using results from the same auction."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END
from experiments.ida2_buyback_guard import MIN_GAIN_EUR
from experiments.ida2_curve_replay import START
from experiments.ida2_delivery_calibration import LABEL_DELAY_DAYS, eligible_days
from experiments.ida2_learned_trim_review import APRIL, MATCHED_SETTINGS, build_features, load_menu
from experiments.ida2_value_waterfall import WINTER_DATES


KEEP, FORECAST, LEARNED, CONFIRMED, REVIEW = POLICIES = (
    "original_bids", "forecast_trims", "pairwise_trims", "confirmed_pairwise_trims", "review_forecast_trim",
)
TRIMS = ("trim", "resize_down")
TIE_EUR = .02
MAX_PAIR_WEIGHT_EUR = 30.
MIN_PREFERENCE = .60
ROUNDS = 64
MODEL = {"objective": "binary", "num_leaves": 7, "min_data_in_leaf": 36, "learning_rate": .045,
         "lambda_l2": 10., "seed": 2026, "num_threads": 1, "deterministic": True, "force_col_wise": True, "verbosity": -1}


def pair_data(frame):
    """Normalize each delivery day's dollar-weighted preferences to one observation."""
    records = []
    for day, rows in frame.groupby("date", sort=True):
        left, right = np.triu_indices(len(rows), k=1)
        gain = rows["settled_gain_eur"].to_numpy()
        difference = gain[left] - gain[right]
        material = np.abs(difference) > TIE_EUR
        if not material.any():
            continue
        key = rows.index.to_numpy()
        difference = difference[material]
        weight = np.minimum(np.abs(difference), MAX_PAIR_WEIGHT_EUR)
        records.append(pd.DataFrame({"date": day, "left": key[left[material]], "right": key[right[material]],
                                     "gain_eur": difference, "weight": weight / weight.sum()}))
    if not records:
        raise ValueError("No distinct settled choices are available")
    return pd.concat(records, ignore_index=True)


def feature_differences(features, pairs):
    return features.loc[pairs["left"]].to_numpy() - features.loc[pairs["right"]].to_numpy()


def fit_review(frame, features, first):
    train = frame.loc[eligible_days(pd.to_datetime(frame["date"]), pd.Timestamp(first))]
    pairs = pair_data(train)
    signed = feature_differences(features, pairs)
    labels = pairs["gain_eur"].to_numpy() > 0.
    weights = pairs["weight"].to_numpy() / pairs["weight"].mean()
    model = lgb.train(MODEL, lgb.Dataset(np.vstack((signed, -signed)), label=np.r_[labels, ~labels].astype(int),
                                        weight=np.tile(weights, 2), feature_name=list(features.columns)), num_boost_round=ROUNDS)
    return model, pairs


def preferences(model, difference):
    left = model.predict(difference, num_threads=1)
    right = model.predict(-difference, num_threads=1)
    return .5 * (1. + left - right)


def select_orders(rows, features, model):
    original = rows.loc[rows["action"].eq("current")].index.item()
    signals = features.loc[rows.index].to_numpy()
    count = len(rows)
    left, right = np.triu_indices(count, k=1)
    order = pd.DataFrame(index=rows.index, columns=["preference_vs_original", "mean_preference"], dtype=float)
    order.loc[original] = .5, .5
    picks = dict.fromkeys(POLICIES, original)
    if not len(left):
        return picks, order
    matrix = np.full((count, count), .5)
    matrix[left, right] = preferences(model, signals[left] - signals[right])
    matrix[right, left] = 1. - matrix[left, right]
    order["preference_vs_original"] = matrix[:, rows.index.get_loc(original)]
    order["mean_preference"] = (matrix.sum(axis=1) - .5) / (count - 1)
    trims = rows["action"].isin(TRIMS)
    forecast = rows["forecast_all"].gt(MIN_GAIN_EUR) & trims
    preferred = order["preference_vs_original"].ge(MIN_PREFERENCE) & trims
    if forecast.any():
        proposed = rows.loc[forecast, "forecast_all"].idxmax()
        picks[FORECAST] = proposed
        if preferred.at[proposed]:
            picks[REVIEW] = proposed
    for policy, mask in ((LEARNED, preferred), (CONFIRMED, preferred & forecast)):
        if mask.any():
            picks[policy] = order.loc[mask, "mean_preference"].idxmax()
    return picks, order


def ranking_quality(rows, pairs):
    signed = pairs["gain_eur"].to_numpy() > 0.
    fore = rows.loc[pairs["left"], "forecast_all"].to_numpy() - rows.loc[pairs["right"], "forecast_all"].to_numpy()
    stats = pairs[["date", "weight"]].copy()
    for label, score, threshold in (("learned", pairs["preference"].to_numpy(), .5), ("forecast", fore, 0.)):
        correct = np.where(np.isclose(score, threshold), .5, (score > threshold) == signed)
        stats[label] = correct * stats["weight"]
    day_weight = stats.groupby("date")["weight"].sum()
    accuracy = stats.groupby("date")[["learned", "forecast"]].sum().div(day_weight, axis=0).mean()
    return {"days": len(day_weight), "pairs": len(pairs), "dollar_weighted_accuracy": accuracy.to_dict()}


def missed_value(daily, outcomes):
    best = outcomes.groupby("date")["settled_gain_eur"].max().clip(lower=0.)
    result = {}
    for policy, rows in daily.groupby("policy"):
        available = rows["date"].map(best).fillna(0.)
        gap = available - rows["gain_eur"]
        kept = rows["action"].eq("current")
        profitable = available.gt(TIE_EUR)
        result[policy] = {"while_keeping_bids_eur": float(gap[kept].sum()),
                          "on_unprofitable_trim_days_eur": float(gap[~kept & ~profitable].sum()),
                          "from_choice_of_trim_eur": float(gap[~kept & profitable].sum())}
    return result


def score_window(frame, features, fixed, first, last, output):
    model, training = fit_review(frame, features, first)
    test = frame.loc[frame["date"].between(first, last)]
    dates = pd.date_range(first, last).strftime("%Y-%m-%d")
    grouped = {day: rows for day, rows in test.groupby("date")}
    records, scores = [], []
    for day in dates:
        rows = grouped.get(day)
        if rows is None:
            records.extend({"date": day, "policy": policy, "order": None, "action": "current", "gain_eur": 0.} for policy in POLICIES)
            continue
        picks, ranking = select_orders(rows, features, model)
        for policy, index in picks.items():
            choice = rows.loc[index]
            records.append({"date": day, "policy": policy, "order": int(choice["order"]), "action": choice["action"],
                            "gain_eur": float(choice["settled_gain_eur"])})
        scores.append(rows[["date", "order", "action", "changes", "forecast_all", "settled_gain_eur"]].join(ranking))
    daily = pd.DataFrame(records)
    gains = daily.pivot(index="date", columns="policy", values="gain_eur").reindex(dates)
    cash, inventory = gains.add(fixed.loc[dates, "net_eur"], axis=0), gains.add(fixed.loc[dates, "net_with_inventory_eur"], axis=0)
    weak_weights = np.clip(.10 * len(dates) - np.arange(len(dates)), 0., 1.)
    weak = pd.Series(weak_weights @ np.sort(inventory, axis=0) / weak_weights.sum(), index=inventory.columns)
    pairs = pair_data(test)
    pairs["preference"] = preferences(model, feature_differences(features, pairs))
    involves_original = test.loc[pairs["left"], "action"].eq("current").to_numpy() | test.loc[pairs["right"], "action"].eq("current").to_numpy()
    metrics = {"dates": [first, last], "days": len(dates), "training_dates": sorted(training["date"].unique()), "training_pairs": len(training),
               "rank_quality": {"all": ranking_quality(test, pairs), "vs_original": ranking_quality(test, pairs.loc[involves_original]),
                                "between_trims": ranking_quality(test, pairs.loc[~involves_original])},
               "gain_eur": gains.sum().to_dict(), "net_eur": cash.sum().to_dict(), "weakest_days_change_eur": weak.sub(weak[KEEP]).to_dict(),
               "revised_days": daily["action"].ne("current").groupby(daily["policy"]).sum().to_dict(),
               "best_menu_choice_with_hindsight_eur": float(test.groupby("date")["settled_gain_eur"].max().clip(lower=0.).sum()),
               "missed_value": missed_value(daily, test)}
    atomic_write(output / "choices.csv", daily.to_csv(index=False).encode())
    atomic_write(output / "scores.csv", pd.concat(scores, ignore_index=True).to_csv(index=False).encode())
    print(first[:7], gains.sum().round(2).to_dict())
    return metrics


def run(args):
    earlier, _, warm, winter = load_menu(args.winter_attribution, args.winter_control_replay, WINTER_DATES)
    dev, fixed, archive, sources = load_menu(args.attribution, args.control_replay, (START, DESIGN_END))
    if not warm.get("winter_trim_labels") or any(warm[key] != archive[key] for key in MATCHED_SETTINGS):
        raise ValueError("Use identical markets, battery and scoring assumptions in winter and development")
    frame = pd.concat([earlier, dev], ignore_index=True)
    frame = frame.loc[frame["action"].isin(("current", *TRIMS))].copy()
    features = build_features(frame).drop(columns=["skip"])
    metrics = {month: score_window(frame, features, fixed, first, last, args.output / month)
               for month, first, last in (("march", START, "2026-03-31"), ("april", APRIL, DESIGN_END))}
    write_json(args.output / "summary.json", {"windows": metrics, "winter_sources": winter, "development_sources": sources,
               "model": MODEL, "rounds": ROUNDS, "feature_names": list(features.columns), "label_delay_days": LABEL_DELAY_DAYS,
               "minimum_preference": MIN_PREFERENCE, "tie_eur": TIE_EUR, "max_pair_weight_eur": MAX_PAIR_WEIGHT_EUR})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("attribution", "control-replay", "winter-attribution", "winter-control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
