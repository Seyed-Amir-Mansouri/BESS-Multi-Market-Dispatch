"""Compare handmade and learned IDA2 bid reviews on exact settled alternatives."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END
from experiments.auction_timing_confidence import CONTROL
from experiments.ida2_buyback_guard import MIN_GAIN_EUR
from experiments.ida2_curve_replay import START
from experiments.ida2_delivery_calibration import LABEL_DELAY_DAYS, bid_features, eligible_days


APRIL = "2026-04-01"
CURRENT, RULE, LEARNED, BOTH = POLICIES = ("original_bids", "partial_trim_rule", "learned_trim_review", "agreement_review")
ALTERNATIVES = ("trim", "resize_down", "skip")
TAIL_WEIGHT = .10
MAX_TRAINING_GAIN_EUR = 80.
MIN_TRAINING_DAYS = 12
ROUNDS = 64
MODEL = {"num_leaves": 7, "min_data_in_leaf": 18, "learning_rate": .045, "lambda_l2": 10., "seed": 2026,
         "num_threads": 1, "deterministic": True, "force_col_wise": True, "verbosity": -1}


def build_features(frame):
    features = bid_features(frame).drop(columns=["move", "resize_up"])
    features["gain_without_ida3_eur"] = frame["forecast_without_ida3"]
    return features


def training_mask(frame):
    release = eligible_days(pd.to_datetime(frame["date"]), pd.Timestamp(APRIL))
    return release & frame["action"].isin(ALTERNATIVES)


def fit_review(frame, features):
    ready = training_mask(frame)
    dates = frame.loc[ready, "date"]
    if dates.nunique() < MIN_TRAINING_DAYS:
        raise ValueError("Too few independent development delivery days to fit the bid reviewer")
    weights = 1. / dates.map(dates.value_counts()).to_numpy()
    weights /= weights.mean()
    gain = frame.loc[ready, "settled_gain_eur"].clip(-MAX_TRAINING_GAIN_EUR, MAX_TRAINING_GAIN_EUR)
    sample = lgb.Dataset(features.loc[ready], label=gain, weight=weights)
    expected = lgb.train({**MODEL, "objective": "regression"}, sample, num_boost_round=ROUNDS)
    lower = lgb.train({**MODEL, "objective": "quantile", "alpha": .10}, sample, num_boost_round=ROUNDS)
    return expected, lower, dates


def select_orders(rows):
    original = rows.loc[rows["action"].eq("current")].index.item()

    def ranked(column, eligible):
        if eligible.empty:
            return original
        top = eligible[column].idxmax()
        return top if rows.at[top, column] > MIN_GAIN_EUR else original

    trims = rows["action"].isin(("trim", "resize_down"))
    forecast = ranked("forecast_all", rows.loc[trims])
    learned = ranked("learned_score_eur", rows.loc[rows["action"].isin(ALTERNATIVES)])
    agreement = learned if learned == forecast else original
    return dict(zip(POLICIES, (original, forecast, learned, agreement), strict=True))


def run(args):
    sources = args.attribution / "alternatives.csv", args.control_replay / "daily.csv"
    alternatives, reference = sources
    audit = read_json(args.attribution / "summary.json")
    if (audit["dates"] != [START, DESIGN_END] or audit["fixed_replay_sha256"] != fingerprint(reference)
            or not audit["additional_sizes"]):
        raise ValueError("Supply the expanded development bid attribution and its matched fixed replay")
    candidate = pd.read_csv(alternatives, keep_default_na=False)
    original = pd.read_csv(reference)
    fixed = original.loc[original["policy"].eq(CONTROL)].set_index("date").sort_index()
    dates = pd.date_range(APRIL, DESIGN_END).strftime("%Y-%m-%d")
    if (not candidate["date"].between(START, DESIGN_END).all() or not candidate["date"].isin(fixed.index).all()
            or not dates.isin(fixed.index).all() or candidate.duplicated(["date", "order"]).any()
            or candidate["action"].ne("current").sum() != audit["scored_alternatives"]):
        raise ValueError("Expected the complete, unique order menu and matched daily reference")
    menu = candidate.loc[candidate["action"].isin(("current", *ALTERNATIVES))].copy()
    if not menu.loc[menu["action"].eq("current"), "settled_gain_eur"].abs().le(.002).all():
        raise ValueError("Keeping the original order must reproduce the fixed settlement")
    features = build_features(menu)
    expected, lower, training = fit_review(menu, features)
    test = menu.loc[menu["date"].ge(APRIL)].copy()
    test["learned_mean_eur"] = expected.predict(features.loc[test.index], num_threads=1)
    test["learned_p10_eur"] = lower.predict(features.loc[test.index], num_threads=1)
    test["learned_score_eur"] = ((1. - TAIL_WEIGHT) * test["learned_mean_eur"]
                                 + TAIL_WEIGHT * np.minimum(test["learned_mean_eur"], test["learned_p10_eur"]))
    records = []
    by_day = dict(tuple(test.groupby("date", sort=True)))
    for day in dates:
        rows = by_day.get(day)
        if rows is None:
            records.extend({"date": day, "policy": policy, "order": None, "action": "current", "gain_eur": 0., "changes": ""}
                           for policy in POLICIES)
            continue
        for policy, index in select_orders(rows).items():
            choice = rows.loc[index]
            records.append({"date": day, "policy": policy, "order": int(choice["order"]), "action": choice["action"],
                            "gain_eur": float(choice["settled_gain_eur"]), "changes": choice["changes"]})
    chosen = pd.DataFrame(records)
    gains = chosen.pivot(index="date", columns="policy", values="gain_eur").reindex(dates)
    baseline = fixed.loc[dates]
    cash, inventory = gains.add(baseline["net_eur"], axis=0), gains.add(baseline["net_with_inventory_eur"], axis=0)
    weakest = np.clip(.10 * len(dates) - np.arange(len(dates)), 0., 1.)
    tail = pd.Series(weakest @ np.sort(inventory, axis=0) / weakest.sum(), index=inventory.columns)
    upper = test.groupby("date")["settled_gain_eur"].max().clip(lower=0.)
    write_json(args.output / "summary.json", {"dates": [APRIL, DESIGN_END], "days": len(dates), "training_dates": sorted(training.unique()),
               "orders_trained": len(training), "orders_scored": int(test["action"].ne("current").sum()),
               "label_delay_days": LABEL_DELAY_DAYS, "minimum_gain_eur": MIN_GAIN_EUR, "max_training_gain_eur": MAX_TRAINING_GAIN_EUR,
               "model": MODEL, "rounds": ROUNDS, "tail_weight": TAIL_WEIGHT, "features": list(features.columns),
               "net_eur": cash.sum().to_dict(), "gain_eur": gains.sum().to_dict(),
               "weakest_days_change_eur": tail.sub(tail[CURRENT]).to_dict(),
               "revised_days": chosen["action"].ne("current").groupby(chosen["policy"]).sum().to_dict(),
               "gain_by_action_eur": {policy: rows.groupby("action")["gain_eur"].sum().to_dict() for policy, rows in chosen.groupby("policy")},
               "best_menu_choice_with_hindsight_eur": float(upper.sum()),
               "source_alternatives_sha256": fingerprint(alternatives), "source_reference_sha256": fingerprint(reference)})
    atomic_write(args.output / "choices.csv", chosen.to_csv(index=False).encode())
    atomic_write(args.output / "scores.csv", test[["date", "order", "action", "changes", "forecast_all", "learned_mean_eur",
                                                   "learned_p10_eur", "learned_score_eur", "settled_gain_eur"]].to_csv(index=False).encode())
    print(gains.sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("attribution", "control-replay", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
