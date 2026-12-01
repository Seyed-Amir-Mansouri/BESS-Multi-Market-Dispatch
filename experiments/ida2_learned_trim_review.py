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
from experiments.ida2_value_waterfall import WINTER_DATES


APRIL = "2026-04-01"
CURRENT, RULE, LEARNED, BOTH = POLICIES = ("original_bids", "partial_trim_rule", "learned_trim_review", "agreement_review")
ALTERNATIVES = ("trim", "resize_down", "skip")
TAIL_WEIGHT = .10
MAX_TRAINING_GAIN_EUR = 80.
MIN_TRAINING_DAYS = 12
ROUNDS = 64
MODEL = {"num_leaves": 7, "min_data_in_leaf": 18, "learning_rate": .045, "lambda_l2": 10., "seed": 2026,
         "num_threads": 1, "deterministic": True, "force_col_wise": True, "verbosity": -1}
MATCHED_SETTINGS = ("markets", "overnight_bounds_mwh", "market_inputs_sha256", "control_settings", "paths", "risk_weight", "size_fractions")


def build_features(frame):
    features = bid_features(frame).drop(columns=["move", "resize_up"])
    features["gain_without_ida3_eur"] = frame["forecast_without_ida3"]
    return features


def training_mask(frame, first):
    release = eligible_days(pd.to_datetime(frame["date"]), pd.Timestamp(first))
    return release & frame["action"].isin(ALTERNATIVES)


def fit_review(frame, features, first=APRIL, rounds=ROUNDS):
    ready = training_mask(frame, first)
    dates = frame.loc[ready, "date"]
    if dates.nunique() < MIN_TRAINING_DAYS:
        raise ValueError("Too few independent development delivery days to fit the bid reviewer")
    weights = 1. / dates.map(dates.value_counts()).to_numpy()
    weights /= weights.mean()
    gain = frame.loc[ready, "settled_gain_eur"].clip(-MAX_TRAINING_GAIN_EUR, MAX_TRAINING_GAIN_EUR)
    sample = lgb.Dataset(features.loc[ready], label=gain, weight=weights)
    expected = lgb.train({**MODEL, "objective": "regression"}, sample, num_boost_round=rounds)
    lower = lgb.train({**MODEL, "objective": "quantile", "alpha": .10}, sample, num_boost_round=rounds)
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


def load_menu(attribution, control, period):
    alternatives, reference = attribution / "alternatives.csv", control / "daily.csv"
    audit = read_json(attribution / "summary.json")
    hashes = {"alternatives_sha256": fingerprint(alternatives), "reference_sha256": fingerprint(reference)}
    if audit["dates"] != list(period) or audit["fixed_replay_sha256"] != hashes["reference_sha256"] or not audit["additional_sizes"]:
        raise ValueError("Supply expanded order attribution and its matched fixed replay for the requested dates")
    candidate = pd.read_csv(alternatives, keep_default_na=False)
    original = pd.read_csv(reference)
    fixed = original.loc[original["policy"].eq(CONTROL)].set_index("date").sort_index()
    dates = pd.date_range(*period).strftime("%Y-%m-%d")
    if (not candidate["date"].between(*period).all() or not fixed.index.equals(dates.rename("date"))
            or candidate.duplicated(["date", "order"]).any()
            or candidate["action"].ne("current").sum() != audit["scored_alternatives"]):
        raise ValueError("Expected the complete, unique order menu and matched daily reference")
    menu = candidate.loc[candidate["action"].isin(("current", *ALTERNATIVES))].copy()
    if not menu.loc[menu["action"].eq("current"), "settled_gain_eur"].abs().le(.002).all():
        raise ValueError("Keeping the original order must reproduce the fixed settlement")
    return menu, fixed, audit, hashes


def run(args):
    first, last = (START, "2026-03-31") if args.score_march else (APRIL, DESIGN_END)
    development, fixed, audit, hashes = load_menu(args.attribution, args.control_replay, (START, DESIGN_END))
    winter_hashes = None
    menu = development
    if args.winter_attribution is not None:
        winter, _, warm, winter_hashes = load_menu(args.winter_attribution, args.winter_control_replay, WINTER_DATES)
        if not warm.get("winter_trim_labels") or any(warm[key] != audit[key] for key in MATCHED_SETTINGS):
            raise ValueError("Winter and development examples must use identical markets, assets, quotes and scoring assumptions")
        menu = pd.concat([winter, development], ignore_index=True)
    dates = pd.date_range(first, last).strftime("%Y-%m-%d")
    features = build_features(menu)
    expected, lower, training = fit_review(menu, features, first, args.rounds)
    test = menu.loc[menu["date"].between(first, last)].copy()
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
    trims = test.loc[test["action"].isin(("trim", "resize_down")) & test["learned_score_eur"].gt(MIN_GAIN_EUR)]
    selected_trims = trims.loc[trims.groupby("date")["learned_score_eur"].idxmax()]
    write_json(args.output / "summary.json", {"dates": [first, last], "days": len(dates), "training_dates": sorted(training.unique()),
               "training_days_by_month": training.drop_duplicates().str[:7].value_counts().sort_index().to_dict(),
               "orders_trained": len(training), "orders_scored": int(test["action"].ne("current").sum()),
               "label_delay_days": LABEL_DELAY_DAYS, "minimum_gain_eur": MIN_GAIN_EUR, "max_training_gain_eur": MAX_TRAINING_GAIN_EUR,
               "model": MODEL, "rounds": args.rounds, "tail_weight": TAIL_WEIGHT, "features": list(features.columns),
               "net_eur": cash.sum().to_dict(), "gain_eur": gains.sum().to_dict(),
               "weakest_days_change_eur": tail.sub(tail[CURRENT]).to_dict(),
               "revised_days": chosen["action"].ne("current").groupby(chosen["policy"]).sum().to_dict(),
               "gain_by_action_eur": {policy: rows.groupby("action")["gain_eur"].sum().to_dict() for policy, rows in chosen.groupby("policy")},
               "trim_only_diagnostic": {"gain_eur": float(selected_trims["settled_gain_eur"].sum()), "dates_changed": len(selected_trims)},
               "best_menu_choice_with_hindsight_eur": float(upper.sum()),
               "source_alternatives_sha256": hashes["alternatives_sha256"], "source_reference_sha256": hashes["reference_sha256"],
               "winter_sources": winter_hashes})
    atomic_write(args.output / "choices.csv", chosen.to_csv(index=False).encode())
    atomic_write(args.output / "scores.csv", test[["date", "order", "action", "changes", "forecast_all", "learned_mean_eur",
                                                   "learned_p10_eur", "learned_score_eur", "settled_gain_eur"]].to_csv(index=False).encode())
    print(gains.sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("attribution", "control-replay", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--winter-attribution", type=Path)
    parser.add_argument("--winter-control-replay", type=Path)
    parser.add_argument("--score-march", action="store_true", help="Test March using only eligible winter labels")
    parser.add_argument("--rounds", type=int, default=ROUNDS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    winter = args.winter_attribution, args.winter_control_replay
    if (any(winter) or args.score_march) and not all(winter):
        parser.error("The winter extension requires --winter-attribution and --winter-control-replay together")
    run(args)


if __name__ == "__main__":
    main()
