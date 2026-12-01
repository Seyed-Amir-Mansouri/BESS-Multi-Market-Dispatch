"""Screen afternoon forecast updates on earlier IDA2 price errors."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID, Market
from bess_optimizer.weather import MODEL, WEATHER_COLUMNS, fetch_run
from experiments.auction_timing_carry import DESIGN_END
from experiments.ida2_curve_replay import MAX_SHIFT, MIN_TRAINING_DAYS, PENALTY, START, predictors
from experiments.ida2_earlier_curves import LEAD


WEATHER_LAG = timedelta(minutes=405)
QUANTILES = ["q10_eur_mwh", "q50_eur_mwh", "q90_eur_mwh"]


def runs_at_gate(day):
    prior = day - timedelta(days=1)
    original = datetime.combine(prior, time(6), UTC)
    updated = datetime.combine(prior, time(12), UTC)
    gate = Market.IDA2.auction_gate(day).astimezone(UTC)
    if updated + WEATHER_LAG >= gate - LEAD:
        return None
    return original, updated


def weather_history(examples, prior_cache, afternoon_cache, *, download=False):
    groups = [(rows, runs_at_gate(day.date())) for day, rows in examples.groupby("date")]
    eligible = [(rows, runs) for rows, runs in groups if runs is not None]
    caches = prior_cache, afternoon_cache
    if download:
        jobs = [job for _, selected in eligible for job in zip(selected, caches, strict=True)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for _ in pool.map(lambda job: fetch_run(*job), jobs):
                pass
    records, hashes = [], {}
    for rows, selected in eligible:
        _, newer = selected
        indices = pd.DatetimeIndex(rows["delivery_utc"]).floor("h")
        paths = [cache / f"{MODEL}_{run:%Y%m%dT%H}_spain.json" for run, cache in zip(selected, caches, strict=True)]
        if not all(path.is_file() for path in paths):
            continue
        aligned = []
        for run, cache, path in zip(selected, caches, paths, strict=True):
            _, values = fetch_run(run, cache)
            hashes[path.name] = fingerprint(path)
            aligned.append(values.reindex(indices).to_numpy())
        records.append(rows.assign(**{f"{name}_{col}": data[:, i] for name, data in zip(("older", "newer"), aligned, strict=True)
                                      for i, col in enumerate(WEATHER_COLUMNS)},
                                   weather_run_utc=newer, weather_assumed_ready_utc=newer + WEATHER_LAG))
    if not records:
        raise ValueError("No cached weather snapshot pairs for development")
    known = pd.concat(records, ignore_index=True)
    weather = [f"{name}_{col}" for name in ("older", "newer") for col in WEATHER_COLUMNS]
    return known.dropna(subset=weather), hashes


def weather_predictors(frame):
    clock = pd.DatetimeIndex(frame["delivery_utc"])
    base = predictors(clock, frame["day_ahead_eur_mwh"].to_numpy(), frame["ida1_known_spread"].to_numpy(), frame[QUANTILES].to_numpy())
    old, new = (frame[[f"{name}_{col}" for col in WEATHER_COLUMNS]].to_numpy().T for name in ("older", "newer"))
    temp, wind, sun = new
    heat = np.maximum(18. - temp, 0.)
    previous_heat = np.maximum(18. - old[0], 0.)
    shocks = np.clip((new - old).T / [2., 2., 100.], -3., 3.)
    # A rise in wind or solar can reduce residual demand, with a larger effect on expensive hours.
    renewable = shocks[:, 1] + shocks[:, 2]
    design = np.column_stack((base, shocks, (heat - previous_heat) / 2., wind / 8., sun / 350., renewable * base[:, 1]))
    return {"prices": base, "afternoon": design}


def boosted_forecast(features, target, weights):
    data = lgb.Dataset(features, label=target, weight=weights)
    return lgb.train({"objective": "quantile", "alpha": .5, "learning_rate": .05, "num_leaves": 7,
                      "min_data_in_leaf": 80, "lambda_l2": 12., "seed": 2026, "num_threads": 2,
                      "deterministic": True, "force_col_wise": True, "verbosity": -1}, data, num_boost_round=50)


def earlier_sample(examples, first):
    gate = pd.Timestamp(Market.IDA2.auction_gate(first.date()))
    return examples.loc[examples["date"].lt(first) & examples["outcome_issue"].lt(gate)]


def fit_sample(earlier):
    features = weather_predictors(earlier)
    target = np.clip((earlier["price_eur_mwh"] - earlier["q50_eur_mwh"]).to_numpy(), -42., 42.)
    late = earlier["delivery_utc"].dt.tz_convert(MADRID).dt.hour.ge(20).to_numpy()
    weights = 1. + 2. * late + 3. * earlier["current_bid_mw"].ne(0.).to_numpy()
    return features, target, weights


def forecast_errors(examples):
    errors = []
    for first in pd.date_range(START, DESIGN_END)[::7]:
        earlier = earlier_sample(examples, first)
        test = examples.loc[examples["date"].ge(first) & examples["date"].lt(first + pd.Timedelta(days=7))].copy()
        if earlier["date"].nunique() < MIN_TRAINING_DAYS or test.empty:
            continue
        x_train, target, weights = fit_sample(earlier)
        x_test = weather_predictors(test)
        residual = (test["price_eur_mwh"] - test["q50_eur_mwh"]).to_numpy()
        scored = test[["date", "delivery_utc", "current_bid_mw"]].copy()
        scored["reference"] = np.abs(residual)
        for name, features in x_train.items():
            weighted = features * np.sqrt(weights[:, None])
            beta = np.linalg.solve(weighted.T @ weighted + PENALTY * np.eye(weighted.shape[1]), weighted.T @ (target * np.sqrt(weights)))
            ridge = x_test[name] @ beta
            boosted = boosted_forecast(features, target, weights).predict(x_test[name], num_threads=2)
            for model, correction in (("ridge", ridge), ("lightgbm", boosted)):
                scored[f"{model}_{name}"] = np.abs(residual - np.clip(correction, -MAX_SHIFT, MAX_SHIFT))
        errors.append(scored)
    if not errors:
        raise ValueError("Not enough released forecast pairs for blocked development scoring")
    return pd.concat(errors, ignore_index=True)


def archived_samples(examples_path, auctions_path):
    examples = pd.read_csv(examples_path, parse_dates=["date"])
    if not examples["date"].between(START, DESIGN_END).all() or not examples["market"].eq(Market.IDA2).all():
        raise ValueError("Use the March–April IDA2 development diagnosis")
    examples["delivery_utc"] = pd.to_datetime(examples["delivery_utc"], utc=True, format="mixed")
    auctions = pd.read_csv(auctions_path)
    target = auctions.loc[auctions["market"].eq(Market.IDA2) & auctions["status"].eq("cleared"),
                          ["delivery_utc", "price_eur_mwh", "volume_report_issued_at"]].copy()
    target["delivery_utc"] = pd.to_datetime(target["delivery_utc"], utc=True, format="mixed")
    observed = examples.merge(target, on="delivery_utc", validate="one_to_one")
    observed["outcome_issue"] = confirmed_issues(observed["volume_report_issued_at"], gate_times(observed["date"], Market.IDA2))
    return observed.dropna(subset=["outcome_issue", "day_ahead_eur_mwh", "ida1_known_spread", "price_eur_mwh", *QUANTILES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("auctions", "examples", "prior-cache", "afternoon-cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    valid = archived_samples(args.examples, args.auctions)
    weather, hashes = weather_history(valid, args.prior_cache, args.afternoon_cache, download=args.download)
    errors = forecast_errors(weather)
    local = errors["delivery_utc"].dt.tz_convert(MADRID)
    masks = {"all": local.notna(), "after_20": local.dt.hour.ge(20), "original_bids": errors["current_bid_mw"].ne(0.)}
    columns = errors.columns.drop(["date", "delivery_utc", "current_bid_mw"])
    results = {scope: {"quarters": int(mask.sum()), "days": errors.loc[mask, "date"].nunique(),
                       "mae_eur_mwh": errors.loc[mask, columns].mean().to_dict()} for scope, mask in masks.items() if mask.any()}
    write_json(args.output, {"development_dates": [START, DESIGN_END], "weather_input_days": weather["date"].nunique(),
                             "weather_assumed_delay_minutes": WEATHER_LAG.total_seconds() / 60.,
                             "weather_receipt_verified": False, "weather_sha256": hashes,
                             "examples_sha256": fingerprint(args.examples), "auctions_sha256": fingerprint(args.auctions),
                             "price_errors": results})
    for scope, result in results.items():
        print(scope, result, flush=True)


if __name__ == "__main__":
    main()
