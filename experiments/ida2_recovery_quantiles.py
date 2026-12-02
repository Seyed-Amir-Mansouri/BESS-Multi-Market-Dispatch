"""Test pooled quantile forecasts for signed late-day imbalance prices at the IDA2 gate."""

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_validation import write_json
from bess_optimizer.forecast import feature_frame
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS, read_market_inputs
from bess_optimizer.omie import atomic_write
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_recovery_regime import partial_market_context, recent_conditions
from experiments.ida2_recovery_risk import RECOVERY_QUARTERS, spread_library
from experiments.ida2_recovery_signal import CONTEXT, PUBLICATION_BUFFER_DAYS, SETTLEMENT, published_context, weighted_quantiles
from experiments.ida2_settlement_forecast import DECAY_DAYS, TARGET_MAX_EUR_MWH, earlier_dates


HISTORICAL, MARKET, SYSTEM = "historical_quantiles", "market_quantiles", "market_and_system_quantiles"
LEVELS = (.10, .50, .90)
SYSTEM_FORECASTS = ["demand_d1", "wind_d1", "solar_d1", "net_demand"]
MIN_TRAINING_DAYS = 45
MIN_CALIBRATION_DAYS = 14
CALIBRATION_DAYS = 31
ROUNDS = 40
MODEL = {"objective": "quantile", "num_leaves": 5, "min_data_in_leaf": 35, "learning_rate": .06,
         "lambda_l2": 10., "deterministic": True, "force_col_wise": True, "num_threads": 1, "verbosity": -1}
QUANTILE_COLUMNS = ["p10", "p50", "p90"]


def input_frames(inputs):
    auctions, esios, gas = inputs
    confirmed, panel = published_context(auctions, DEVELOPMENT[1])
    library = spread_library(panel, esios)
    market = partial_market_context(panel, confirmed)
    market = market[CONTEXT].assign(ida1_confirmed=market["late_ida1_spread"].notna().astype(float))
    market = market.join(recent_conditions(library, market.index).add_prefix("recent_"), how="inner")
    intervals = panel.loc[panel["quarter"].isin(RECOVERY_QUARTERS) & panel["da"].notna(), ["date", "delivery_utc", "quarter", "da"]]
    features = intervals.merge(market, left_on="date", right_index=True, validate="many_to_one")
    vintages = feature_frame(auctions, esios, gas, as_of=Market.IDA2)[["delivery_utc", *SYSTEM_FORECASTS]]
    features = features.merge(vintages, on="delivery_utc", how="left", validate="one_to_one")
    features = features.drop(columns="delivery_utc").set_index(["date", "quarter"]).sort_index()
    if not features.index.is_unique:
        raise ValueError("Every late delivery quarter needs a unique gate-time forecast")
    features["closing_quarter"] = features.index.get_level_values("quarter")
    return library, features


def fit_paths(train, current, expected, weights):
    paths = []
    for level in LEVELS:
        sample = lgb.Dataset(train, label=np.clip(expected, -TARGET_MAX_EUR_MWH, TARGET_MAX_EUR_MWH), weight=weights)
        model = lgb.train({**MODEL, "alpha": level}, sample, num_boost_round=ROUNDS)
        paths.append(model.predict(current, num_threads=1))
    return np.sort(np.column_stack(paths), axis=1)


def compare_predictions(library, features):
    days = pd.DatetimeIndex(features.index.get_level_values("date").unique())
    results = []
    for day in library.index.intersection(days):
        eligible = earlier_dates(day, library.index.intersection(days))
        if len(eligible) < MIN_TRAINING_DAYS:
            continue
        current = features.loc[day].reindex(RECOVERY_QUARTERS)
        earlier = features.reindex(pd.MultiIndex.from_product([eligible, RECOVERY_QUARTERS], names=features.index.names))
        decay = np.exp(-(day - eligible).days.to_numpy() / DECAY_DAYS)
        weights = decay / decay.sum()
        for side in SETTLEMENT:
            observed = library[side].loc[day].to_numpy()
            targets = library[side].loc[eligible].to_numpy()
            benchmarks = weighted_quantiles(targets, weights)
            for case, columns in ((HISTORICAL, ()), (MARKET, earlier.columns.difference(SYSTEM_FORECASTS)), (SYSTEM, earlier.columns)):
                estimates = benchmarks if case == HISTORICAL else fit_paths(earlier[columns], current[columns], targets.ravel(),
                                                                           np.repeat(decay, len(RECOVERY_QUARTERS)))
                for period, true, (low, center, high) in zip(RECOVERY_QUARTERS, observed, estimates, strict=True):
                    results.append({"date": day.date().isoformat(), "quarter": int(period), "side": side, "forecast": case,
                                    "latest_label": eligible[-1].date().isoformat(), "training_days": len(eligible),
                                    "spread_eur_mwh": float(true), "p10": low, "p50": center, "p90": high})
    return pd.DataFrame(results)


def calibrate(raw):
    developed = raw.loc[raw["date"].between(*DEVELOPMENT)].copy()
    calibrated = developed.assign(calibration_days=0, latest_calibration_label="")
    for _, old in raw.groupby(["forecast", "side", "quarter"], sort=False):
        dates = pd.to_datetime(old["date"])
        errors = old["spread_eur_mwh"].to_numpy()[:, None] - old[QUANTILE_COLUMNS].to_numpy()
        for i in old.index.intersection(calibrated.index):
            day = pd.Timestamp(calibrated.at[i, "date"])
            age = (day - dates).dt.days
            ready = age.between(PUBLICATION_BUFFER_DAYS, CALIBRATION_DAYS).to_numpy()
            if ready.sum() < MIN_CALIBRATION_DAYS:
                continue
            importance = np.exp(-age[ready].to_numpy() / DECAY_DAYS)
            offset = weighted_quantiles(errors[ready], importance).diagonal()
            calibrated.loc[i, QUANTILE_COLUMNS] = np.sort(old.loc[i, QUANTILE_COLUMNS].to_numpy(dtype=float) + offset)
            calibrated.at[i, "calibration_days"] = int(ready.sum())
            calibrated.at[i, "latest_calibration_label"] = dates[ready].max().date().isoformat()
    calibrated["forecast"] += "_calibrated"
    scores = pd.concat([developed.assign(calibration_days=0, latest_calibration_label=""), calibrated], ignore_index=True)
    observed = scores["spread_eur_mwh"].to_numpy()
    error = observed[:, None] - scores[QUANTILE_COLUMNS].to_numpy()
    levels = np.asarray(LEVELS)
    loss = np.maximum(levels * error, (levels - 1.) * error)
    return scores.assign(median_absolute_error=np.abs(error[:, 1]), mean_quantile_loss=loss.mean(axis=1),
                         in_80_percent_band=(error[:, 0] >= 0.) & (error[:, 2] <= 0.))


def run(args):
    inputs, hashes = read_market_inputs(**{name: getattr(args, name) for name in MARKET_INPUT_DEFAULTS})
    library, features = input_frames(inputs)
    forecasts = compare_predictions(library, features)
    scores = calibrate(forecasts)
    if scores.empty:
        raise ValueError("No matched March–April forecasts were available")
    measures = ["median_absolute_error", "mean_quantile_loss", "in_80_percent_band"]
    totals = scores.groupby("forecast")[measures].mean()
    last = scores.loc[scores["quarter"].eq(RECOVERY_QUARTERS[-1])].groupby("forecast")[measures].mean()
    write_json(args.output / "summary.json", {"dates": list(DEVELOPMENT), "days": int(scores["date"].nunique()),
               "publication_buffer_days": PUBLICATION_BUFFER_DAYS, "minimum_training_days": MIN_TRAINING_DAYS,
               "minimum_calibration_days": MIN_CALIBRATION_DAYS, "calibration_lookback_days": CALIBRATION_DAYS,
               "model": MODEL, "rounds": ROUNDS, "quantiles": LEVELS, "market_inputs_sha256": hashes,
               "all_recovery_quarters": totals.to_dict(orient="index"), "last_quarter": last.to_dict(orient="index")})
    atomic_write(args.output / "forecasts.csv", scores.to_csv(index=False).encode())
    print(totals.round(3).to_string())
    print(last.round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
