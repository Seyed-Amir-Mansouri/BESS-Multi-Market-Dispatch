"""Fit, save and reuse the gate-timed forecasters used by owner backtests."""

import gzip
import hashlib
import json

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times, intraday_fit_history, published_history
from bess_optimizer.auction_stack import AUCTIONS, make_auction_stages, recalibrate_auction, score_auction_forecast
from bess_optimizer.day_ahead_horizon import FORWARD_FEATURES
from bess_optimizer.forecast import FEATURES, QUANTILES, Forecast, fit_forecast, verified_day_ahead_lags
from bess_optimizer.ida1 import SPREAD_FEATURES, spread_frame
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write

from .backtest_errors import BacktestError
from .backtest_inputs import ONE_DAY

BUNDLE_SCHEMA = 1
MANIFEST = "forecast.json"


def load_manifest(folder):
    data = json.loads((folder / MANIFEST).read_bytes())
    if data["schema"] != BUNDLE_SCHEMA or not data["models"]:
        raise BacktestError("The forecast version uses an incompatible format.",
                            "Create a new version from Forecasters, or fit from the dates selected for this backtest.")
    return data


class ModelBundle:
    """A completed manifest exposes only fully written, checksummed model files."""

    def __init__(self, folder, *, create=False):
        self.folder = folder
        self.manifest = None if create else load_manifest(folder)
        self.files = {} if create else self.manifest["models"]

    def obtain(self, name, train, calibration, columns, fit):
        if self.manifest is not None and name not in self.files:
            raise BacktestError(f"This version has no {name} forecaster.",
                                "Select a version that includes the requested markets, or fit for this backtest.")
        fingerprint = hashlib.sha256()
        for partition in (train, calibration):
            # Canonicalize numeric output across equivalent CSV snapshots and in-memory input.
            fingerprint.update(partition[columns].to_csv(index=False, float_format="%.12g", lineterminator="\n").encode())
        signature = fingerprint.hexdigest()
        if self.manifest is None:
            model = fit()
            payload = json.dumps({
                "boosters": [booster.model_to_string() for booster in model.models],
                "features": model.features, "offsets": model.offsets.tolist(), "rolling": model.rolling,
                "residual_paths": model.residual_paths.tolist(),
                "residual_dates": None if model.residual_dates is None else model.residual_dates.strftime("%Y-%m-%d").tolist(),
            }, allow_nan=False).encode()
            compressed = gzip.compress(payload, mtime=0)
            atomic_write(self.folder / f"{name}.json.gz", compressed)
            self.files[name] = {"fit_sha256": signature, "sha256": hashlib.sha256(compressed).hexdigest(),
                                "training_days": int(train.date.nunique()), "calibration_days": int(calibration.date.nunique()),
                                "training_from": str(train.date.min().date()), "training_through": str(train.date.max().date()),
                                "calibration_from": str(calibration.date.min().date()),
                                "calibration_through": str(calibration.date.max().date())}
            return model
        record = self.files[name]
        if signature != record["fit_sha256"]:
            raise BacktestError(f"The {name} training inputs differ from the saved version.",
                                "Use archives containing the same training and calibration inputs or choose Fit for these backtest dates.")
        saved = (self.folder / f"{name}.json.gz").read_bytes()
        if hashlib.sha256(saved).hexdigest() != record["sha256"]:
            raise BacktestError(f"The {name} model file does not match the saved version.",
                                "Select another model version or retrain in Forecasters.")
        item = json.loads(gzip.decompress(saved))
        return Forecast([lgb.Booster(model_str=value) for value in item["boosters"]], item["features"],
                        np.asarray(item["offsets"]), np.asarray(item["residual_paths"]).reshape(-1, 96), item["rolling"],
                        pd.DatetimeIndex(item["residual_dates"]) if item["residual_dates"] is not None else None)


def quantile_fit(name, train, calibration, *, bundle=None, extra=(), quarters=range(96), min_complete_days=10):
    def fit():
        return fit_forecast(train, calibration, use_gas=False, rolling=False, extra_features=tuple(extra),
                            scenario_quarters=quarters, min_complete_days=min_complete_days)

    if bundle is None:
        return fit()
    return bundle.obtain(name, train, calibration, ["date", "delivery_utc", "price_eur_mwh", *FEATURES, *extra], fit)


def forward_prices(history, train_end, calibration_end, *, timeline=None, bundle=None):
    frame = history.assign(**verified_day_ahead_lags(history, Market.DAY_AHEAD, lead_days=1))
    frame["anchor"] = frame["previous_week_mean"].fillna(0.)
    train, calibration, audit = published_history(frame, pd.Timestamp(train_end + ONE_DAY), pd.Timestamp(calibration_end + ONE_DAY))
    features = list(FORWARD_FEATURES)

    def fit():
        model = lgb.train({"objective": "quantile", "alpha": .5, "verbosity": -1, "learning_rate": .045,
                           "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                           "deterministic": True, "force_col_wise": True},
                          lgb.Dataset(train[features], label=train.price_eur_mwh - train.anchor), num_boost_round=220)
        error = calibration.price_eur_mwh - calibration.anchor - model.predict(calibration[features], num_threads=2)
        return Forecast([model], features, np.array([error.median()]), np.empty((0, 96)), False)

    if bundle is None:
        model = fit()
    else:
        model = bundle.obtain("Second day", train, calibration, ["date", "delivery_utc", "price_eur_mwh", "anchor", *features], fit)
    if timeline is None:
        return None, audit
    test = frame.set_index("delivery_utc").loc[timeline]
    return test.anchor.to_numpy() + model.models[0].predict(test[features], num_threads=2) + model.offsets[0], audit


def auction_fit_inputs(inputs, archive, market, train_end, calibration_end):
    auctions, esios, gas = inputs
    frame = spread_frame(auctions, esios, gas, market, as_of=market)
    frame = frame.join(archive, on="delivery_utc", validate="one_to_one")
    first_quarter = 48 if market == Market.IDA3 else 0
    frame = frame.loc[frame.quarter.ge(first_quarter)].reset_index(drop=True)
    extra = list(SPREAD_FEATURES)
    for earlier in AUCTIONS[:AUCTIONS.index(market)]:
        prices = auctions.loc[auctions.market.eq(earlier)].set_index("delivery_utc")
        snapshot = prices.reindex(frame.delivery_utc).reset_index(drop=True)
        issue = confirmed_issues(snapshot.volume_report_issued_at, gate_times(frame.date, earlier))
        field = f"{earlier.lower()}_known_spread"
        frame[field] = snapshot.price_eur_mwh.where(issue.lt(frame.gate) & snapshot.status.eq("cleared")) - frame.da_price
        extra.append(field)
    train, calibration, audit = intraday_fit_history(frame, market, market, str(train_end), str(calibration_end))
    return frame, train, calibration, audit, extra, range(first_quarter, 96)


def auction_model(inputs, archive, market, train_end, calibration_end, *, bundle=None, window=None):
    frame, train, calibration, audit, extra, quarters = auction_fit_inputs(inputs, archive, market, train_end, calibration_end)
    model = quantile_fit(market.value, train, calibration, bundle=bundle, extra=extra, quarters=quarters)
    if window is None:
        return audit
    start, end, scenarios = window
    test = frame.loc[frame.date.between(start.isoformat(), end.isoformat())].copy()
    if test.empty or not test.ida_status.isin(["cleared", "cancelled"]).all():
        raise ValueError(f"{market.value} has missing auction outcomes in the replay window")
    ready = test.da_known.to_numpy()
    quantiles = np.full((len(test), len(QUANTILES)), np.nan)
    if ready.any():
        quantiles[ready] = model.predict(test.loc[ready], calibration) + test.loc[ready, "da_price"].to_numpy()[:, None]
    metrics = {**score_auction_forecast(test, quantiles), "training_days": audit["training"]["used_days"],
               "calibration_days": audit["calibration"]["used_days"], "published_history": audit}
    prepared = recalibrate_auction((frame, test, quantiles, model, metrics), market, train_end)
    return make_auction_stages(prepared, scenarios), prepared[-1]
