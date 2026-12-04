"""Fit the registered aFRR capacity model and prepare causal live features."""

import hashlib
from io import BytesIO
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_history import report_times
from bess_optimizer.balancing import CAPACITY_GATE, CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, capacity_features, reserve_price_lags
from bess_optimizer.forecast import FEATURES, QUANTILES, Forecast, feature_frame, fit_forecast
from bess_optimizer.fundamental_history import FUNDAMENTALS, as_of_fundamentals
from bess_optimizer.market import Market


TRAIN_END = "2026-04-30"
CALIBRATION_END = "2026-06-30"
RECIPE = {"train_end": TRAIN_END, "calibration_end": CALIBRATION_END, "price_feature_cutoff": CAPACITY_GATE}
OLD_ROOT = Path("runs/_verification/full_year_inputs")
SIGNED = Path("runs/_verification/annual_market_availability/capacity_forecast/intervals.csv")
SIGNED_SHA256 = "808027b04d7e733c54b89cb17623c26615901674891ff74169f6e949b3708f34"
PRICE_HISTORY = Path("data/balancing.csv")
HISTORICAL = {"auctions": OLD_ROOT / "omie_combined.csv", "esios": OLD_ROOT / "esios_combined.csv",
              "gas": OLD_ROOT / "mibgas_combined.csv", "market": PRICE_HISTORY}
EXTRA_FEATURES = ("da_known_price", "ida1_known_spread", "reserve_price_3d", "reserve_price_7d")
QUOTE_FIELDS = tuple(field for side in CAPACITY_QUANTILE_FIELDS for field in side)


def sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def read_csv(path, **kwargs):
    payload = path.read_bytes()
    return pd.read_csv(BytesIO(payload), **kwargs), sha256(payload)


def delivery_times(data, column):
    stamps = report_times(data[column])
    if stamps.isna().any():
        raise ValueError(f"{column} requires offset-aware timestamps")
    return stamps


def with_capacity_history(frame, market, target):
    history = frame.join(market[[target]], on="delivery_utc", validate="one_to_one")
    return history.assign(**reserve_price_lags(history, target))


def train_models():
    """Rebuild the original fit and verify every saved historical prediction."""
    data, hashes = {}, {}
    for name, path in HISTORICAL.items():
        data[name], hashes[str(path)] = read_csv(path)
    saved, signature = read_csv(SIGNED)
    if signature != SIGNED_SHA256:
        raise ValueError("The archived capacity predictions differ from the signed historical study")
    hashes[str(SIGNED)] = signature
    market = data["market"].set_index(delivery_times(data["market"], "delivery_utc")).sort_index()
    baseline = feature_frame(data["auctions"], data["esios"], data["gas"], as_of=Market.DAY_AHEAD)
    frame = capacity_features(baseline, data["auctions"])
    expected = pd.DatetimeIndex(delivery_times(saved, "delivery_utc"))
    models, counts = {}, {}
    for name, fields in zip(CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, strict=True):
        history = with_capacity_history(frame, market, name)
        training = history.loc[history.date.le(TRAIN_END)].assign(price_eur_mwh=lambda rows: rows[name])
        calibrating = history.loc[history.date.gt(TRAIN_END) & history.date.le(CALIBRATION_END)].assign(
            price_eur_mwh=lambda rows: rows[name])
        model = fit_forecast(training, calibrating, use_gas=False, rolling=False, extra_features=EXTRA_FEATURES, min_complete_days=0)
        test = history.set_index("delivery_utc").loc[expected]
        predicted = model.predict(test, calibrating)
        if not np.allclose(predicted, saved[list(fields)].to_numpy(), atol=1e-8, rtol=0.):
            raise ValueError(f"{name} cannot reproduce the signed capacity predictions from the supplied history")
        models[name] = {"boosters": [booster.model_to_string() for booster in model.models],
                        "offsets": model.offsets.tolist()}
        counts[name] = {"training": int(training.price_eur_mwh.count()), "calibration": int(calibrating.price_eur_mwh.count())}
    return {"schema_version": 1, "kind": "frozen_capacity_model", **RECIPE, "sources": hashes, "fit_rows": counts,
            "reproduced_historical_intervals": len(expected), "directions": models}


def live_features(auctions, fundamentals, market, day, as_of):
    """Select features available strictly before the live decision snapshot."""
    auctions = auctions.copy()
    auctions["delivery_utc"] = delivery_times(auctions, "delivery_utc")
    if auctions.duplicated(["market", "delivery_utc"]).any():
        raise ValueError("Use one normalized auction report per market and interval")
    issued = report_times(auctions.volume_report_issued_at)
    auctions = auctions.loc[issued.lt(as_of)].copy()
    empty_fundamentals = pd.DataFrame(columns=["delivery_utc", *FUNDAMENTALS])
    empty_gas = pd.DataFrame(columns=["gas_delivery_date", "gas_eur_mwh"])
    base = feature_frame(auctions, empty_fundamentals, empty_gas, as_of=Market.DAY_AHEAD)
    frame = capacity_features(base, auctions)
    test = frame.loc[frame.date.eq(pd.Timestamp(day))].reset_index(drop=True)
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    if (not pd.DatetimeIndex(test.delivery_utc).equals(timeline) or not test.duration_minutes.eq(15).all()
            or not np.isfinite(test.da_known_price).all()):
        raise ValueError(f"{day}: a complete published quarter-hour day-ahead clearing is required")
    test = as_of_fundamentals(test, fundamentals, pd.Series(as_of, index=test.index))
    if not np.isfinite(test[FUNDAMENTALS]).all().all():
        raise ValueError(f"{day}: a complete set of pre-snapshot demand, wind and solar receipts is required")
    market = market.copy()
    market["delivery_utc"] = delivery_times(market, "delivery_utc")
    market["received_utc"] = delivery_times(market, "received_utc")
    market = market.loc[market.received_utc.lt(as_of) & market.delivery_utc.lt(as_of)]
    if market.duplicated(["delivery_utc", "received_utc"]).any():
        raise ValueError("Reserve price history has duplicate delivery and receipt pairs")
    market = market.sort_values("received_utc").drop_duplicates("delivery_utc", keep="last").set_index("delivery_utc")
    market = market[list(CAPACITY_PRICES)].apply(pd.to_numeric, errors="raise")
    if np.isinf(market.to_numpy()).any():
        raise ValueError("Reserve history contains invalid historical prices")
    return {name: with_capacity_history(frame, market, name).loc[lambda rows: rows.date.eq(pd.Timestamp(day))].assign(
        **{field: test[field].to_numpy() for field in (*FUNDAMENTALS, "net_demand")}) for name in CAPACITY_PRICES}


def restore_fits(model):
    fits = {}
    for name in CAPACITY_PRICES:
        spec = model["directions"][name]
        boosters = [lgb.Booster(model_str=source) for source in spec["boosters"]]
        fit = Forecast(boosters, [*FEATURES, *EXTRA_FEATURES], np.array(spec["offsets"]), np.empty((0, 96)), False)
        if len(boosters) != len(QUANTILES) or fit.offsets.shape != QUANTILES.shape:
            raise ValueError("The frozen capacity fit has an invalid quantile grid")
        fits[name] = fit
    return fits


def quotes(fits, features):
    reference = next(iter(features.values()))
    ledger = reference[["date", "delivery_utc"]].copy()
    coverage = {}
    for name, fields in zip(CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, strict=True):
        history = features[name]
        estimated = fits[name].predict(history, history.iloc[:0])
        if not np.isfinite(estimated).all():
            raise ValueError(f"{name} produced nonfinite capacity price estimates")
        ledger[list(fields)] = estimated
        coverage[name] = {field: int(history[field].count()) for field in EXTRA_FEATURES}
    return ledger, coverage
