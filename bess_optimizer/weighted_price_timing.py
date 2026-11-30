"""Fit a day-ahead price shape with more emphasis on feasible battery trades."""

import numpy as np
import pandas as pd

from .day_ahead_study import predict_shapes
from .dispatch import solve_dispatch
from .forecast import quantile_offsets
from .market import Market


TRADE_WEIGHT = 2.


def dispatch_weights(train, battery, costs, solver, *, charge_weight=TRADE_WEIGHT, discharge_weight=TRADE_WEIGHT):
    """Weight known training outcomes using only the day's feasible historical dispatch."""
    weights = np.empty(len(train))
    total_trade_periods = 0
    for day, indices in train.groupby("date", sort=False).indices.items():
        positions = indices[np.argsort(train["delivery_utc"].iloc[indices].to_numpy())]
        hours = Market.DAY_AHEAD.duration(day.date()).total_seconds() / 3600
        actual = train["price_eur_mwh"].iloc[positions].to_numpy()
        dispatch = solve_dispatch(actual, np.full(len(positions), hours), battery, costs, solver)
        charge = dispatch.imported_mwh / (battery.import_mw * hours)
        discharge = dispatch.exported_mwh / (battery.export_mw * hours)
        utilization = charge + discharge
        # Normalize each day's examples to keep high-throughput days from dominating the fit.
        base = 1 + charge_weight * np.clip(utilization, 0., 1.) + (discharge_weight - charge_weight) * np.clip(discharge, 0., 1.)
        weights[positions] = base / base.mean()
        total_trade_periods += np.count_nonzero(utilization > 1e-6)
    return weights, int(total_trade_periods)


def weighted_timing(fitted, battery, costs, solver):
    """Replace the shape model and preserve the incumbent daily price level."""
    calibration_size = len(fitted.calibration)
    actual = fitted.calibration["price_eur_mwh"].to_numpy()
    raw = fitted.forecast.raw_quantiles(fitted.combined)
    raw_offsets = quantile_offsets(actual[:, None] - raw[:calibration_size])
    raw_median = np.sort(raw + raw_offsets, axis=1)[:, 4]
    weights, active = dispatch_weights(fitted.train, battery, costs, solver)
    shape = predict_shapes(fitted.train, fitted.combined, raw_median, fitted.features, weights=weights)
    shifted = raw + (0.5 * (shape - raw_median))[:, None]
    calibrated = quantile_offsets(actual[:, None] - shifted[:calibration_size])
    candidate = np.sort(shifted[calibration_size:] + calibrated, axis=1)[:, 4]
    baseline = np.sort(fitted.shifted[calibration_size:] + fitted.forecast.offsets, axis=1)[:, 4]
    prices = match_daily_level(candidate, baseline, fitted.evaluation["date"])
    audit = {**fitted.audit, "training_periods": len(weights), "dispatch_weighted_periods": active,
             "full_power_extra_weight": TRADE_WEIGHT, "shape_blend": .5}
    return prices, audit


def match_daily_level(candidate, baseline, dates):
    difference = pd.DataFrame({"candidate": candidate, "baseline": baseline}).groupby(dates.to_numpy(), sort=False).transform("median")
    return candidate + (difference["baseline"] - difference["candidate"]).to_numpy()
