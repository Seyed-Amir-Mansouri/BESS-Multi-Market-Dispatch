"""Fit signed delivery prices from earlier market and weather information."""

import numpy as np
import pandas as pd

from experiments.ida2_recovery_risk import LOOKBACK_DAYS, RECOVERY_QUARTERS
from experiments.ida2_recovery_signal import CONTEXT, PUBLICATION_BUFFER_DAYS
from experiments.ida2_weather_recovery import WEATHER_SIGNALS


MARKET, WEATHER, CALIBRATED = POLICIES = ("ridge_market_prices", "ridge_weather_prices", "ridge_weather_with_price_errors")
UPDATED = "ridge_updated_weather_prices"
MIN_TRAINING_DAYS = 28
MIN_ERROR_DAYS = 14
RIDGE_WEIGHT = .25
TARGET_MAX_EUR_MWH = 150.
DECAY_DAYS = 55.
SETTINGS = {"lookback_days": LOOKBACK_DAYS, "minimum_training_days": MIN_TRAINING_DAYS, "minimum_error_days": MIN_ERROR_DAYS,
            "ridge_weight": RIDGE_WEIGHT, "target_cap_eur_mwh": TARGET_MAX_EUR_MWH, "recency_decay_days": DECAY_DAYS}


def earlier_dates(day, dates):
    return dates[(dates >= day - pd.Timedelta(days=LOOKBACK_DAYS))
                 & (dates <= day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS))]


def ridge_prices(samples, outputs, current, weights):
    center = weights @ samples
    dispersion = np.maximum(.2, np.sqrt(weights @ np.square(samples - center)))
    training = (samples - center) / dispersion
    target_center = weights @ outputs
    target = outputs - target_center
    penalty = RIDGE_WEIGHT * np.eye(samples.shape[1])
    coefficients = np.linalg.solve(training.T @ (weights[:, None] * training) + penalty, training.T @ (weights[:, None] * target))
    return target_center + ((current - center) / dispersion) @ coefficients


def forecasts(library, market, conditions, morning, afternoon=None):
    """Produce each day's fit and error paths with a publication cutoff for both steps."""
    market = market[CONTEXT].copy()
    market["ida1_confirmed"] = market["late_ida1_spread"].notna().astype(float)
    market = market.fillna(0.).join(conditions.add_prefix("history_"), how="inner")
    weather = market.join(morning[list(WEATHER_SIGNALS)], how="inner").sort_index()
    update = None if afternoon is None else market.join(afternoon[list(WEATHER_SIGNALS)], how="inner")
    available = library.index.intersection(weather.index).sort_values()
    market_width = len(market.columns)
    market_mat = weather.iloc[:, :market_width]
    resolved = library.clip(-TARGET_MAX_EUR_MWH, TARGET_MAX_EUR_MWH)
    predictions = {}
    for day in weather.index:
        eligible = earlier_dates(day, available)
        if len(eligible) < MIN_TRAINING_DAYS:
            continue
        affinity = np.exp(-(day - eligible).days.to_numpy() / DECAY_DAYS)
        weights = affinity / affinity.sum()
        outputs = resolved.loc[eligible].to_numpy()
        fit = {MARKET: ridge_prices(market_mat.loc[eligible].to_numpy(), outputs, market_mat.loc[day].to_numpy(), weights)}
        current = weather.loc[day].to_numpy()
        if update is None:
            fit[WEATHER] = ridge_prices(weather.loc[eligible].to_numpy(), outputs, current, weights)
        else:
            newer = update.loc[day].to_numpy() if day in update.index else current
            fit[WEATHER], fit[UPDATED] = ridge_prices(weather.loc[eligible].to_numpy(), outputs, np.vstack((current, newer)), weights)
        predictions[day] = fit, eligible[-1], len(eligible)
    if not predictions:
        return {}
    modeled = pd.DataFrame({day: row[0][WEATHER] for day, row in predictions.items()}, index=library.columns).T
    completed = modeled.index.intersection(library.index).sort_values()
    errors = library.loc[completed] - modeled.loc[completed]
    result = {}
    for day, (fit, last, training_days) in predictions.items():
        usable = earlier_dates(day, completed)
        price_paths = {name: (value[None, :], np.ones(1)) for name, value in fit.items()}
        price_paths[CALIBRATED] = price_paths[WEATHER]
        if len(usable) >= MIN_ERROR_DAYS:
            old = errors.loc[usable].to_numpy()
            recency = np.exp(-(day - usable).days.to_numpy() / DECAY_DAYS)
            chance = recency / recency.sum()
            centered = old - chance @ old
            price_paths[CALIBRATED] = fit[WEATHER] + centered, chance
        result[day] = price_paths, last, training_days, len(usable)
    return result


def prices_for_gate(row, anchor, quarters):
    paths, _, _, _ = row
    periods = np.asarray(quarters) - RECOVERY_QUARTERS[0]
    if (periods < 0).any() or (periods >= len(RECOVERY_QUARTERS)).any():
        raise ValueError("The recovery price forecast must cover each permitted delivery quarter")
    estimates = {}
    for policy, (signed, weights) in paths.items():
        shape = signed.reshape(len(signed), 2, len(RECOVERY_QUARTERS))[:, :, periods] + anchor
        estimates[policy] = shape[:, 0], shape[:, 1], weights
    return estimates
