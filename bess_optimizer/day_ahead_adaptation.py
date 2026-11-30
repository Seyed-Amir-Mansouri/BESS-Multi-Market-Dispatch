"""Adapt day-ahead price scenarios using forecast errors published before each gate."""

import numpy as np
import pandas as pd

from .market import Market

LOOKBACK_DAYS = 45
MINIMUM_DAYS = 10
DECAY_DAYS = 14.
CONTEXT_COLUMNS = ["net_demand", "wind_d1", "solar_d1"]


def published_error_history(history, median):
    errors = history.assign(error=history["price_eur_mwh"] - median).pivot_table(index="date", columns="quarter", values="error")
    errors = errors.reindex(columns=range(96)).dropna()
    errors = errors.sub(errors.median(axis=1), axis=0).clip(-100., 100.)
    issued = history.groupby("date")["known_at"].max()
    profile = history.assign(block=history["quarter"] // 16).groupby(["date", "block"])[CONTEXT_COLUMNS].mean().unstack()
    return errors, issued, profile.reindex(columns=pd.MultiIndex.from_product([CONTEXT_COLUMNS, range(6)]))


def available_error_days(day, error, issued):
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
    return error.index[(error.index < day) & (error.index >= day - pd.Timedelta(days=LOOKBACK_DAYS))
                       & issued.reindex(error.index).lt(gate)]


def adapt_paths(day, quarters, median, base, history):
    error, issued, profile = history
    available = available_error_days(day, error, issued)
    audit = {"date": day.strftime("%Y-%m-%d"), "available_days": len(available),
             "latest_issue_utc": issued.loc[available].max().isoformat() if len(available) else None}
    if len(available) < MINIMUM_DAYS:
        return base, base, audit
    residuals = error.loc[available].to_numpy()
    age = (day - available).days.to_numpy()
    recency_weights = np.exp(-age / DECAY_DAYS)
    correction = np.average(residuals, weights=recency_weights, axis=0)
    rolling = base + .5 * correction[quarters]
    preceding = profile.loc[available].to_numpy()
    current = profile.loc[day].to_numpy()
    valid = np.isfinite(preceding).all(axis=0) & np.isfinite(current)
    if not valid.any():
        return rolling, rolling, audit
    lo, hi = np.quantile(preceding[:, valid], [.15, .85], axis=0)
    spread = np.maximum(hi - lo, 250.)
    distance = np.mean(np.square((preceding[:, valid] - current[valid]) / spread), axis=1)
    weights = np.exp(-.5 * (distance - distance.min())) * recency_weights
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
    selected = rng.choice(len(available), len(base), replace=True, p=weights / weights.sum())
    conditional = .5 * base + .5 * (median + residuals[selected][:, quarters])
    return rolling, conditional, audit
