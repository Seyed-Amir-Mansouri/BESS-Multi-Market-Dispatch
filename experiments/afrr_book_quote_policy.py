"""Translate earlier auction-book outcomes into capacity quotes for the two-day pilot."""

import numpy as np
import pandas as pd

from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.market import afrr_capacity_times
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers, read_capacity_books
from experiments.afrr_curve_receipts import books_before


def quote_from_books(books, timeline, prices, quote_size_mw):
    """Use a fixed offer size for pricing and leave deliverable MW to the reserve planner."""
    if not isinstance(quote_size_mw, int) or quote_size_mw < 1:
        raise ValueError("The reference size for an aFRR capacity quote must be a positive whole MW")
    original = prices.reindex(timeline)
    quantiles = np.stack([original[list(fields)].to_numpy(dtype=float) for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0.).any():
        raise ValueError("The reserve capacity price forecast must cover the whole delivery day")
    options = capacity_offers(books, timeline, quantiles, (quote_size_mw, quote_size_mw), search_book_prices=True)
    if options is None:
        return original, None
    menu, audit = options
    quotes = quantiles[:, :, 4].copy()
    for (period, side), bids in menu.items():
        if bids:
            quotes[period, side] = bids[-1].quote_eur_mw
    # Keep quote anchoring compatible with the frozen policy's median-based
    # weighting. The adjusted grid is a bid rule, not a new price forecast.
    trial = original.copy()
    for side, fields in enumerate(CAPACITY_QUANTILE_FIELDS):
        anchor = quotes[:, side, None]
        trial[list(fields[:4])] = np.minimum(quantiles[:, side, :4], anchor)
        trial[fields[4]] = quotes[:, side]
        trial[list(fields[5:])] = np.maximum(quantiles[:, side, 5:], anchor)
    changed = np.abs(quotes - quantiles[:, :, 4]) > 1e-8
    return trial, {**audit, "reference_quote_mw": quote_size_mw, "quotes_changed": int(changed.sum())}


def observed_books(archive, day, market):
    """Read only books whose original receipt precedes this capacity gate."""
    deadline, _ = afrr_capacity_times(day)
    first = day - pd.Timedelta(days=CURVE_LOOKBACK_DAYS)
    last = day - pd.Timedelta(days=CURVE_DELAY_DAYS)
    paths = books_before(archive, first, last, deadline)
    return read_capacity_books(list(paths.values()), market) if paths else {}
