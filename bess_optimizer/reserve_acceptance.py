"""Estimate aFRR awards by replaying offers against earlier public auction books."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .afrr_public import read_curves, verify_curves, whole_capacity_award
from .auction_history import report_times
from .forecast import QUANTILES
from .market import MADRID

CURVE_LOOKBACK_DAYS = 45
CURVE_DELAY_DAYS = 3
MIN_BOOKS = 7
BID_QUANTILES = (.1, .25, .5, .75)


@dataclass(frozen=True)
class Book:
    prices: np.ndarray
    cumulative_mw: np.ndarray
    target_mw: float
    clearing_price: float

    def offers(self, anchor, quote, sizes):
        """Clear one candidate quote at every available size against a rescaled book."""
        prices = np.round(self.prices * (anchor / self.clearing_price), 2)
        left, right = np.searchsorted(prices, quote, side="left"), np.searchsorted(prices, quote, side="right")
        below, through_quote = self.cumulative_mw[[left, right]]
        tied = through_quote - below
        available = np.clip((self.target_mw - below) / (tied + sizes), 0., 1.)
        filled = whole_capacity_award(sizes * available)
        if self.target_mw <= below + 1e-7:
            before = np.searchsorted(self.cumulative_mw[1:], self.target_mw - 1e-7)
            prices_paid = np.full(len(sizes), prices[before])
        else:
            at_quote = self.target_mw <= through_quote + sizes + 1e-7
            past_quote = np.searchsorted(self.cumulative_mw[1:], self.target_mw - sizes - 1e-7)
            prices_paid = np.where(at_quote, quote, prices[past_quote])
        return filled, filled * prices_paid


@dataclass(frozen=True)
class Offer:
    mw: int
    quote_eur_mw: float
    expected_award_mw: float
    expected_capacity_eur: float


def bid_quote_choices(quantiles):
    indices = np.searchsorted(QUANTILES, BID_QUANTILES)
    return np.unique(np.round(np.maximum(0., quantiles[indices]), 2))[::-1]


def read_capacity_books(paths, market):
    data = pd.concat([read_curves(path) for path in paths], ignore_index=True)
    if data["date"].nunique() != len(paths):
        raise ValueError("Select one reserve offer curve revision per history date")
    indicators = pd.read_csv(market)
    indicators["delivery_utc"] = report_times(indicators["delivery_utc"])
    if not indicators["delivery_utc"].is_unique or indicators["delivery_utc"].isna().any():
        raise ValueError("Historical reserve indicators need unique, offset-aware delivery times")
    checked = verify_curves(data, indicators.set_index("delivery_utc")).set_index(["delivery_utc", "direction"])
    books = {}
    for (stamp, side), offers in data.groupby(["delivery_utc", "direction"], sort=False):
        row = checked.loc[stamp, side]
        if not row["matched"] or row["public_price_eur_mw"] <= 0 or row["public_award_mw"] <= 0:
            continue
        prices = np.round(offers["offer_eur_mw"].to_numpy(), 2)
        order = np.argsort(prices, kind="stable")
        volumes = offers["offered_mw"].to_numpy()[order]
        local = stamp.tz_convert(MADRID)
        key = local.hour * 4 + local.minute // 15, side
        daily = books.setdefault(local.date(), {})
        # On the clock-change day use the first instance of the repeated local quarter.
        daily.setdefault(key, Book(prices[order], np.r_[0., np.cumsum(volumes)],
                                   row["public_award_mw"], row["public_price_eur_mw"]))
    return books


def capacity_offers(books, delivery, prices, limits):
    """Build price and quantity alternatives using only books available before the gate."""
    local = delivery.tz_convert(MADRID)
    day = local[0].date()
    history = sorted((date, values) for date, values in books.items()
                     if CURVE_DELAY_DAYS <= (day - date).days <= CURVE_LOOKBACK_DAYS)
    if len(history) < MIN_BOOKS:
        return None
    menu = {}
    counts = []
    for t, stamp in enumerate(local):
        quarter = stamp.hour * 4 + stamp.minute // 15
        for side, name in enumerate(("up", "down")):
            earlier = [values[quarter, name] for _, values in history if (quarter, name) in values]
            if len(earlier) < MIN_BOOKS:
                return None
            counts.append(len(earlier))
            sizes = np.arange(1, int(limits[side]) + 1)
            quantiles = prices[t, side]
            quotes = bid_quote_choices(quantiles)
            ordered = sorted(earlier, key=lambda book: book.clearing_price)
            ranks = (np.arange(len(ordered)) + .5) / len(ordered)
            anchors = np.maximum(.01, np.interp(ranks, QUANTILES, quantiles))
            best_cash, best_fill, best_quotes = (np.zeros(len(sizes)) for _ in range(3))
            for quote in quotes:
                outcomes = [book.offers(anchor, quote, sizes) for book, anchor in zip(ordered, anchors, strict=True)]
                fills, payments = np.asarray(outcomes).mean(axis=0)
                better = payments > best_cash + 1e-8
                best_cash[better], best_fill[better], best_quotes[better] = payments[better], fills[better], quote
            # A larger offer with no additional expected cash only consumes physical headroom.
            smaller_cash = np.r_[0., np.maximum.accumulate(best_cash[:-1])] if len(sizes) else best_cash
            keep = best_cash > smaller_cash + 1e-8
            menu[t, side] = tuple(Offer(int(mw), float(quote), float(fill), float(cash))
                                  for mw, quote, fill, cash in zip(sizes[keep], best_quotes[keep], best_fill[keep],
                                                                  best_cash[keep], strict=True))
    return menu, {"first_book_date": history[0][0].isoformat(), "last_book_date": history[-1][0].isoformat(),
                  "min_books_per_product": min(counts), "max_books_per_product": max(counts)}
