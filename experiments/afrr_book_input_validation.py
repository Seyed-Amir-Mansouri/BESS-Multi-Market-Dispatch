"""Validate research offer books against published clearing in a single pass per workbook."""

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import merit_order, read_curves
from bess_optimizer.auction_history import report_times
from bess_optimizer.market import MADRID
from bess_optimizer.reserve_acceptance import Book


def read_validated_capacity_books(paths, market):
    indicators = pd.read_csv(market)
    timeline = report_times(indicators["delivery_utc"])
    if not timeline.is_unique or timeline.isna().any():
        raise ValueError("Historical reserve indicators need unique, offset-aware delivery times")
    settlements = {side: dict(zip(timeline, zip(indicators[f"afrr_reserve_{side}_mw"],
                                               indicators[f"afrr_reserve_{side}_price"], strict=True), strict=True))
                   for side in ("up", "down")}

    books, seen = {}, set()
    for path in paths:
        curve = read_curves(path)
        dates = curve.date.unique()
        if len(dates) != 1 or dates[0] in seen:
            raise ValueError("Select one reserve offer curve revision per history date")
        seen.add(dates[0])
        for (stamp, side), offers in curve.groupby(["delivery_utc", "direction"], sort=False):
            award, published = settlements[side].get(stamp, (np.nan, np.nan))
            if not np.isfinite([award, published]).all() or award < 0.:
                continue
            prices = np.round(offers.offer_eur_mw.to_numpy(), 2)
            volumes = offers.offered_mw.to_numpy()
            if award > volumes.sum() + 1e-7:
                continue
            _, calculated = merit_order(prices, volumes, award)
            if (award <= 0. or published <= 0. or abs(calculated - published) > .005
                    or offers.indicator.astype(str).str.strip().ne("").any()):
                continue
            order = np.argsort(prices, kind="stable")
            local = stamp.tz_convert(MADRID)
            quarter = local.hour * 4 + local.minute // 15
            daily = books.setdefault(local.date(), {})
            # Keep the first occurrence of a repeated local quarter, as in the original book loader.
            daily.setdefault((quarter, side), Book(prices[order], np.r_[0., np.cumsum(volumes[order])], award, published))
    return books
