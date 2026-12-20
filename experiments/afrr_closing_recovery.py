"""Estimate recovery settlement from older observations of the closing quarter."""

import numpy as np
import pandas as pd

from bess_optimizer.market import MADRID


def closing_recovery_prices(history, day, timeline, day_ahead, recovery_start, tail_fraction):
    """Use a closing-quarter median or the adverse mean on each settlement side."""
    if not np.isfinite(tail_fraction) or not 0 <= tail_fraction <= .5:
        raise ValueError("The closing recovery tail fraction must be between zero and one half")
    closing = timeline[-1].tz_convert(MADRID)
    quarter = closing.hour * 4 + closing.minute // 15
    previous = history.loc[history.date.between(day - pd.Timedelta(days=31), day - pd.Timedelta(days=3))
                           & history.quarter.eq(quarter)]
    spreads = previous[["imbalance_up", "imbalance_down"]].sub(previous.da_price, axis=0).to_numpy()
    spreads = spreads[np.isfinite(spreads).all(axis=1)]
    if len(spreads) < 10:
        return None
    if tail_fraction == 0:
        rate = np.median(spreads, axis=0)
    else:
        mass = np.clip(tail_fraction * len(spreads) - np.arange(len(spreads)), 0., 1.)
        ordered = np.sort(spreads, axis=0)
        rate = np.array([mass @ ordered[:, 0], mass @ ordered[::-1, 1]]) / mass.sum()
    return np.broadcast_to(np.asarray(day_ahead)[-1] + rate, (len(timeline) - recovery_start, 2))
