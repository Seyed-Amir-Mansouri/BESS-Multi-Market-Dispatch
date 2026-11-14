"""Update auction quantiles using only confirmed earlier auction prices."""

import numpy as np
import pandas as pd

from .forecast import QUANTILES, quantile_offsets
from .market import Market

WINDOW_DAYS = 28
MINIMUM_DAYS = 10
RECENT_WEIGHT = 0.85
MINIMUM_WIDTH_EUR_MWH = 5.0


def rolling_quantiles(model, history, test, market, *, train_end):
    """Rescale recent forecast errors to the width predicted for each new period."""
    first = test["date"].min() - pd.Timedelta(days=WINDOW_DAYS)
    earlier = history.loc[history["date"].ge(first) & history["date"].lt(test["date"].max())
                          & history["date"].gt(pd.Timestamp(train_end)) & history["da_known"]
                          & history["ida_status"].eq("cleared")].copy()
    issued = pd.to_datetime(earlier["ida_issued_at"], utc=True, format="mixed")
    auction_gates = pd.to_datetime(earlier["date"].map(lambda day: market.intraday_gate(day.date())), utc=True)
    earlier = earlier.loc[issued.ge(auction_gates) & np.isfinite(earlier["price_eur_mwh"])].copy()
    earlier["issued"] = issued.loc[earlier.index]

    # Confirm that each retained date has the right products, including on clock changes.
    complete = []
    for day, periods in earlier.groupby("date", sort=False):
        expected = pd.DatetimeIndex(market.eligible_periods(day.date()).values())
        if len(periods) == len(expected) and expected.equals(pd.DatetimeIndex(periods["delivery_utc"]).sort_values()):
            complete.append(day)
    earlier = earlier.loc[earlier["date"].isin(complete)].sort_values("delivery_utc")
    fixed = np.sort(model.raw_quantiles(test) + model.offsets, axis=1)
    if earlier.empty:
        return fixed, {"updated_days": 0, "fallback_days": test["date"].nunique()}
    prior = np.sort(model.raw_quantiles(earlier) + model.offsets, axis=1)
    base_width = np.maximum(prior[:, 6] - prior[:, 2], MINIMUM_WIDTH_EUR_MWH)
    errors = (earlier["price_eur_mwh"].to_numpy()[:, None] - prior) / base_width[:, None]
    last_publication = earlier["issued"].groupby(earlier["date"]).transform("max")
    width = np.maximum(fixed[:, 6] - fixed[:, 2], MINIMUM_WIDTH_EUR_MWH)
    result = fixed.copy()
    updated = 0
    for day, indices in test.groupby("date", sort=True).indices.items():
        gates = test["gate"].iloc[indices]
        if gates.isna().any() or gates.nunique() != 1:
            raise ValueError("Each forecast delivery day needs a single known auction gate")
        gate = gates.iat[0]
        known = (earlier["date"].lt(day) & earlier["date"].ge(day - pd.Timedelta(days=WINDOW_DAYS))
                 & last_publication.lt(gate))
        if earlier.loc[known, "date"].nunique() < MINIMUM_DAYS:
            continue
        correction = quantile_offsets(errors[known])
        result[indices] = np.sort(fixed[indices] + RECENT_WEIGHT * width[indices, None] * correction, axis=1)
        updated += 1
    return result, {"updated_days": updated, "fallback_days": test["date"].nunique() - updated}
