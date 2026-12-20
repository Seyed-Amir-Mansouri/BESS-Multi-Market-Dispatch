"""Value downward aFRR capacity at day-ahead using older weekend prices."""

import numpy as np
import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.market import MADRID, Market
from experiments.afrr_annual_replay import FALLBACK_DELAY_DAYS, LOOKBACK_DAYS, MIN_OBSERVATIONS


WEEKEND_MEDIAN = "coordinated_weekend_downward_median"
WEEKEND_TAIL = "coordinated_weekend_downward_tail"
WEEKEND_POLICIES = (WEEKEND_MEDIAN, WEEKEND_TAIL)


def weekend_planning_forecasts(market, dates, baseline):
    """Keep the bid-stage forecast separate. Only downward day-ahead valuation changes."""
    target, fields = CAPACITY_PRICES[1], list(CAPACITY_QUANTILE_FIELDS[1])
    median_column = int(np.flatnonzero(QUANTILES == .5)[0])
    local = market.index.tz_convert(MADRID)
    days = local.tz_localize(None).normalize()
    history = market.loc[days.day_of_week >= 5, [target]].assign(
        date=days[days.day_of_week >= 5], quarter=(local.hour * 4 + local.minute // 15)[days.day_of_week >= 5],
    )
    daily = history.groupby(["date", "quarter"], sort=True)[target].median().reset_index()
    weekend = baseline.copy()
    tail = baseline.copy()
    applied_quarters = {}
    for day in dates:
        if day.day_of_week < 5:
            continue
        end = day - pd.Timedelta(days=FALLBACK_DELAY_DAYS)
        start = end - pd.Timedelta(days=LOOKBACK_DAYS - 1)
        groups = daily.loc[daily.date.between(start, end)].groupby("quarter")[target]
        selected = groups.quantile(QUANTILES).where(groups.count().ge(MIN_OBSERVATIONS), axis=0, level=0)
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        local_delivery = timeline.tz_convert(MADRID)
        quarters = local_delivery.hour * 4 + local_delivery.minute // 15
        contextual = selected.unstack().reindex(index=quarters, columns=QUANTILES).to_numpy()
        observed = np.isfinite(contextual).all(axis=1)
        blend = .5 * (contextual[observed] + baseline.loc[timeline[observed], fields].to_numpy())
        weekend.loc[timeline[observed], fields] = blend
        tail.loc[timeline[observed], fields[median_column]] = 2. * expected_capacity_payment(blend)
        applied_quarters[day.date().isoformat()] = int(observed.sum())
    return {WEEKEND_MEDIAN: weekend, WEEKEND_TAIL: tail}, applied_quarters
