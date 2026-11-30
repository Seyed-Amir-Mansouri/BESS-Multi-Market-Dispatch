"""Refresh IDA2 sizing forecasts using verified native-quarter history."""

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import intraday_fit_history
from bess_optimizer.auction_stack import prepare_auction_forecast
from bess_optimizer.forecast import FEATURES, fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths


RECENT_RULES = ("recent_planning_median", "recent_planning_paths")


def recent_ida2_forecasts(study):
    market = Market.IDA2
    settings = {**study.settings, "test_start": study.dates[0].strftime("%Y-%m-%d"), "test_end": study.dates[-1].strftime("%Y-%m-%d")}
    frame, test, _, original, _ = prepare_auction_forecast(*study.market_inputs, market, study.imbalance, settings)
    history = frame.loc[frame["duration_minutes"].eq(15)]
    extra = tuple(name for name in original.features if name not in FEATURES)
    forecasts, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        last_training = first - pd.Timedelta(days=36)
        last_calibration = first - pd.Timedelta(days=1)
        window = history.loc[history["date"].ge(first - pd.Timedelta(days=180))]
        train, calibration, audit = intraday_fit_history(window, market, market, last_training, last_calibration)
        audit["month"] = first.strftime("%Y-%m")
        audit["latest_target_issue_utc"] = calibration["ida_published_at"].max().isoformat() if not calibration.empty else None
        audits.append(audit)
        if audit["training"]["used_days"] < 45 or audit["calibration"]["used_days"] < 12:
            audit["fallback"] = True
            continue
        fitted = fit_forecast(train, calibration, use_gas=False, rolling=False, extra_features=extra)
        dates = study.dates[study.dates.to_period("M") == first.to_period("M")]
        wanted = test.loc[test["date"].isin(dates) & test["da_known"]].copy()
        if wanted.empty:
            continue
        estimates = fitted.predict(wanted, calibration) + wanted["da_price"].to_numpy()[:, None]
        for day, indices in wanted.groupby("date", sort=True).indices.items():
            rows = wanted.iloc[indices]
            quarters = rows["quarter"].to_numpy()
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            paths = fitted.scenarios(estimates[indices], quarters, study.settings["scenarios"], int(day.strftime("%Y%m%d")))
            forecasts[day] = timeline, estimates[indices, 4], paths
        print(f"{first:%Y-%m}: fit fresh IDA2 on {audit['training']['used_days']} published days", flush=True)
    return forecasts, audits


def recent_hooks(policy, study, day, forecasts):
    forecast = forecasts.get(day)
    original_rows = study.stages[Market.IDA2][day][0]
    if forecast is not None and not original_rows.index.equals(forecast[0]):
        raise ValueError(f"{day:%Y-%m-%d}: new IDA2 prices do not match the quote periods")

    def paths(market, timeline, position, anchor, estimates, volume, issued):
        baseline = auction_paths(market, timeline, position, anchor, estimates, volume, issued)
        if market != Market.IDA2 or forecast is None:
            return baseline
        old = estimates[:, 4]
        if policy == "recent_planning_median":
            return (old + .5 * (forecast[1] - old))[None, :]
        expected = old + .75 * (forecast[1] - old)
        return expected + .30 * (forecast[2] - forecast[1])

    return {"auction_scenario_policy": paths}
