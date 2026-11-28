"""Build correlated forecasts for day-ahead and intraday auctions before day-ahead closes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .auction_history import confirmed_issues, gate_times, intraday_fit_history
from .auction_stack import AUCTIONS
from .auction_tree import PLANNING_PATHS, AuctionPaths
from .day_ahead_study import confirmed_prices, fit_published_forecast
from .forecast import feature_frame, fit_forecast
from .ida1 import recovery_inputs, spread_frame
from .market import Market


@dataclass(frozen=True)
class DayAheadHorizon:
    timeline: pd.DatetimeIndex
    prices: np.ndarray
    auctions: tuple[AuctionPaths, ...]
    late_price: float
    recovery_premiums: np.ndarray


def pre_day_ahead_auction(inputs, market, archive, settings):
    frame = spread_frame(*inputs, market, as_of=Market.DAY_AHEAD).join(archive, on="delivery_utc", validate="one_to_one")
    first_quarter = 48 if market == Market.IDA3 else 0
    frame = frame.loc[frame["quarter"].ge(first_quarter)].copy()
    issued = confirmed_issues(frame["volume_report_issued_at"], gate_times(frame["date"], Market.DAY_AHEAD))
    frame["da_known"] = issued.notna() & frame["da_status"].eq("cleared")
    frame["ida_issued_at"] = pd.concat([issued, frame["ida_published_at"]], axis=1).max(axis=1).where(
        issued.notna() & frame["ida_published_at"].notna(),
    )
    train, calibration, evidence = intraday_fit_history(frame, market, Market.DAY_AHEAD,
                                                       settings["train_end"], settings["calibration_end"])
    forecast = fit_forecast(train, calibration, use_gas=False, rolling=False, scenario_quarters=range(first_quarter, 96),
                            extra_features=("ida_spread_lag_1d", "ida_spread_lag_7d"))
    test = frame.loc[frame["date"].between(settings["test_start"], settings["test_end"])].reset_index(drop=True)
    quantiles = forecast.predict(test, calibration)
    volumes = calibration.groupby("quarter")[["ida_sell_volume", "ida_buy_volume"]].median().clip(lower=0)
    return frame, test, quantiles, forecast, volumes, evidence


def forecast_horizon(inputs, archive, settings, battery, assumptions):
    history = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    one_day = pd.Timedelta(days=1)
    forecast, calibration, audit = fit_published_forecast(history, pd.Timestamp(settings["train_end"]) + one_day,
                                                          pd.Timestamp(settings["calibration_end"]) + one_day)
    test = history.loc[history["date"].between(settings["test_start"], settings["test_end"])].reset_index(drop=True)
    day_ahead = forecast.predict(test, calibration)
    available = {market: pre_day_ahead_auction(inputs, market, archive, settings) for market in AUCTIONS}
    dates = forecast.residual_dates
    for _, _, _, model, _, _ in available.values():
        dates = dates.intersection(model.residual_dates)
    if len(dates) < PLANNING_PATHS:
        raise ValueError("Too few shared calibration days for the day-ahead and intraday price scenarios")
    evidence = {"day_ahead_history": audit, "joint_calibration_days": len(dates),
                "intraday_history": {market.value: stage[-1] for market, stage in available.items()}}
    by_market = {market: stage[1].groupby("date").indices for market, stage in available.items()}
    horizons = {}
    for day, rows in test.groupby("date", sort=True):
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
            raise ValueError(f"{day:%Y-%m-%d}: day-ahead forecasts must cover the full delivery day")
        rng = np.random.default_rng(int(day.strftime("%Y%m%d")))
        sampled = dates[rng.choice(len(dates), PLANNING_PATHS, replace=False)]
        quantiles = day_ahead[rows.index]
        prices = forecast.scenarios_from_indices(quantiles, rows["quarter"].to_numpy(), forecast.residual_dates.get_indexer(sampled))
        auctions = []
        for market, (frame, target, estimates, model, volumes, _) in available.items():
            indices = by_market[market][day]
            products = target.iloc[indices]
            positions = timeline.get_indexer(products["delivery_utc"])
            if (positions < 0).any():
                raise ValueError(f"{market} forecast products do not align with the day-ahead timeline")
            spread = model.scenarios_from_indices(estimates[indices], products["quarter"].to_numpy(),
                                                  model.residual_dates.get_indexer(sampled))
            projected = np.zeros_like(prices)
            projected[:, positions] = prices[:, positions] + spread
            median = np.zeros(len(rows))
            median[positions] = quantiles[positions, 4] + estimates[indices, 4]
            size = volumes.reindex(products["quarter"]).fillna(0).to_numpy() * assumptions.opposing_volume_share
            caps = np.zeros((len(rows), 2))
            caps[positions] = np.floor(np.minimum(size, [battery.import_mw, battery.export_mw]) * 10 + 1e-7) / 40
            auctions.append(AuctionPaths(projected, median, caps[:, 0], caps[:, 1], market))
        recovery_history = available[Market.IDA3][0]
        _, premiums = recovery_inputs(recovery_history, day, Market.DAY_AHEAD.auction_gate(day.date()), rows["quarter"])
        horizons[day] = DayAheadHorizon(timeline, prices, tuple(auctions), float(np.abs(quantiles[-4:, 4]).mean()), premiums)
    return horizons, evidence
