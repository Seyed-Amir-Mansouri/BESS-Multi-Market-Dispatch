"""Recalibrate IDA2 price and liquidity scenarios against earlier auction results."""

import numpy as np
import pandas as pd

from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.ida1 import AuctionScenarios
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths


CALIBRATION_RULES = ("recent_execution_prices", "recent_price_and_depth")
QUARTERS = np.arange(96)


def spread_profile(estimates, anchor, quarters):
    spread = estimates[:, 4] - anchor
    widths = estimates[:, 6] - estimates[:, 2]
    return np.array([values[quarters // 24 == block].mean()
                     for values in (spread, widths) for block in range(4)])


def forecast_width(estimates):
    return np.clip(estimates[:, 6] - estimates[:, 2], 8., 140.)


def calibration_history(study):
    first = study.dates[0] - pd.Timedelta(days=55)
    last = study.dates[-1]
    settings = {**study.settings, "test_start": first.strftime("%Y-%m-%d"), "test_end": last.strftime("%Y-%m-%d")}
    prepared = prepare_auction_forecast(*study.market_inputs, Market.IDA2, study.imbalance, settings)
    stages = make_auction_stages(prepared, 1)
    history = []
    for day, (rows, estimates, inputs) in stages.items():
        if inputs is None or not rows["ida_status"].eq("cleared").all() or rows["ida_published_at"].isna().any():
            continue
        quarter = rows["quarter"].to_numpy()
        if not np.array_equal(quarter, QUARTERS):
            continue
        actual = rows["ida_price"].to_numpy()
        depth = rows[["ida_sell_volume", "ida_buy_volume"]].to_numpy()
        if not (np.isfinite(actual).all() and np.isfinite(depth).all()):
            continue
        error = np.clip((actual - estimates[:, 4]) / forecast_width(estimates), -2.5, 2.5)
        ratio = np.clip(depth / np.maximum(inputs[0], 5.), 0., 4.)
        history.append((day, rows["ida_published_at"].max(), spread_profile(estimates, rows["da_price"].to_numpy(), quarter),
                        error, ratio))
    return history, prepared[-1]["published_history"]


def price_and_depth(day, gate, anchor, estimates, depth, quarter, past, count):
    earlier = [row for row in past if 1 <= (day - row[0]).days <= 55 and row[1] < gate]
    latest = max((row[1] for row in earlier), default=None)
    audit = {"days": len(earlier), "latest_issue_utc": latest.isoformat() if latest is not None else None}
    if len(earlier) < 12:
        return None, audit
    features = np.stack([row[2] for row in earlier])
    profile = spread_profile(estimates, anchor, quarter)
    scale = np.maximum(6., np.quantile(features, .85, axis=0) - np.quantile(features, .15, axis=0))
    distance = np.mean(((features - profile) / scale) ** 2, axis=1)
    age = np.array([(day - row[0]).days for row in earlier])
    score = -.45 * distance - age / 22.
    probability = np.exp(score - score.max())
    probability /= probability.sum()
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")) + 202)
    indices = rng.choice(len(earlier), size=count, p=probability)
    errors = np.stack([earlier[idx][3][quarter] for idx in indices])
    volume = np.stack([earlier[idx][4][quarter] for idx in indices])
    prices = estimates[:, 4] + errors * forecast_width(estimates)
    return AuctionScenarios(prices, depth * volume), audit


def calibration_hooks(policy, study, day, history, audit):
    rows = study.stages[Market.IDA2][day][0]
    quarter = rows["quarter"].to_numpy()
    gate = rows["gate"].iat[0]

    def paths(market, timeline, position, anchor, estimates, volume, issued):
        baseline = auction_paths(market, timeline, position, anchor, estimates, volume, issued)
        if market != Market.IDA2:
            return baseline
        calibrated, detail = price_and_depth(day, gate, anchor, estimates, volume, quarter, history, len(issued))
        audit.update(detail)
        if calibrated is None:
            return baseline
        return calibrated if policy == "recent_price_and_depth" else calibrated.prices

    return {"auction_scenario_policy": paths}
