"""Learn the value of same-delivery offsets across IDA2 and IDA3."""

from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_stack import prepare_auction_forecast
from bess_optimizer.ida1 import auction_quote_limits, price_fill_fraction
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths


PAIR_PRIORITY_RULES = ("pair_priority", "pair_priority_with_fill_risk")
CONTEXT = ("quarter", "weekday", "da_price", "da_vs_daily_mean", "ida1_known_spread",
           "ida_spread_lag_1d", "ida_spread_lag_7d", "net_demand", "wind_d1", "solar_d1")


def published_joint_targets(now, later, now_quotes, later_quotes, auction):
    if auction.opposing_volume_share <= 0.:
        return np.zeros((len(now), 2))
    p2, p3 = now["ida_price"].to_numpy(), later["ida_price"].to_numpy()
    b2, s2 = auction_quote_limits(now_quotes, auction)
    b3, s3 = auction_quote_limits(later_quotes, auction)
    marginal = auction.marginal_fill
    buy_now = price_fill_fraction(b2 - p2, marginal)
    sell_now = price_fill_fraction(p2 - s2, marginal)
    buy_later = price_fill_fraction(b3 - p3, marginal)
    sell_later = price_fill_fraction(p3 - s3, marginal)
    minimum_mw = .1 / auction.opposing_volume_share
    buy_now *= now["ida_sell_volume"].ge(minimum_mw).to_numpy()
    sell_now *= now["ida_buy_volume"].ge(minimum_mw).to_numpy()
    buy_later *= later["ida_sell_volume"].ge(minimum_mw).to_numpy()
    sell_later *= later["ida_buy_volume"].ge(minimum_mw).to_numpy()
    spread = np.clip(p3 - p2, -40., 40.)
    fee = 2. * auction.fee_eur_mwh
    return np.column_stack((buy_now * sell_later * (spread - fee), sell_now * buy_later * (-spread - fee)))


def stage_table(forecast):
    _, test, estimates, _, _ = forecast
    table = test.set_index("delivery_utc")
    quantiles = pd.DataFrame(estimates, index=table.index)
    return table, quantiles


def training_material(study):
    root = Market.IDA2
    auctions = study.market_inputs[0]
    native = auctions.loc[auctions["market"].eq(Market.DAY_AHEAD) & auctions["duration_minutes"].eq(15), "delivery_date"]
    first = max(pd.Timestamp(native.min()), study.dates[0] - pd.Timedelta(days=170))
    settings = {**study.settings,
                "test_start": first.strftime("%Y-%m-%d"),
                "test_end": study.dates[-1].strftime("%Y-%m-%d")}
    source = (*study.market_inputs,)
    now_forecast = prepare_auction_forecast(*source, root, study.imbalance, settings)
    root_later = prepare_auction_forecast(*source, Market.IDA3, study.imbalance, settings, as_of=root)
    close_later = prepare_auction_forecast(*source, Market.IDA3, study.imbalance, settings)
    now, now_quotes = stage_table(now_forecast)
    estimate, estimate_quotes = stage_table(root_later)
    later, later_quotes = stage_table(close_later)
    index = now.index.intersection(estimate.index).intersection(later.index)
    now, estimate, later = now.loc[index], estimate.loc[index], later.loc[index]
    if "ida2_known_spread" in estimate or not now["gate"].equals(estimate["gate"]):
        raise ValueError("The live pairing features must come from the IDA2 gate")
    features = now[list(CONTEXT)].copy()
    for market, quantiles in (("current", now_quotes.loc[index]), ("forward", estimate_quotes.loc[index])):
        features[f"{market}_median_spread"] = quantiles[4] - now["da_price"]
        features[f"{market}_width"] = quantiles[6] - quantiles[2]
    features["forecast_pair_spread"] = features["forward_median_spread"] - features["current_median_spread"]
    valid = (now["duration_minutes"].eq(15) & now["ida_status"].eq("cleared") & later["ida_status"].eq("cleared")
             & now["ida_published_at"].lt(later["gate"]) & later["ida_published_at"].notna()
             & now["da_known"] & later["da_known"])
    observations = published_joint_targets(now, later, now_quotes.loc[index].to_numpy(), later_quotes.loc[index].to_numpy(), study.auction)
    return now, later["ida_published_at"], features, valid, observations


def paired_values(study):
    now, published, features, valid, observations = training_material(study)
    forecasts, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        gate = pd.Timestamp(Market.IDA2.auction_gate(first.date()))
        training = (valid & now["date"].lt(first) & now["date"].ge(first - pd.Timedelta(days=160)) & published.lt(gate)
                    & np.isfinite(observations).all(axis=1))
        count = now.loc[training, "date"].nunique()
        if count < 42:
            continue
        days = study.dates[study.dates.to_period("M") == first.to_period("M")]
        wanted = now["date"].isin(days) & now["da_known"]
        age = (first - now.loc[training, "date"]).dt.days.to_numpy()
        predictions = []
        for side in range(2):
            samples = lgb.Dataset(features.loc[training], label=observations[training, side], weight=np.exp(-age / 70.))
            regressor = lgb.train({"objective": "regression", "learning_rate": .05, "num_leaves": 12,
                                  "min_data_in_leaf": 80, "lambda_l2": 6., "num_threads": 2, "seed": 2026,
                                  "deterministic": True, "force_col_wise": True, "verbosity": -1},
                                 samples, num_boost_round=100)
            predictions.append(regressor.predict(features.loc[wanted], num_threads=2) if wanted.any() else np.empty(0))
        scored = pd.DataFrame(np.column_stack(predictions), index=features.index[wanted])
        for day in days:
            index = now.index[now["date"].eq(day)]
            forecasts[day] = scored.reindex(index).fillna(0.)
        audits.append({"month": first.strftime("%Y-%m"), "training_days": int(count), "gate_utc": gate.isoformat(),
                       "latest_target_issue_utc": published.loc[training].max().isoformat()})
    return forecasts, audits


def paired_hooks(policy, day, timeline, forecasts):
    score = forecasts.get(day)
    edge = np.zeros((len(timeline), 2)) if score is None else score.reindex(timeline).fillna(0.).to_numpy()
    priority = np.maximum(0., np.minimum(15., 3. * edge - .6))
    with_risk = policy == "pair_priority_with_fill_risk"

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        if market == Market.IDA2 and with_risk:
            median = estimates[:, 4]
            return median + .25 * (scenarios - median)
        return auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)

    def economics(market, inputs, risk):
        if market != Market.IDA2:
            return inputs, risk
        return replace(inputs, buy_value=inputs.buy_value + priority[:, 0] * inputs.buy_fill,
                       sell_value=inputs.sell_value + priority[:, 1] * inputs.sell_fill), risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}
