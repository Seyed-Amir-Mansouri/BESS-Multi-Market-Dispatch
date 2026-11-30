"""Use earlier charge-protected hindsight decisions as bid-ranking examples."""

from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change


ORACLE_RULES = ("hindsight_priority", "hindsight_priority_with_fill_risk")
IDENTIFIERS = ("date", "delivery_utc", "published_at", "target_ida2_mwh")


def bid_context(study, day, timeline, position, battery):
    rows, quantiles, inputs = study.stages[Market.IDA2][day]
    if inputs is None:
        return pd.DataFrame()
    volume, premiums, _ = inputs
    locations = timeline.get_indexer(rows.index)
    if (locations < 0).any():
        raise ValueError("IDA2 learning features must match the delivery quarters")
    soc = battery.initial_soc_mwh + np.cumsum(charge_change(position, battery))
    fraction = battery.usable_mwh
    spread = quantiles[:, 4] - rows["da_price"].to_numpy()
    return pd.DataFrame({
        "delivery_utc": rows.index,
        "quarter": rows["quarter"].to_numpy(),
        "weekend": float(day.day_of_week >= 5),
        "committed_mwh": position[locations],
        "expected_soc": soc[locations] / fraction,
        "end_soc_error_mwh": soc[-1] - battery.target_soc_mwh,
        "target_soc_fraction": battery.target_soc_mwh / fraction,
        "spread": spread,
        "day_ahead_price": rows["da_price"].to_numpy(),
        "day_ahead_deviation": rows["da_vs_daily_mean"].to_numpy(),
        "width": quantiles[:, 6] - quantiles[:, 2],
        "ida1_known_spread": rows["ida1_known_spread"].to_numpy(),
        "previous_ida2_spread": rows["ida_spread_lag_1d"].to_numpy(),
        "week_ida2_spread": rows["ida_spread_lag_7d"].to_numpy(),
        "buy_depth": np.log1p(volume[:, 0]),
        "sell_depth": np.log1p(volume[:, 1]),
        "deficit_risk": float(premiums[0]),
        "surplus_risk": float(premiums[1]),
    })


def fitted_rankers(study, training_files):
    training = pd.concat([pd.read_csv(path, parse_dates=["date"]) for path in training_files], ignore_index=True)
    training["published_at"] = pd.to_datetime(training["published_at"], utc=True, format="mixed")
    if training.duplicated(["date", "delivery_utc"]).any():
        raise ValueError("Hindsight examples must be unique by delivery interval")
    features = [name for name in training if name not in IDENTIFIERS]
    models, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        gate = pd.Timestamp(Market.IDA2.auction_gate(first.date()))
        # The settlement archive is delivery-dated. Delay examples beyond the usual 3-day buffer.
        used = training.loc[training["published_at"].lt(gate) & training["date"].le(first - pd.Timedelta(days=5))]
        count = used["date"].nunique()
        if count < 30:
            continue
        models[first.to_period("M")] = []
        age = (first - used["date"]).dt.days.to_numpy()
        for side in (-1, 1):
            quantity = side * used["target_ida2_mwh"].to_numpy()
            label = (quantity > 0.).astype(float)
            weight = np.exp(-age / 75.) * (1. + np.clip(quantity, 0., 2.))
            samples = lgb.Dataset(used[features], label=label, weight=weight)
            model = lgb.train({"objective": "binary", "num_leaves": 9, "learning_rate": .05, "min_data_in_leaf": 100,
                               "lambda_l2": 14., "verbosity": -1, "num_threads": 2, "deterministic": True,
                               "force_col_wise": True, "seed": 2026}, samples, num_boost_round=80)
            models[first.to_period("M")].append((model, float(np.average(label, weights=weight))))
        audits.append({"month": first.strftime("%Y-%m"), "training_days": int(count), "gate_utc": gate.isoformat(),
                       "latest_target_issue_utc": used["published_at"].max().isoformat(),
                       "latest_target_date": used["date"].max().strftime("%Y-%m-%d")})
    return models, features, audits


def oracle_hooks(policy, study, day, battery, training):
    models, features, _ = training
    learned = models.get(day.to_period("M"))
    boost = None

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        nonlocal boost
        baseline = auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        if market != Market.IDA2 or learned is None:
            return baseline
        live = bid_context(study, day, timeline, position, battery)
        columns = live[features]
        estimates_of_value = []
        for model, prior in learned:
            probability = model.predict(columns, num_threads=2)
            estimates_of_value.append(np.clip(100. * (probability - max(.025, 1.25 * prior)), 0., 12.))
        locations = timeline.get_indexer(pd.DatetimeIndex(live["delivery_utc"]))
        boost = np.zeros((2, len(timeline)))
        boost[:, locations] = estimates_of_value
        if policy == "hindsight_priority_with_fill_risk":
            median = estimates[:, 4]
            return median + .25 * (scenarios - median)
        return baseline

    def economics(market, current, risk):
        if market != Market.IDA2 or boost is None:
            return current, risk
        return replace(current, buy_value=current.buy_value + boost[0] * current.buy_fill,
                       sell_value=current.sell_value + boost[1] * current.sell_fill), risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}
