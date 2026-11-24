"""Learn which quarter-hours belong near the cheap and expensive ends of a day."""

import lightgbm as lgb
import numpy as np
import pandas as pd

RANK_TAIL_PERIODS = 16
RANK_LABELS = 10
TIMING_WEIGHT = 0.5
SCORE_PERIODS = 8


def rank_timing(train, evaluation, features):
    """Fit separate cheap and expensive rankers with one group per delivery day."""
    train = train.sort_values(["date", "delivery_utc"])
    days = train.groupby("date", sort=False)
    params = {"objective": "lambdarank", "lambdarank_truncation_level": RANK_TAIL_PERIODS,
              "label_gain": list(range(RANK_LABELS)), "verbosity": -1, "learning_rate": 0.045,
              "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
              "deterministic": True, "force_col_wise": True}
    groups = days.size().to_numpy()
    directions = []
    for ascending in (True, False):
        ranks = days["price_eur_mwh"].rank(ascending=ascending, pct=True)
        labels = np.ceil(ranks.to_numpy() * RANK_LABELS).astype(int) - 1
        training = lgb.Dataset(train[features], label=labels, group=groups)
        model = lgb.train(params, training, num_boost_round=220)
        scores = pd.Series(model.predict(evaluation[features], num_threads=2))
        directions.append(scores.groupby(evaluation["date"].to_numpy()).rank(pct=True).to_numpy())
    expensive, cheap = directions
    return (expensive + 1 - cheap) / 2


def apply_timing(median, dates, timing, *, weight=TIMING_WEIGHT):
    """Move a day's existing price values to intervals chosen by combined ranks."""
    prices = pd.Series(np.asarray(median))
    grouped = prices.groupby(np.asarray(dates), sort=False)
    fitted_ranks = grouped.rank(pct=True).to_numpy()
    scores = (1 - weight) * fitted_ranks + weight * timing
    result = np.empty(len(prices))
    for indices in grouped.indices.values():
        ordered = indices[np.argsort(scores[indices], kind="stable")]
        result[ordered] = np.sort(prices.iloc[indices].to_numpy())
    return result


def timing_scores(intervals, strategies):
    """Score realized prices at the forecast's best two charge and discharge hours."""
    selected = intervals.loc[intervals["strategy"].isin(strategies)]
    records = []
    for (window, strategy, _), day in selected.groupby(["window", "strategy", "date"], sort=False):
        actual = day["price_eur_mwh"].to_numpy()
        ordered = np.argsort(day["forecast_eur_mwh"].to_numpy(), kind="stable")
        k = SCORE_PERIODS
        records.append({"window": window, "strategy": strategy, "selected_buy_eur_mwh": actual[ordered[:k]].mean(),
                        "selected_sell_eur_mwh": actual[ordered[-k:]].mean()})
    daily = pd.DataFrame(records)
    daily["selected_spread_eur_mwh"] = daily["selected_sell_eur_mwh"] - daily["selected_buy_eur_mwh"]
    scores = daily.groupby(["window", "strategy"], sort=False).mean(numeric_only=True)
    return {window: group.droplevel("window").to_dict(orient="index") for window, group in scores.groupby(level="window")}
