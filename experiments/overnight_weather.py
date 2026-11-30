"""Forecast early second-day prices using weather available at the first day-ahead gate."""

from datetime import timedelta

import lightgbm as lgb
import pandas as pd

from bess_optimizer.auction_history import confirmed_prices
from bess_optimizer.forecast import feature_frame, verified_day_ahead_lags
from bess_optimizer.fundamental_history import saved_archive
from bess_optimizer.market import Market
from bess_optimizer.weather import DEFAULT_LAG_MINUTES, MODEL, WEATHER_COLUMNS, decision_time, fetch_run, run_for_cutoff


LAGS = (2, 7, 14)
FEATURES = ("quarter", "weekday", "year_sin", "year_cos", "previous_week_mean", *(f"lag_{lag}d" for lag in LAGS), *WEATHER_COLUMNS)
TRAINING_DAYS = 150
MINIMUM_DAYS = 40


def archived_mornings(cache, decisions):
    tables = []
    for day in decisions:
        cutoff = decision_time(Market.DAY_AHEAD, day.date())
        run = run_for_cutoff(cutoff, DEFAULT_LAG_MINUTES)
        path = cache / f"{MODEL}_{run:%Y%m%dT%H}_spain.json"
        if not path.is_file():
            continue
        _, weather = fetch_run(run, cache)
        delivery = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date() + timedelta(days=1))).floor("h").unique()
        weather = weather.reindex(delivery).dropna()
        if not weather.empty:
            tables.append(weather.assign(weather_run_utc=run, weather_eligible_utc=run + timedelta(minutes=DEFAULT_LAG_MINUTES)))
    if not tables:
        raise ValueError("The cached forecast runs contain no second-day delivery hours")
    return pd.concat(tables).rename_axis("delivery_hour_utc")


def fit_weather(dataset):
    return lgb.train({"objective": "quantile", "alpha": .5, "verbosity": -1, "learning_rate": .045,
                      "num_leaves": 12, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                      "deterministic": True, "force_col_wise": True},
                     lgb.Dataset(dataset[list(FEATURES)], label=dataset["shape_eur_mwh"]), num_boost_round=160)


def eligible_training(rows, first):
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(first.date()))
    return rows.loc[rows["date"].between(first - pd.Timedelta(days=TRAINING_DAYS), first - pd.Timedelta(days=1))
                    & rows["known_at"].lt(gate)]


def second_day_price_shapes(study, cache):
    history = feature_frame(*study.market_inputs, as_of=Market.DAY_AHEAD, fundamental_archive=saved_archive(study.settings))
    history = history.assign(**verified_day_ahead_lags(history, Market.DAY_AHEAD, lead_days=1, lag_days=LAGS),
                             known_at=confirmed_prices(history))
    history["shape_eur_mwh"] = history["price_eur_mwh"] - history.groupby("date")["price_eur_mwh"].transform("median")
    first_month = study.dates[0].to_period("M").start_time
    days = pd.date_range(first_month - pd.Timedelta(days=TRAINING_DAYS + 1), study.dates[-1] - pd.Timedelta(days=1))
    weather = archived_mornings(cache, days)
    history["delivery_hour_utc"] = history["delivery_utc"].dt.floor("h")
    rows = history.loc[history["duration_minutes"].eq(15)].join(weather, on="delivery_hour_utc", how="inner", validate="many_to_one")
    cutoffs = rows["date"].map(lambda day: decision_time(Market.DAY_AHEAD, day.date() - timedelta(days=1)))
    if not rows["weather_eligible_utc"].lt(cutoffs).all():
        raise ValueError("A second-day weather run became available after the first forecast cutoff")
    predictions, audit = {}, []
    for month in study.dates.to_period("M").unique():
        first = month.start_time
        train = eligible_training(rows, first)
        training_days = train["date"].nunique()
        if training_days < MINIMUM_DAYS:
            raise ValueError(f"{month}: insufficient published prices for second-day weather calibration")
        model = fit_weather(train)
        candidates = study.dates[(study.dates.to_period("M") == month) & (study.dates < study.dates[-1])]
        held = rows.loc[rows["date"].isin(candidates + pd.Timedelta(days=1))].copy()
        if not held.empty:
            held["shape"] = model.predict(held[list(FEATURES)], num_threads=2)
        used = []
        for delivery, sample in held.groupby("date"):
            day = delivery - pd.Timedelta(days=1)
            predictions[day] = sample.set_index("delivery_utc")["shape"]
            used.append({"date": day.strftime("%Y-%m-%d"), "hours": int(sample["delivery_hour_utc"].nunique()),
                         "weather_eligible_utc": sample["weather_eligible_utc"].max().isoformat()})
        audit.append({"month": str(month), "training_days": training_days,
                      "latest_training_issue_utc": train["known_at"].max().isoformat(), "weather_days": used})
    return predictions, audit
