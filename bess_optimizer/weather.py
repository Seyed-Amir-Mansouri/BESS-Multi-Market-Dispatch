"""Cache archived weather forecasts and select the runs available at auction cutoffs."""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time as clock, timedelta
from functools import partial
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from .fundamentals import fetch
from .market import MADRID, Market
from .omie import atomic_write

ARCHIVE = "https://single-runs-api.open-meteo.com/v1/forecast"
MODEL = "ecmwf_ifs"
VARIABLES = ("temperature_2m", "wind_speed_100m", "shortwave_radiation")
LOCATIONS = ((42.34, -3.70), (41.65, -0.88), (42.88, -8.54),
             (39.48, -6.37), (38.98, -3.93), (37.88, -4.78), (40.42, -3.70))
WEATHER_COLUMNS = ("weather_temperature_c", "weather_wind_m_s", "weather_solar_w_m2")
DEFAULT_LAG_MINUTES = 405
MARKETS = (Market.DAY_AHEAD, Market.IDA1)


def decision_time(market, delivery_day):
    if market == Market.DAY_AHEAD:
        return datetime.combine(delivery_day - timedelta(days=1), clock(11), MADRID)
    if market == Market.IDA1:
        return market.intraday_gate(delivery_day) - timedelta(minutes=5)
    raise ValueError(f"Weather cutoffs are not configured for {market}")


def run_for_cutoff(cutoff, lag_minutes):
    available = cutoff.astimezone(UTC) - timedelta(minutes=lag_minutes, microseconds=1)
    return available.replace(hour=available.hour // 6 * 6, minute=0, second=0, microsecond=0)


def snapshots(delivery_day, lag_minutes):
    return {market: run_for_cutoff(decision_time(market, delivery_day), lag_minutes)
            for market in MARKETS}


def fetch_run(run, cache):
    query = urlencode({"latitude": ",".join(str(lat) for lat, _ in LOCATIONS),
                       "longitude": ",".join(str(lon) for _, lon in LOCATIONS),
                       "hourly": ",".join(VARIABLES), "models": MODEL, "wind_speed_unit": "ms",
                       "timezone": "GMT", "forecast_hours": 54, "run": run.strftime("%Y-%m-%dT%H:%M")})
    path = cache / f"{MODEL}_{run:%Y%m%dT%H}_spain.json"
    was_cached = path.exists()
    payload = json.loads(fetch(f"{ARCHIVE}?{query}", path))
    if not was_cached:
        # Spread coordinate requests across the public API's per-minute quota.
        time.sleep(3)
    if not isinstance(payload, list) or len(payload) != len(LOCATIONS):
        raise ValueError(f"Unexpected weather response for {run}")
    hours = payload[0]["hourly"]["time"]
    if not hours or any(p["hourly"]["time"] != hours for p in payload):
        raise ValueError(f"Weather locations have inconsistent hours for {run}")
    index = pd.DatetimeIndex(pd.to_datetime(hours, utc=True))
    if index[0] != run or not index.equals(pd.date_range(run, periods=len(hours), freq="h")):
        raise ValueError(f"Weather output is not aligned to the requested run {run}")
    fields = np.column_stack([
        np.mean(np.array([p["hourly"][key] for p in payload], dtype=float), axis=0) for key in VARIABLES
    ])
    return run, pd.DataFrame(fields, index=index, columns=WEATHER_COLUMNS)


def download(start, end, cache, output, lag_minutes, workers):
    days = [stamp.date() for stamp in pd.date_range(start, end, freq="D")]
    selected = {day: snapshots(day, lag_minutes) for day in days}
    needed = sorted({run for group in selected.values() for run in group.values()})
    forecasts = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, (run, values) in enumerate(pool.map(partial(fetch_run, cache=cache), needed), start=1):
            forecasts[run] = values
            if index == len(needed) or index % 50 == 0:
                print(f"Read {index}/{len(needed)} archived weather runs", flush=True)
    output_days = []
    for day, group in selected.items():
        delivery_hours = pd.date_range(Market.DAY_AHEAD.periods(day)[0],
                                       Market.DAY_AHEAD.periods(day)[-1], freq="h")
        morning_run = group[Market.DAY_AHEAD]
        for market, run in group.items():
            part = forecasts[run].reindex(delivery_hours)
            if not delivery_hours.isin(forecasts[run].index).all():
                raise ValueError(f"Missing weather hours for {day} {market}")
            if part.isna().any().any():
                morning = forecasts[morning_run].reindex(delivery_hours)
                if market == Market.IDA1 and not morning.isna().any().any():
                    print(f"Incomplete {day} IDA1 archive run. Reusing the eligible morning forecast.", flush=True)
                    run, part = morning_run, morning
                else:
                    print(f"Missing weather values for {day} {market}. Leaving those inputs blank.", flush=True)
            output_days.append(part.assign(
                delivery_hour_utc=delivery_hours, market=market.value, run_utc=run,
                eligible_utc=run + timedelta(minutes=lag_minutes), cutoff_utc=decision_time(market, day),
            ))
    table = pd.concat(output_days, ignore_index=True)
    table["cutoff_utc"] = pd.to_datetime(table["cutoff_utc"], utc=True)
    atomic_write(output, table.to_csv(index=False).encode("utf-8"))


def weather_features(frame, archive, market):
    keys = pd.DatetimeIndex(frame["delivery_utc"].dt.floor("h"))
    market_rows = archive.loc[archive["market"].eq(market)].set_index("delivery_hour_utc")
    aligned = market_rows.reindex(keys)
    expected = pd.to_datetime(frame["date"].map(lambda day: decision_time(market, day.date())), utc=True)
    if aligned["eligible_utc"].isna().any() or not (aligned["cutoff_utc"].to_numpy() == expected.to_numpy()).all():
        raise ValueError(f"Weather archive is incomplete or cutoffs do not match {market}")
    release_delay = aligned["eligible_utc"] - aligned["run_utc"]
    if (aligned["run_utc"].isna() | release_delay.lt(pd.Timedelta(minutes=390))
            | aligned["eligible_utc"].ge(aligned["cutoff_utc"])).any():
        raise ValueError(f"Weather forecast was not available before the {market} cutoff")
    if np.isinf(aligned[list(WEATHER_COLUMNS)].to_numpy()).any():
        raise ValueError(f"Invalid weather features for {market}")
    return frame.assign(**{column: aligned[column].to_numpy() for column in WEATHER_COLUMNS})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/raw/weather"))
    parser.add_argument("--output", type=Path, default=Path("data/weather.csv"))
    parser.add_argument("--lag-minutes", type=int, default=DEFAULT_LAG_MINUTES)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.start > args.end or args.lag_minutes < 390 or not 1 <= args.workers <= 3:
        parser.error("Provide ordered dates, at least 390 minutes of release delay and one to three workers")
    download(args.start, args.end, args.cache, args.output, args.lag_minutes, args.workers)


if __name__ == "__main__":
    main()
