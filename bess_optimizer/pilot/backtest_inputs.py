"""Asset requests and historical data eligibility for the owner backtest."""

import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, confirmed_prices, gate_times, intraday_fit_history, published_history
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.forecast import feature_frame
from bess_optimizer.fundamental_history import FUNDAMENTALS
from bess_optimizer.ida1 import AuctionAssumptions, spread_frame
from bess_optimizer.market import DA_QUARTER_HOUR, MADRID, Market
from bess_optimizer.market_inputs import read_market_inputs

from .backtest_errors import BacktestError

ONE_DAY = timedelta(days=1)
LOCAL_FILES = ("auctions", "esios", "gas")
SCOPE_LABELS = {
    "day_ahead": "Day-ahead only",
    "four_auctions": "Day-ahead + IDA1–3",
    "with_continuous": "Day-ahead + IDA1–3 + continuous intraday",
    "with_afrr": "Day-ahead + IDA1–3 + aFRR capacity and energy",
    "all_markets": "Day-ahead + IDA1–3 + continuous intraday + aFRR capacity and energy",
}
MARKET_SCOPES = {scope: (Market.DAY_AHEAD,) if scope == "day_ahead" else tuple(Market) for scope in SCOPE_LABELS}
CONTINUOUS_SCOPES = ("with_continuous", "all_markets")
RESERVE_SCOPES = ("with_afrr", "all_markets")
MIN_TRAINING_DAYS = 30
MIN_CALIBRATION_DAYS = 10


@dataclass(frozen=True)
class BacktestRequest:
    asset_name: str
    scope: str
    history_start: date
    train_end: date
    start: date
    end: date
    battery: Battery
    costs: TradingCosts
    auction: AuctionAssumptions
    inputs: dict[str, Path] | None
    solver: str = "auto"
    trades: Path | None = None
    reserve_prices: Path | None = None
    reserve_curves: Path | None = None
    reserve_activation: Path | None = None
    forecast_version: Path | None = None
    saved_calibration_end: date | None = None

    @classmethod
    def parse(cls, raw, base):
        data = dict(raw)
        if data.pop("version") != 1:
            raise ValueError("Unsupported owner backtest request version")
        data.pop("saved_calibration_end", None)
        if data.get("forecast_version"):
            from .forecast_models import load_manifest

            folder = (base / data["forecast_version"]).resolve()
            manifest = load_manifest(folder)
            calibration_end = date.fromisoformat(manifest["calibration_end"])
            earliest = max(date.fromisoformat(manifest["first_delivery_date"]), calibration_end + ONE_DAY)
            data.update(forecast_version=folder, history_start=manifest["history_start"], train_end=manifest["train_end"],
                        saved_calibration_end=calibration_end)
            if date.fromisoformat(data["start"]) < earliest:
                raise BacktestError("The saved forecast version uses data from this backtest period.",
                                    f"Start on or after {earliest}, choose an earlier version, "
                                    "or select Fit for these backtest dates.")
        else:
            data["forecast_version"] = None
        for field in ("history_start", "train_end", "start", "end"):
            data[field] = date.fromisoformat(data[field])
        for field in ("trades", "reserve_prices", "reserve_curves", "reserve_activation"):
            if data.get(field):
                data[field] = (base / data[field]).resolve()
            else:
                data[field] = None
        for field, constructor in (("battery", Battery), ("costs", TradingCosts), ("auction", AuctionAssumptions)):
            data[field] = constructor(**data[field])
        inputs = data["inputs"]
        if inputs is not None:
            if not isinstance(inputs, dict) or set(inputs) != set(LOCAL_FILES):
                raise ValueError("Supply the OMIE, ESIOS and MIBGAS CSV paths together")
            data["inputs"] = {key: (base / path).resolve() for key, path in inputs.items()}
        request = cls(**data)
        if request.scope not in MARKET_SCOPES or request.solver not in ("auto", "highs", "gurobi"):
            raise ValueError("Select a supported market configuration and solver")
        if not isinstance(request.asset_name, str) or not request.asset_name.strip():
            raise ValueError("Enter a battery name")
        if not (request.history_start <= request.train_end < request.start <= request.end):
            raise BacktestError("The dates are out of order.", "Choose training dates first, leave time for calibration, then select the backtest start and end.")
        if request.start < DA_QUARTER_HOUR:
            raise ValueError("Quarter-hour backtesting starts on 2025-10-01")
        if (request.train_end - request.history_start).days < MIN_TRAINING_DAYS - 1:
            raise BacktestError("Training history is too short.", f"Move Training starts earlier so the period contains at least {MIN_TRAINING_DAYS} calendar days.")
        if (request.calibration_end - request.train_end).days < MIN_CALIBRATION_DAYS:
            raise BacktestError("Calibration history is too short.", f"Move Training ends earlier or the backtest start later. Allow at least {MIN_CALIBRATION_DAYS} days between training and the backtest.")
        if request.scope in CONTINUOUS_SCOPES and request.trades is None:
            raise BacktestError("Continuous intraday needs a trade archive.", "Under Market data, enter the path to an OMIE trades ZIP or a folder of monthly trade ZIPs. See Data access for the download link.")
        if request.scope in RESERVE_SCOPES and (request.reserve_prices is None or request.reserve_curves is None):
            raise BacktestError("aFRR needs public market observations and offer curves.", "Under Market data, enter the balancing CSV and the folder of dated ESIOS offer curve files. See Data access for the download instructions.")
        return request

    def payload(self):
        data = asdict(self)
        for key in ("history_start", "train_end", "start", "end"):
            data[key] = data[key].isoformat()
        if self.inputs is not None:
            data["inputs"] = {key: str(path) for key, path in self.inputs.items()}
        for key in ("trades", "reserve_prices", "reserve_curves", "reserve_activation", "forecast_version", "saved_calibration_end"):
            if data[key] is not None:
                data[key] = str(data[key])
        return {"version": 1, **data}

    @property
    def calibration_end(self):
        return self.saved_calibration_end or self.start - ONE_DAY

    @property
    def planning_end(self):
        return self.end + ONE_DAY

def calendar_window(auctions, esios, scope):
    """Return one row per local delivery date, using the operator product calendar."""
    signals = esios.set_index(pd.to_datetime(esios["delivery_utc"], utc=True, format="mixed")).sort_index()
    if not signals.index.is_unique:
        raise ValueError("ESIOS contains duplicate delivery timestamps")
    markets = MARKET_SCOPES[scope]
    ready = auction_days(auctions, markets)
    if not ready[Market.DAY_AHEAD]:
        raise ValueError("The OMIE archive contains no day-ahead dates")
    first, last = min(ready[Market.DAY_AHEAD]), max(ready[Market.DAY_AHEAD])
    rows = []
    for day in pd.date_range(first, last):
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        seen = {market.value: ready[market].get(day, False) for market in markets}
        seen["D+1 forecasts"] = np.isfinite(signals[list(FUNDAMENTALS)].reindex(timeline.floor("h").unique())).all().all()
        if len(markets) > 1:
            seen["Imbalance prices"] = np.isfinite(signals[["imbalance_up", "imbalance_down"]].reindex(timeline[-8:])).all().all()
        rows.append({"date": day, **seen})
    return pd.DataFrame(rows).set_index("date")


def auction_days(auctions, markets):
    if auctions.empty:
        return {market: {} for market in markets}
    data = auctions.copy()
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data["date"] = data["delivery_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()
    data = data.sort_values("delivery_utc")
    ready = {}
    for market in markets:
        market_rows = data.loc[data.market.eq(market)].copy()
        observed = market_rows.status.eq("cleared") & np.isfinite(market_rows.price_eur_mwh)
        if market == Market.DAY_AHEAD:
            issued = confirmed_issues(market_rows["volume_report_issued_at"], gate_times(market_rows.date, market))
            observed &= issued.notna()
        else:
            volume = market_rows[["cleared_buy_mw", "cleared_sell_mw"]]
            observed = (observed & np.isfinite(volume).all(axis=1) & volume.ge(0).all(axis=1)) | market_rows.status.eq("cancelled")
        ready[market] = {
            day: observed.loc[rows.index].all() and tuple(rows.delivery_utc) == tuple(market.eligible_periods(day.date()).values())
            and rows.duration_minutes.eq(market.duration(day.date()).total_seconds() / 60).all()
            for day, rows in market_rows.groupby("date", sort=False)
        }
    return ready


def eligible_windows(calendar):
    dates = calendar.index
    ready = calendar.all(axis=1)
    following = calendar[["DA", "D+1 forecasts"]].all(axis=1).shift(-1, fill_value=False)
    eligible = dates[(ready & following) & (dates >= pd.Timestamp(DA_QUARTER_HOUR))]
    runs = []
    for day in eligible:
        if runs and day - runs[-1][1] == ONE_DAY:
            runs[-1][1] = day
        else:
            runs.append([day, day])
    return pd.DataFrame(
        [{"From": first.date(), "Through": last.date(), "Days": (last - first).days + 1} for first, last in runs],
        columns=["From", "Through", "Days"],
    )


def load_inputs(paths, request):
    frames, fingerprints = read_market_inputs(*(paths[key] for key in LOCAL_FILES))
    auctions, esios, gas = frames
    first, last = pd.Timestamp(request.history_start), pd.Timestamp(request.planning_end)
    auction_dates = pd.to_datetime(auctions.delivery_date, format="mixed")
    auctions = auctions.loc[auction_dates.between(first, last)].copy().reset_index(drop=True)
    auctions["delivery_utc"] = pd.to_datetime(auctions.delivery_utc, utc=True, format="mixed")
    esios["delivery_utc"] = pd.to_datetime(esios.delivery_utc, utc=True, format="mixed")
    signal_dates = esios.delivery_utc.dt.tz_convert(MADRID).dt.tz_localize(None)
    gas_dates = pd.to_datetime(gas.gas_delivery_date, format="mixed")
    return (
        auctions,
        esios.loc[signal_dates.ge(first) & signal_dates.lt(last + ONE_DAY)].copy(),
        gas.loc[gas_dates.between(first, last)].copy(),
    ), fingerprints


def inspect_request(inputs, request, calendar):
    start, end, next_day = map(pd.Timestamp, (request.start, request.end, request.planning_end))
    delivery = calendar.reindex(pd.date_range(start, end), fill_value=False)
    missing = delivery.columns[~delivery.all(axis=0)]
    if len(missing):
        detail = ", ".join(f"{key} ({delivery.index[~delivery[key]][0]:%Y-%m-%d})" for key in missing)
        raise BacktestError(f"Missing required backtest data for {detail}.",
                            "Choose an eligible date range or supply the missing archive. Continuous intraday needs both the delivery date’s trade session and the previous session.")
    if not calendar[["DA", "D+1 forecasts"]].reindex([next_day], fill_value=False).all().all():
        raise BacktestError(f"The two-day plan needs day-ahead and D+1 data on {next_day:%Y-%m-%d}.",
                            "Add the next day to the input archive or choose an earlier backtest end date.")
    return forecast_history(inputs, request.train_end, request.calibration_end, MARKET_SCOPES[request.scope])


def forecast_history(inputs, train_end, calibration_end, markets):
    frame = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    frame["known_at"] = confirmed_prices(frame)
    train, calibration, audit = published_history(frame, pd.Timestamp(train_end + ONE_DAY), pd.Timestamp(calibration_end + ONE_DAY))
    valid = calibration.loc[calibration.duration_minutes.eq(15)].groupby("date").quarter.nunique()
    if train.date.nunique() < MIN_TRAINING_DAYS or valid.ge(96).sum() < MIN_CALIBRATION_DAYS:
        raise BacktestError("The archive lacks 30 confirmed training days or 10 complete calibration days.",
                            "Use a longer archive or adjust Forecast history to leave enough confirmed quarter-hour results before the backtest.")
    for name, partition in (("training", train), ("calibration", calibration)):
        if not np.isfinite(partition[list(FUNDAMENTALS)]).all().all():
            raise ValueError(f"The {name} dates have incomplete ESIOS day-ahead forecast data")
    if not calibration.duration_minutes.eq(15).all():
        raise ValueError("Choose quarter-hour dates for calibration starting on or after 2025-10-01")
    for market in markets[1:]:
        spread = spread_frame(*inputs, market)
        first_quarter = 48 if market == Market.IDA3 else 0
        eligible = spread.loc[spread.quarter.ge(first_quarter)]
        fitted, calibrated, _ = intraday_fit_history(
            eligible, market, market, train_end.isoformat(), calibration_end.isoformat(),
        )
        complete = calibrated.groupby("date").quarter.nunique().ge(96 - first_quarter).sum()
        if fitted.empty or complete < MIN_CALIBRATION_DAYS:
            raise BacktestError(f"{market.value} has {complete} complete, confirmed calibration days.",
                                f"Leave at least {MIN_CALIBRATION_DAYS} complete days for calibration and include earlier confirmed auction results for training.")
    return frame, train, calibration, audit


def downloaded_inputs(request, cache, *, refresh=False):
    """Use the project's source adapters and retain their raw request cache."""
    start, end = request.history_start.isoformat(), request.planning_end.isoformat()
    paths = dict(zip(LOCAL_FILES, (cache / f"{stem}_{start}_{end}.csv" for stem in ("omie", "esios", "mibgas")), strict=True))
    if not refresh and all(path.is_file() for path in paths.values()):
        print(f"Using cached market inputs for {start} through {end}.", flush=True)
        return paths
    if not os.environ.get("ESIOS_API_KEY"):
        raise BacktestError("New downloads need an ESIOS API token.",
                            "Request a personal token through ESIOS. Set ESIOS_API_KEY before launching the dashboard, or choose Local CSV archives. See Data access for the steps.")
    args = ["--start", start, "--end", end, "--output", str(cache)]
    if refresh:
        args.append("--refresh")
    for source in ("omie", "fundamentals"):
        print(f"Preparing {source} market inputs for {start} through {end}.", flush=True)
        result = subprocess.run([sys.executable, "-m", f"bess_optimizer.{source}", *args], check=False)
        if result.returncode:
            raise BacktestError(f"The {source.upper()} download failed.",
                                "Open Recent run log for the provider response. For HTTP 401 or 403, check your ESIOS token and access. For missing files or a connection error, retry or use a local archive.")
    return paths
