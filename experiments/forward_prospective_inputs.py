"""Input and evidence checks for the frozen forward-forecast pilot replay."""

import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_history import report_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import INPUT_KEYS
from bess_optimizer.balancing import CAPACITY_GATE, CAPACITY_QUANTILE_FIELDS
from bess_optimizer.fundamental_history import load_archive
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.market_inputs import parse_csv_source, read_source
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_activation import system_profiles
from bess_optimizer.rolling_continuous import archive_days
from experiments.annual_market_availability import ACTIVATIONS, ROOT as HISTORICAL, curve_paths, reserve_inputs
from experiments.linked_afrr_pilot import ReservePilot
from experiments.two_day_results import BLOCKS, INPUTS, ROOT as HISTORICAL_CONTROL


ARCHIVES = {"auctions": "omie.csv", "esios": "esios.csv", "gas": "mibgas.csv"}
TIME_KEYS = {"auctions": "delivery_date", "esios": "delivery_utc", "gas": "gas_delivery_date"}
COVERAGE = ("continuous", "afrr")
RESERVE_FORECAST_CUTOFFS = {"train_end": "2026-04-30", "calibration_end": "2026-06-30", "price_feature_cutoff": CAPACITY_GATE}


@dataclass(frozen=True)
class MarketInputs:
    auctions: pd.DataFrame
    esios: pd.DataFrame
    gas: pd.DataFrame
    fit_esios: pd.DataFrame
    receipts: pd.DataFrame | None
    availability: pd.DataFrame
    tape_path: Path | None
    reserve: ReservePilot | None
    clearings: dict
    fingerprints: dict

    @property
    def imbalance(self):
        return self.esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]


def checked_csv(path, fingerprints):
    payload, digest = read_source(path)
    fingerprints[str(path.resolve())] = digest
    return parse_csv_source(payload, path)


def extend_archive(history, extension, market):
    if extension.empty or set(history) != set(extension):
        raise ValueError(f"The {market} extension needs nonempty rows with the frozen archive columns")
    time_key = TIME_KEYS[market]
    history = history.copy()
    extension = extension.copy()
    for frame in (history, extension):
        if market == "esios":
            frame[time_key] = report_times(frame[time_key])
        else:
            frame[time_key] = pd.to_datetime(frame[time_key], format="%Y-%m-%d").dt.strftime("%Y-%m-%d")
        if frame[time_key].isna().any():
            raise ValueError(f"The {market} archive has invalid delivery timestamps")
    if extension[time_key].min() <= history[time_key].max():
        raise ValueError(f"The {market} extension overlaps the frozen archive")
    combined = pd.concat([history, extension], ignore_index=True)
    if combined.duplicated(INPUT_KEYS[market]).any():
        raise ValueError(f"The {market} archive has duplicate settlement products")
    return combined.sort_values(INPUT_KEYS[market]).reset_index(drop=True)


def coverage_calendar(rows, dates):
    required = {"date", "continuous_available", "continuous_reason", "afrr_available", "afrr_reason"}
    if not required.issubset(rows) or rows.date.duplicated().any():
        raise ValueError("The market coverage ledger needs one row per delivery date and reasons for both optional markets")
    rows = rows.set_index("date").sort_index()
    if rows.index.tolist() != dates.strftime("%Y-%m-%d").tolist():
        raise ValueError("The coverage ledger must span the exact evaluation window")
    for market in COVERAGE:
        allowed, reason = f"{market}_available", f"{market}_reason"
        parsed = rows[allowed].astype("string").str.lower().map({"true": True, "false": False})
        if parsed.isna().any() or rows.loc[parsed.eq(False), reason].fillna("").astype(str).str.strip().eq("").any():
            raise ValueError(f"Record a true or false {market} flag and a reason for every unavailable day")
        rows[allowed] = parsed.astype(bool)
    return rows


def check_auction_grid(auctions, esios, dates):
    grouped = auctions.groupby(["delivery_date", "market"])
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    for day in dates.append(pd.DatetimeIndex([dates[-1] + pd.Timedelta(days=1)])):
        label = day.date().isoformat()
        full = day <= dates[-1]
        for market in tuple(Market) if full else (Market.DAY_AHEAD,):
            if (label, market.value) not in grouped.groups:
                raise ValueError(f"{label} {market.value}: missing auction records")
            rows = grouped.get_group((label, market.value)).sort_values("delivery_utc")
            products = market.eligible_periods(day.date())
            expected = pd.DatetimeIndex(products.values())
            valid = ("cleared",) if market == Market.DAY_AHEAD else ("cleared", "cancelled")
            if (not pd.DatetimeIndex(rows.delivery_utc).equals(expected) or rows.period.tolist() != list(products)
                    or not rows.duration_minutes.eq(15).all()
                    or not rows.status.isin(valid).all()):
                raise ValueError(f"{label} {market.value}: incomplete quarter-hour results")
            cleared = rows.loc[rows.status.eq("cleared")]
            if not np.isfinite(cleared[["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]]).all().all():
                raise ValueError(f"{label} {market.value}: missing clearing prices or volumes")
        if full and not np.isfinite(imbalance.reindex(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))).all().all():
            raise ValueError(f"{label}: incomplete imbalance settlement prices")


def prospective_reserve(folder, eligible, fingerprints):
    screen_path = folder / "forecast/screen.json"
    source, digest = read_source(screen_path)
    fingerprints[str(screen_path.resolve())] = digest
    settings = json.loads(source)
    dates = eligible.strftime("%Y-%m-%d")
    if (any(settings.get(name) != expected for name, expected in RESERVE_FORECAST_CUTOFFS.items())
            or not settings["test_start"] <= dates[0] <= dates[-1] <= settings["test_end"]):
        raise ValueError("Use capacity forecasts from the frozen fit covering the declared reserve dates")
    forecast = checked_csv(folder / "forecast/intervals.csv", fingerprints)
    market_path = folder / "market.csv"
    market = checked_csv(market_path, fingerprints)
    activation = folder / "activation.csv"
    profiles_source = checked_csv(activation, fingerprints)
    for frame in (forecast, market, profiles_source):
        frame["delivery_utc"] = report_times(frame["delivery_utc"])
        frame.set_index("delivery_utc", inplace=True)
        if frame.index.hasnans or not frame.index.is_unique:
            raise ValueError("aFRR archives require unique offset-aware delivery timestamps")
    profiles, _, compressed = system_profiles(activation, eligible[0].date(), eligible[-1].date())
    fields = [name for side in CAPACITY_QUANTILE_FIELDS for name in side]
    selected, curves, clearings = [], {}, {}
    for day in eligible:
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        quotes = forecast.reindex(timeline)
        received = report_times(quotes.received_utc)
        cutoff = pd.Timestamp(afrr_capacity_times(day.date())[0])
        if (not np.isfinite(quotes[fields]).all().all() or not received.lt(cutoff).all()
                or any((np.diff(quotes[list(side)].to_numpy(), axis=1) < 0.).any() for side in CAPACITY_QUANTILE_FIELDS)):
            raise ValueError(f"{day.date()}: capacity forecast must be complete and received before its gate")
        if day.date().isoformat() not in profiles:
            raise ValueError(f"{day.date()}: the declared reserve day has no complete activation profile")
        curve_path = folder / "curves" / f"afrr_curves_{day:%Y-%m-%d}.xls"
        fingerprints[str(curve_path.resolve())] = fingerprint(curve_path)
        curve = read_curves(curve_path)
        bids = quotes[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
        verified = verify_curves(curve, market, bids, round_awards=True)
        if len(verified) != 2 * len(timeline) or not verified.matched.all():
            raise ValueError(f"{day.date()}: declared reserve day has an unverified capacity clearing")
        curves[day], clearings[day] = curve, verified
        selected.append(quotes)
    pilot = ReservePilot(pd.concat(selected), market, curves, profiles, read_activation_history(market_path),
                         EnergyPriceLimits(-1000., 1000.), {"profile_source": "public system indicators", "compressed_intervals": compressed})
    return pilot, clearings


def load_inputs(dates, extension=None):
    fingerprints = {}
    history = {market: checked_csv(INPUTS / relative, fingerprints) for market, relative in ARCHIVES.items()}
    receipts = None
    if extension is None:
        archive = history
        controls = [HISTORICAL_CONTROL / block / "daily.csv" for block in BLOCKS]
        saved = pd.concat([checked_csv(path, fingerprints) for path in controls], ignore_index=True)
        rows = saved.loc[saved["mode"].eq("all_markets") & ~saved.export_first
                         & saved.date.isin(dates.strftime("%Y-%m-%d"))].copy()
        rows["continuous_reason"] = np.where(rows.continuous_available, "", "no historical tape")
        rows["afrr_reason"] = rows["afrr_availability"]
        availability = coverage_calendar(rows, dates)
        tape_path = HISTORICAL / "continuous.zip"
        reserve = clearings = None
        if availability.afrr_available.any():
            paths = curve_paths()
            reserve_sources = [ACTIVATIONS, Path("data/balancing.csv"), *(paths[label] for label in availability.index if label in paths)]
            fingerprints.update({str(path.resolve()): fingerprint(path) for path in reserve_sources})
            quotes = checked_csv(HISTORICAL / "capacity_forecast/intervals.csv", fingerprints)
            quotes["delivery_utc"] = report_times(quotes.delivery_utc)
            reserve, detected, clearings = reserve_inputs(dates, quotes.set_index("delivery_utc"))
            if not availability.afrr_available.eq(pd.Series(detected).reindex(availability.index).eq("Available")).all():
                raise ValueError("The historical reserve coverage differs from the signed replay")
    else:
        archive = {key: extend_archive(history[key], checked_csv(extension / name, fingerprints), key) for key, name in ARCHIVES.items()}
        receipt_path = extension / "fundamental_vintages.csv"
        receipts, description = load_archive(receipt_path)
        fingerprints[str(receipt_path.resolve())] = description["sha256"]
        coverage_path = extension / "market_availability.csv"
        availability = coverage_calendar(checked_csv(coverage_path, fingerprints), dates)
        tape_path = extension / "continuous.zip"
        reserve = clearings = None
        if availability.afrr_available.any():
            eligible = pd.DatetimeIndex(pd.to_datetime(availability.index[availability.afrr_available]))
            reserve, clearings = prospective_reserve(extension / "reserve", eligible, fingerprints)
    for key in ("auctions", "esios"):
        archive[key]["delivery_utc"] = report_times(archive[key].delivery_utc)
    check_auction_grid(archive["auctions"], archive["esios"], dates)
    if availability.continuous_available.any():
        fingerprints[str(tape_path.resolve())] = fingerprint(tape_path)
        with ZipFile(tape_path) as book:
            sessions = archive_days(book)
        for day in dates[availability.continuous_available.to_numpy()]:
            if day not in sessions or day - pd.Timedelta(days=1) not in sessions:
                raise ValueError(f"{day.date()}: declared continuous availability requires both trading sessions")
    return MarketInputs(archive["auctions"], archive["esios"], archive["gas"], history["esios"], receipts,
                        availability, tape_path if availability.continuous_available.any() else None, reserve, clearings or {}, fingerprints)
