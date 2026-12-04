"""Extend local market archives and publish an immutable forecast version."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import ClassVar
from urllib.error import URLError

import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES, SERIES
from bess_optimizer.fundamentals import INDICATORS, esios_series, mibgas_index
from bess_optimizer.market import DA_QUARTER_HOUR, MADRID, Market
from bess_optimizer.market_inputs import read_source
from bess_optimizer.omie import AuctionRow, atomic_write, load_auction

from .backtest_errors import BacktestError, describe_error
from .backtest_inputs import MIN_CALIBRATION_DAYS, MIN_TRAINING_DAYS, ONE_DAY, auction_days, forecast_history
from .backtest_markets import capacity_forecasts
from .forecast_models import BUNDLE_SCHEMA, MANIFEST, ModelBundle, auction_model, forward_prices, load_manifest, quantile_fit

ARCHIVE_FILES = {"auctions": "omie.csv", "esios": "esios.csv", "gas": "mibgas.csv", "reserve": "balancing.csv"}
ARCHIVE_LABELS = {"auctions": "OMIE auctions", "esios": "ESIOS forecasts and imbalance", "gas": "MIBGAS index",
                  "reserve": "ESIOS aFRR prices and activation"}
AUCTION_COLUMNS = tuple(field.name for field in fields(AuctionRow))
SIGNAL_NAMES = {"esios": tuple(INDICATORS), "reserve": tuple(name for name in SERIES if name.startswith("afrr_"))}
ALL_ERRORS = (OSError, URLError, RuntimeError, ValueError, KeyError)


@dataclass(frozen=True)
class RefreshRequest:
    history_start: date
    through: date
    calibration_days: int
    include_reserve: bool
    download_missing: bool
    inputs: dict[str, Path]
    archive_files: ClassVar[dict] = ARCHIVE_FILES

    @classmethod
    def parse(cls, raw, base):
        source = dict(raw)
        if source.pop("version") != 1:
            raise ValueError("Unsupported forecast update request")
        for field in ("history_start", "through"):
            source[field] = date.fromisoformat(source[field])
        source["inputs"] = {name: (base / path).resolve() for name, path in source["inputs"].items() if path}
        request = cls(**source)
        if set(request.inputs).difference(ARCHIVE_FILES):
            raise ValueError("Unknown forecast archive type")
        if not (DA_QUARTER_HOUR <= request.history_start < request.through < datetime.now(MADRID).date()):
            raise BacktestError("Choose historical quarter-hour dates through a completed delivery day.",
                                "Select a start on or after 1 October 2025 and an end on or before yesterday in mainland Spain.")
        if not MIN_CALIBRATION_DAYS + 2 <= request.calibration_days <= 120:
            raise BacktestError("Choose 12 to 120 calibration days.", "Use at least 12 days to allow for clearing publication cutoffs.")
        if (request.through - request.history_start).days + 1 < MIN_TRAINING_DAYS + request.calibration_days:
            raise BacktestError("The forecast history is too short.",
                                "Move the history start earlier to include at least 30 training days plus the calibration period.")
        return request


@dataclass(frozen=True)
class TrainingWindow:
    train_end: date
    calibration_end: date


def saved_versions(root):
    results = []
    for path in (root / "jobs").glob("*/results"):
        if (path / MANIFEST).is_file():
            try:
                results.append((path, load_manifest(path)))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return sorted(results, key=lambda version: version[1]["created_utc"], reverse=True)


def write_json(path, data):
    atomic_write(path, json.dumps(data, indent=2, allow_nan=False).encode())


def missing_ranges(days, *, monthly=False):
    ranges = []
    for day in sorted(set(days)):
        if ranges and day == ranges[-1][1] + ONE_DAY and (not monthly or day.month == ranges[-1][1].month):
            ranges[-1][1] = day
        else:
            ranges.append([day, day])
    return ranges


def read_archive(path, columns, keys):
    if path is None:
        return pd.DataFrame(columns=columns).set_index(keys)
    frame = pd.read_csv(path)
    if missing := sorted(set(columns).difference(frame.columns)):
        raise BacktestError(f"{path.name} is missing {', '.join(missing)}.",
                            "Choose an archive in the project’s documented CSV format.")
    if "delivery_utc" in keys:
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    if "gas_delivery_date" in keys:
        frame["gas_delivery_date"] = pd.to_datetime(frame.gas_delivery_date, format="mixed").dt.date
    numeric = (set(columns) - {"delivery_utc", "delivery_date", "gas_delivery_date", "market", "status",
                               "volume_report_issued_at"})
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column])
    result = frame[list(columns)].set_index(keys).sort_index()
    if not result.index.is_unique:
        raise BacktestError(f"{path.name} contains duplicate observations.",
                            "Use a source export with one row per delivery period and market.")
    return result


def read_local(request, prior, name, columns, keys):
    saved = prior / ARCHIVE_FILES[name] if prior is not None else None
    sources = [path for path in (request.inputs.get(name), saved) if path is not None and path.is_file()]
    if name in request.inputs and not request.inputs[name].is_file():
        raise FileNotFoundError(f"Local {ARCHIVE_LABELS[name]} archive not found ({request.inputs[name]}). "
                                "Correct the path or clear it to download this archive.")
    result = read_archive(None, columns, keys)
    for path in sources:
        frame = read_archive(path, columns, keys)
        if name == "auctions":
            # A locally marked missing auction row can be replaced by a later complete archive.
            frame = frame.loc[frame.status.ne("missing")]
        result = frame if result.empty else result.combine_first(frame)
    if result.empty:
        return result
    if "delivery_utc" in keys:
        dates = pd.DatetimeIndex(result.index.get_level_values("delivery_utc")).tz_convert(MADRID).date
    else:
        dates = result.index
    return result.loc[(dates >= request.history_start) & (dates <= request.through)]


def market_auctions(request, prior, dates, cache, issues):
    index = ["market", "delivery_utc"]
    frame = read_local(request, prior, "auctions", AUCTION_COLUMNS, index)
    ready = auction_days(frame.reset_index(), Market)
    needed = [(day, market) for day in dates for market in Market if not ready[market].get(pd.Timestamp(day), False)]
    if request.download_missing and needed:
        print(f"Checking OMIE for {len(needed)} missing market and date combinations.", flush=True)

        def fetch_one(item):
            day, market = item
            try:
                rows, _ = load_auction(day, market, cache / "raw" / "omie", True)
                return rows, None
            except ALL_ERRORS as error:
                return None, (f"{market.value} {day.isoformat()}", str(error))

        additions = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for rows, error in pool.map(fetch_one, needed):
                if error:
                    issues.append(("OMIE", *error))
                else:
                    additions.extend(row for row in rows if row.status != "missing")
        if additions:
            fresh = pd.DataFrame(additions)
            fresh["delivery_utc"] = pd.to_datetime(fresh.delivery_utc, utc=True)
            # OMIE prices are Decimal before the CSV round trip used by historical inputs.
            for name in ("price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"):
                fresh[name] = pd.to_numeric(fresh[name])
            refreshed = auction_days(fresh, Market)
            for market, days in refreshed.items():
                complete = {day.date().isoformat() for day, valid in days.items() if valid}
                if complete:
                    old_market = frame.index.get_level_values("market") == market
                    frame = frame.loc[~(old_market & frame.delivery_date.astype(str).isin(complete))]
            indexed = fresh.set_index(index)
            frame = indexed if frame.empty else frame.combine_first(indexed)
    result = frame.reset_index()
    for name in ("price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"):
        result[name] = pd.to_numeric(result[name])
    return result, auction_days(result, Market)


def signal_periods(day, name):
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    return timeline.floor("h").unique() if name.endswith("_d1") else timeline


def signal_archive(request, prior, dates, cache, issues, source):
    names = SIGNAL_NAMES[source]
    indicators = INDICATORS if source == "esios" else SERIES
    frame = read_local(request, prior, source, ["delivery_utc", *names], ["delivery_utc"])

    def available(table, name, day):
        return table[name].reindex(signal_periods(day, name)).notna().all()

    missing = {name: [day for day in dates if not available(frame, name, day)] for name in names}
    tasks = [(name, first, last) for name, days in missing.items() for first, last in missing_ranges(days, monthly=True)]
    token = os.environ.get("ESIOS_API_KEY")
    if request.download_missing and tasks and not token:
        first = min(first for _, first, _ in tasks)
        issues.append((ARCHIVE_LABELS[source], first.isoformat(), "Set ESIOS_API_KEY before downloading; the local data will still be checked."))
    if request.download_missing and tasks and token:
        print(f"Checking {ARCHIVE_LABELS[source]} for {len(tasks)} missing indicator ranges.", flush=True)

        def fetch_one(task):
            name, first, last = task
            try:
                return esios_series(token, name, indicators[name], first, last, cache, True), None
            except ALL_ERRORS as error:
                return [], (name, f"{first}–{last}", str(error))

        records = []
        with ThreadPoolExecutor(max_workers=4) as pool:
            for rows, error in pool.map(fetch_one, tasks):
                records.extend(rows)
                if error:
                    name, period, message = error
                    issues.append((f"ESIOS {name}", period, message))
        if records:
            updates = pd.DataFrame(records)
            updates["delivery_utc"] = pd.to_datetime(updates.delivery_utc, utc=True)
            updates = updates.pivot(index="delivery_utc", columns="indicator", values="value")
            frame = (updates if frame.empty else frame.combine_first(updates)).reindex(columns=names)
    ready = {name: {day for day in dates if available(frame, name, day)} for name in names}
    return frame.sort_index(), ready


def gas_archive(request, prior, dates, cache, issues):
    columns = ["gas_delivery_date", "gas_eur_mwh"]
    frame = read_local(request, prior, "gas", columns, columns[:1])
    if request.download_missing:
        years = sorted({day.year for day in dates if day not in frame.index})
        for year in years:
            try:
                updated = mibgas_index(year, cache, refresh=year == request.through.year)
                updated = updated.loc[updated.gas_delivery_date.between(request.history_start, request.through)]
                frame = frame.combine_first(updated.set_index(columns[0]))
            except ALL_ERRORS as error:
                issues.append(("MIBGAS", str(year), str(error)))
    return frame


def show_coverage(output, dates, coverage, issues):
    summaries, gaps = [], []
    for label, days in coverage.items():
        missing = [day for day in dates if day not in days]
        summaries.append({"source": label, "through": max(days).isoformat() if days else None,
                          "available_days": len(days), "missing_days": len(missing)})
        gaps.extend({"source": label, "from": first, "through": last, "days": (last - first).days + 1}
                    for first, last in missing_ranges(missing))
    atomic_write(output / "gaps.csv", pd.DataFrame(gaps, columns=["source", "from", "through", "days"]).to_csv(index=False).encode())
    write_json(output / "coverage.json", {"sources": summaries, "issues": issues})


def refresh(request_path, output, cache, *, previous=None):
    request = RefreshRequest.parse(json.loads(request_path.read_text(encoding="utf-8-sig")), request_path.parent)
    output.mkdir(parents=True, exist_ok=False)
    status = output / "status.json"
    try:
        write_json(status, {"phase": "preparing"})
        if previous is not None:
            cached = load_manifest(previous)
            for name, checksum in cached["archive_sha256"].items():
                path = previous / ARCHIVE_FILES[name]
                if not path.is_file() or read_source(path)[1] != checksum:
                    raise BacktestError(f"The previous forecast archive has changed ({path.name}).",
                                        "Restore that version’s data files, or clear Reuse the previous downloaded archive and try again.")
        dates = [day.date() for day in pd.date_range(request.history_start, request.through)]
        issues = []
        auctions, ready = market_auctions(request, previous, dates, cache, issues)
        esios, signals = signal_archive(request, previous, dates, cache, issues, "esios")
        gas = gas_archive(request, previous, dates, cache, issues)
        coverage = {f"OMIE {market.value}": {day for day in dates if ready[market].get(pd.Timestamp(day), False)} for market in Market}
        coverage.update({f"ESIOS {name}": observed for name, observed in signals.items()})
        fitting_days = set.intersection(*(coverage[f"OMIE {market.value}"] for market in Market),
                                        *(signals[name] for name in INDICATORS if name.endswith("_d1")))
        coverage["MIBGAS index"] = set(gas.index)
        snapshots = {"auctions": auctions, "esios": esios.reset_index(), "gas": gas.reset_index()}
        reserve = None
        if request.include_reserve:
            reserve, balancing = signal_archive(request, previous, dates, cache, issues, "reserve")
            coverage.update({f"ESIOS {name}": observed for name, observed in balancing.items()})
            fitting_days &= set.intersection(*(balancing[name] for name in CAPACITY_PRICES))
            snapshots["reserve"] = reserve.reset_index()
        show_coverage(output, dates, coverage, issues)
        if not fitting_days:
            raise BacktestError("No complete forecast dates overlap across the required sources.",
                                "Review the data coverage and missing date ranges. Supply local data or check source access, then try again.")
        if gas.empty:
            # Gas is not a feature in the current price forecasters. Keep an empty, valid CSV
            # so a missing optional observation is visible instead of fabricating a price.
            print("No MIBGAS index observations for this request. The current price models do not use gas prices.", flush=True)
        cutoff = max(fitting_days)
        window = TrainingWindow(cutoff - timedelta(days=request.calibration_days), cutoff)
        print(f"Fitting forecasts with training through {window.train_end}, calibration through {window.calibration_end}.", flush=True)
        write_json(status, {"phase": "fitting"})
        inputs = tuple(snapshots[name] for name in ("auctions", "esios", "gas"))
        history, train, calibration, audit = forecast_history(inputs, window.train_end, window.calibration_end, tuple(Market))
        bundle = ModelBundle(output, create=True)
        quantile_fit("DA", train, calibration, bundle=bundle)
        _, second_day_audit = forward_prices(history, window.train_end, window.calibration_end, bundle=bundle)
        archive = esios[["imbalance_up", "imbalance_down"]]
        auction_audit = {}
        for market in (Market.IDA1, Market.IDA2, Market.IDA3):
            print(f"Fitting {market.value} forecasts.", flush=True)
            auction_audit[market] = auction_model(inputs, archive, market, window.train_end, window.calibration_end, bundle=bundle)
        if reserve is not None:
            print("Fitting upward and downward aFRR capacity forecasts.", flush=True)
            capacity_forecasts(inputs, history, window, reserve, bundle=bundle)
        checksums = {}
        for name, frame in snapshots.items():
            path = output / ARCHIVE_FILES[name]
            atomic_write(path, frame.to_csv(index=False, float_format="%.17g").encode())
            checksums[name] = read_source(path)[1]
        created = datetime.now(UTC)
        manifest = {"schema": BUNDLE_SCHEMA, "version": created.strftime("%Y-%m-%d %H:%M:%S UTC"),
                    "created_utc": created.isoformat(), "history_start": request.history_start.isoformat(),
                    "train_end": window.train_end.isoformat(), "calibration_end": cutoff.isoformat(),
                    "first_delivery_date": (cutoff + ONE_DAY).isoformat(), "requested_through": request.through.isoformat(),
                    "models": bundle.files, "archive_sha256": checksums,
                    "publication_audit": {"DA": audit, "Second day": second_day_audit, **auction_audit}}
        write_json(output / MANIFEST, manifest)
        write_json(status, {"phase": "complete"})
        return manifest
    except Exception as error:
        message, action = describe_error(error, phase="preparing")
        write_json(status, {"phase": "failed", "error": message, "action": action})
        raise
