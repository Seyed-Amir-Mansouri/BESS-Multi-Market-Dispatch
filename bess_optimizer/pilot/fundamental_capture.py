"""Capture point-in-time ESIOS fundamentals and audit market-gate coverage."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from time import sleep
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.fundamental_history import ARCHIVE_FIELDS, DELIVERY_HOUR, FUNDAMENTALS, RECEIVED, as_of_fundamentals
from bess_optimizer.fundamentals import ESIOS_BASE, INDICATORS
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.omie import atomic_write

from .schedule import utc_timestamp


GEOGRAPHY = 8741
CAPACITY = "aFRR capacity"
GATES = (Market.DAY_AHEAD, Market.IDA1, CAPACITY, Market.IDA2, Market.IDA3)
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class ForecastGateClosed(ValueError):
    """A capture cannot start once its requested gate closes."""


@dataclass(frozen=True)
class ReceiptSeries:
    kind: str
    indicators: tuple[str, ...]
    count_field: str
    empty_message: str
    read_rows: Callable[[bytes, str, date, pd.Timestamp], list]


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def fingerprint(payload):
    return sha256(payload).hexdigest()


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def cutoff(day, market):
    timestamp = afrr_capacity_times(day)[0] if market == CAPACITY else market.auction_gate(day)
    return pd.Timestamp(timestamp).tz_convert("UTC")


def delivery_hours(day):
    return pd.DatetimeIndex(Market.DAY_AHEAD.periods(day)).floor("h").unique()


def fetch_indicator(indicator, day, token):
    return fetch_indicator_id(INDICATORS[indicator], day, token)


def fetch_indicator_id(indicator_id, day, token):
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    query = urlencode({"start_date": timeline[0].isoformat(),
                       "end_date": (timeline[-1] + pd.Timedelta(Market.DAY_AHEAD.duration(day)) - pd.Timedelta(seconds=1)).isoformat(),
                       "geo_ids[]": GEOGRAPHY})
    request = Request(f"{ESIOS_BASE}{indicator_id}?{query}", headers={
        "Accept": "application/json; application/vnd.esios-api-v1+json",
        "Cache-Control": "no-cache",
    })
    request.add_unredirected_header("x-api-key", token)
    try:
        with urlopen(request, timeout=20) as response:
            data = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        raise ValueError(f"ESIOS HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError("ESIOS request failed") from None
    if len(data) > MAX_RESPONSE_BYTES:
        raise ValueError("ESIOS response exceeds the daily evidence size limit")
    return data


def series_rows(payload, indicator, expected, received, *, timestamp_error, value_error, indicator_id=None):
    source = json.loads(payload)["indicator"]
    if source["id"] != (INDICATORS[indicator] if indicator_id is None else indicator_id):
        raise ValueError("Unexpected ESIOS indicator ID")
    seen, rows = set(), []
    for row in source["values"]:
        if row["geo_id"] != GEOGRAPHY:
            continue
        stamp = utc_timestamp(row["datetime_utc"])
        if stamp not in expected or stamp in seen:
            raise ValueError(timestamp_error)
        seen.add(stamp)
        if row["value"] is None:
            continue
        value = float(row["value"])
        if not np.isfinite(value):
            raise ValueError(value_error)
        rows.append((stamp, received, indicator, value))
    return rows


def indicator_rows(payload, indicator, day, received):
    return series_rows(payload, indicator, delivery_hours(day), received,
                       timestamp_error="Nonhourly, duplicate or out-of-day ESIOS delivery timestamp",
                       value_error="Nonfinite ESIOS forecast")


FORECAST_SERIES = ReceiptSeries("esios_fundamental_capture", tuple(FUNDAMENTALS), "hours",
                                "No forecast hours in the response", indicator_rows)


def capture(day, directory, token, *, gate=Market.IDA3, fetch=fetch_indicator, clock=now_utc):
    """Keep useful on-time responses even if a different feed fails."""
    started = clock()
    if started >= cutoff(day, gate):
        label = "final fundamental forecast" if gate == Market.IDA3 else str(gate)
        raise ForecastGateClosed(f"The {label} gate has already closed for this date")
    return capture_series(day, directory, token, FORECAST_SERIES, started, fetch, clock,
                          received_before=cutoff(day, Market.IDA3))


def capture_series(day, directory, token, series, started, fetch, clock, *, received_before=None):
    def request(indicator):
        payload = fetch(indicator, day, token)
        received = clock()
        if received < started:
            raise ValueError("The capture clock moved backwards")
        if received_before is not None and received >= received_before:
            raise ValueError("Response arrived after the final forecast gate")
        rows = series.read_rows(payload, indicator, day, received)
        return payload, received, len(rows)

    raw, accepted, rejected = {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(series.indicators)) as pool:
        futures = {pool.submit(request, name): name for name in series.indicators}
        for task in as_completed(futures):
            name = futures[task]
            try:
                body, received, count = task.result()
            except json.JSONDecodeError:
                rejected[name] = "Invalid ESIOS JSON"
            except (KeyError, TypeError):
                rejected[name] = "Invalid ESIOS indicator schema"
            except ValueError as exc:
                rejected[name] = str(exc)
            else:
                if count:
                    accepted[name] = {"received_utc": received.isoformat(), series.count_field: count, "sha256": fingerprint(body)}
                    raw[name] = body
                else:
                    rejected[name] = series.empty_message
    completed = clock()
    if completed < started or any(completed < utc_timestamp(record["received_utc"]) for record in accepted.values()):
        raise ValueError("The capture clock moved backwards")
    receipt = {"schema_version": 1, "kind": series.kind, "delivery_date": day.isoformat(),
               "started_utc": started.isoformat(), "completed_utc": completed.isoformat(), "geo_id": GEOGRAPHY,
               "accepted": accepted, "rejected": rejected}
    if accepted:
        encoded = BytesIO()
        with ZipFile(encoded, "w", compression=ZIP_DEFLATED) as archive:
            archive.writestr("receipt.json", json_bytes(receipt))
            for name in sorted(raw):
                archive.writestr(f"{name}.json", raw[name])
        payload = encoded.getvalue()
        target = directory / day.isoformat() / f"{fingerprint(payload)}.zip"
        atomic_write(target, payload)
        receipt["archive"] = str(target)
    return receipt


def verify_capture(path, day, now):
    return verify_series(path, day, now, FORECAST_SERIES, received_before=cutoff(day, Market.IDA3))


def verify_series(path, day, now, series, *, started_at_or_after=None, received_before=None):
    payload = path.read_bytes()
    if fingerprint(payload) != path.stem:
        raise ValueError(f"{path.name}: the capture checksum differs from its filename")
    with ZipFile(BytesIO(payload)) as archive:
        if any(member.file_size > MAX_RESPONSE_BYTES for member in archive.infolist()):
            raise ValueError(f"{path.name}: oversized ESIOS receipt content")
        receipt = json.loads(archive.read("receipt.json"))
        accepted, failed = set(receipt["accepted"]), set(receipt["rejected"])
        names = {"receipt.json", *(f"{name}.json" for name in accepted)}
        if (receipt["kind"] != series.kind or receipt["schema_version"] != 1
                or receipt["delivery_date"] != day.isoformat() or receipt["geo_id"] != GEOGRAPHY
                or not accepted or accepted & failed or (accepted | failed) != set(series.indicators)
                or set(archive.namelist()) != names or len(archive.namelist()) != len(names)):
            raise ValueError(f"{path.name}: invalid capture day or indicator evidence")
        started = utc_timestamp(receipt["started_utc"])
        completed = utc_timestamp(receipt["completed_utc"])
        if (not started <= completed <= now
                or (started_at_or_after is not None and started < started_at_or_after)
                or (received_before is not None and started >= received_before)):
            raise ValueError(f"{path.name}: invalid capture chronology")
        rows = []
        for name, info in receipt["accepted"].items():
            raw = archive.read(f"{name}.json")
            received = utc_timestamp(info["received_utc"])
            if (not started <= received <= completed or (received_before is not None and received >= received_before)
                    or fingerprint(raw) != info["sha256"]):
                raise ValueError(f"{path.name}: invalid source receipt for {name}")
            selected = series.read_rows(raw, name, day, received)
            if not selected or len(selected) != info[series.count_field]:
                raise ValueError(f"{path.name}: normalized {name} rows differ from receipt")
            rows.extend(selected)
    return rows


def archive_rows(directory, start, end, now, *, before=None):
    """Verify every selected archive and return the replay's normalized receipts."""
    if end < start:
        raise ValueError("Choose an ordered delivery-date window")
    hashes, rows = {}, []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        for path in sorted((directory / day.isoformat()).glob("*.zip")):
            captured = verify_capture(path, day, now)
            visible = captured if before is None else [row for row in captured if row[1] < before]
            if visible:
                rows.extend(visible)
                hashes[str(path.relative_to(directory))] = path.stem
    frame = pd.DataFrame(rows, columns=ARCHIVE_FIELDS)
    for column in (DELIVERY_HOUR, RECEIVED):
        frame[column] = pd.to_datetime(frame[column], utc=True).astype("datetime64[ns, UTC]")
    key = [DELIVERY_HOUR, RECEIVED, "indicator"]
    frame = frame.drop_duplicates()
    if frame.duplicated(key).any():
        raise ValueError("Conflicting forecasts share the same delivery hour, receipt and indicator")
    return frame.sort_values([RECEIVED, DELIVERY_HOUR, "indicator"]).reset_index(drop=True), hashes


def required_hours(day, market):
    if market == Market.IDA3:
        return pd.DatetimeIndex(Market.IDA3.eligible_periods(day).values()).floor("h").unique()
    return delivery_hours(day)


def coverage_at_gate(receipts, day, market, now):
    gate = cutoff(day, market)
    hours = required_hours(day, market)
    snapshot = pd.DataFrame({"delivery_utc": hours})
    selected = as_of_fundamentals(snapshot, receipts, pd.Series(gate, index=snapshot.index))
    counts = {name: int(selected[name].count()) for name in FUNDAMENTALS}
    missing = {name: selected.loc[selected[name].isna(), "delivery_utc"].map(pd.Timestamp.isoformat).tolist()
               for name in FUNDAMENTALS if counts[name] < len(hours)}
    state = "ready" if not missing else "awaiting_receipts" if now < gate else "missed_coverage"
    return {"date": day.isoformat(), "market": str(market), "gate_utc": gate.isoformat(), "state": state,
            "required_hours": len(hours), "available_hours": counts, "missing_hours_utc": missing}


def gate_coverage(receipts, start, end, now):
    return [coverage_at_gate(receipts, timestamp.date(), market, now)
            for timestamp in pd.date_range(start, end) for market in GATES]


def watch(day, market, directory, output, token, *, max_wait_seconds, poll_seconds,
          fetch=fetch_indicator, clock=now_utc, sleep_for=sleep):
    """Monitor one gate, preserving partial receipts and a report for the operator."""
    if max_wait_seconds <= 0 or poll_seconds <= 0:
        raise ValueError("Watch and polling durations must be positive")
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write the watch report outside the immutable archive directory")
    started = checked = next_request = clock()
    gate = cutoff(day, market)
    deadline = min(gate, started + pd.Timedelta(seconds=max_wait_seconds))
    attempts = []
    while True:
        observed = clock()
        if observed < checked:
            raise ValueError("The watch clock moved backwards")
        receipts, hashes = archive_rows(directory, day, day, observed)
        now = clock()
        if now < observed:
            raise ValueError("The watch clock moved backwards")
        checked = now
        coverage = coverage_at_gate(receipts, day, market, now)
        first_complete = None
        if coverage["state"] == "ready":
            eligible = receipts.loc[receipts[RECEIVED].lt(gate) & receipts[DELIVERY_HOUR].isin(required_hours(day, market))]
            first_complete = eligible.groupby([DELIVERY_HOUR, "indicator"])[RECEIVED].min().max()
            status = "ready" if now < gate else "gate_closed_ready"
        elif now >= deadline:
            status = coverage["state"]
        else:
            if not token:
                raise ValueError("Set ESIOS_API_KEY for the operator capture")
            status = "watching"
        report = {"schema_version": 1, "kind": "esios_fundamental_watch", "status": status, "coverage": coverage,
                  "started_utc": started.isoformat(), "checked_utc": now.isoformat(), "poll_until_utc": deadline.isoformat(),
                  "first_complete_receipt_utc": first_complete.isoformat() if first_complete is not None else None,
                  "seconds_before_gate_when_complete": (gate - first_complete).total_seconds() if first_complete is not None else None,
                  "archive_sha256": hashes, "attempts": attempts}
        atomic_write(output, json_bytes(report))
        if status != "watching":
            return report
        delay = (min(next_request, deadline) - checked).total_seconds()
        if delay > 0:
            sleep_for(delay)
            continue
        if clock() >= deadline:
            continue
        try:
            attempts.append(capture(day, directory, token, gate=market, fetch=fetch, clock=clock))
        except ForecastGateClosed:
            continue
        next_request = clock() + pd.Timedelta(seconds=poll_seconds)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("capture", help="Fetch fresh ESIOS values and preserve their receipt times")
    live.add_argument("--date", type=date.fromisoformat, required=True)
    monitor = commands.add_parser("watch", help="Poll for the forecasts needed before a specific gate")
    monitor.add_argument("--date", type=date.fromisoformat, required=True)
    monitor.add_argument("--gate", choices=GATES, required=True)
    monitor.add_argument("--max-wait-seconds", type=int, default=900)
    monitor.add_argument("--poll-seconds", type=int, default=60)
    monitor.add_argument("--output", type=Path, required=True, help="Current readiness and verified receipt evidence")
    status = commands.add_parser("status", help="Review archived hours available for each decision gate")
    export = commands.add_parser("export", help="Publish normalized fundamental vintages for the existing replay")
    export.add_argument("--output", type=Path, required=True)
    for command in (status, export):
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat, required=True)
    for command in (live, monitor, status, export):
        command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "watch":
            market = CAPACITY if args.gate == CAPACITY else Market(args.gate)
            report = watch(args.date, market, args.archive, args.output, os.environ.get("ESIOS_API_KEY"),
                           max_wait_seconds=args.max_wait_seconds, poll_seconds=args.poll_seconds, clock=now_utc)
            print(json.dumps({"output": str(args.output), "status": report["status"],
                              "coverage": report["coverage"], "attempts": len(report["attempts"])}))
            return 0 if report["status"] == "ready" else 2
        if args.command == "capture":
            token = os.environ.get("ESIOS_API_KEY")
            if not token:
                raise ValueError("Set ESIOS_API_KEY for the operator capture")
            receipt = capture(args.date, args.archive, token)
            print(json.dumps(receipt, allow_nan=False))
            expected = len(delivery_hours(args.date))
            complete = not receipt["rejected"] and all(value["hours"] == expected for value in receipt["accepted"].values())
            return 0 if complete else 2
        now = now_utc()
        receipts, hashes = archive_rows(args.archive, args.start, args.end, now)
        gates = gate_coverage(receipts, args.start, args.end, now)
        if args.command == "status":
            print(json.dumps({"as_of_utc": now.isoformat(), "archives": len(hashes), "vintages": len(receipts), "gates": gates}))
            return 2 if any(gate["state"] == "missed_coverage" for gate in gates) else 0
        if receipts.empty:
            raise ValueError("No verified forecast receipts for the requested range")
        output = args.output.resolve()
        if output.is_relative_to(args.archive.resolve()):
            raise ValueError("Write derived forecasts outside the immutable archive directory")
        csv = receipts[ARCHIVE_FIELDS].to_csv(index=False).encode()
        atomic_write(output, csv)
        print(json.dumps({"output": str(output), "sha256": fingerprint(csv), "vintages": len(receipts),
                          "archive_sha256": hashes, "gates": gates}))
        return 0
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
