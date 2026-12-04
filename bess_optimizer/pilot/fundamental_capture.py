"""Capture point-in-time ESIOS fundamentals and audit market-gate coverage."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from hashlib import sha256
from io import BytesIO
from pathlib import Path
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
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    query = urlencode({"start_date": timeline[0].isoformat(),
                       "end_date": (timeline[-1] + pd.Timedelta(Market.DAY_AHEAD.duration(day)) - pd.Timedelta(seconds=1)).isoformat(),
                       "geo_ids[]": GEOGRAPHY})
    request = Request(f"{ESIOS_BASE}{INDICATORS[indicator]}?{query}", headers={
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


def indicator_rows(payload, indicator, day, received):
    source = json.loads(payload)["indicator"]
    if source["id"] != INDICATORS[indicator]:
        raise ValueError("Unexpected ESIOS indicator ID")
    expected = delivery_hours(day)
    seen, rows = set(), []
    for row in source["values"]:
        if row["geo_id"] != GEOGRAPHY:
            continue
        stamp = utc_timestamp(row["datetime_utc"])
        if stamp not in expected or stamp in seen:
            raise ValueError("Nonhourly, duplicate or out-of-day ESIOS delivery timestamp")
        seen.add(stamp)
        if row["value"] is None:
            continue
        value = float(row["value"])
        if not np.isfinite(value):
            raise ValueError("Nonfinite ESIOS forecast")
        rows.append((stamp, received, indicator, value))
    return rows


def capture(day, directory, token, *, fetch=fetch_indicator, clock=now_utc):
    """Keep useful on-time responses even if a different feed fails."""
    started = clock()
    final_gate = cutoff(day, Market.IDA3)
    if started >= final_gate:
        raise ValueError("The final fundamental forecast gate has already closed for this date")

    def request(indicator):
        payload = fetch(indicator, day, token)
        received = clock()
        if received < started:
            raise ValueError("The capture clock moved backwards")
        if received >= final_gate:
            raise ValueError("Response arrived after the final forecast gate")
        rows = indicator_rows(payload, indicator, day, received)
        return payload, received, len(rows)

    raw, accepted, rejected = {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(FUNDAMENTALS)) as pool:
        futures = {pool.submit(request, name): name for name in FUNDAMENTALS}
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
                    accepted[name] = {"received_utc": received.isoformat(), "hours": count, "sha256": fingerprint(body)}
                    raw[name] = body
                else:
                    rejected[name] = "No forecast hours in the response"
    completed = clock()
    if completed < started or any(completed < utc_timestamp(record["received_utc"]) for record in accepted.values()):
        raise ValueError("The capture clock moved backwards")
    receipt = {"schema_version": 1, "kind": "esios_fundamental_capture", "delivery_date": day.isoformat(),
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
    payload = path.read_bytes()
    if fingerprint(payload) != path.stem:
        raise ValueError(f"{path.name}: the capture checksum differs from its filename")
    with ZipFile(BytesIO(payload)) as archive:
        receipt = json.loads(archive.read("receipt.json"))
        accepted, failed = set(receipt["accepted"]), set(receipt["rejected"])
        names = {"receipt.json", *(f"{name}.json" for name in accepted)}
        if (receipt["kind"] != "esios_fundamental_capture" or receipt["schema_version"] != 1
                or receipt["delivery_date"] != day.isoformat() or receipt["geo_id"] != GEOGRAPHY
                or not accepted or accepted & failed or (accepted | failed) != set(FUNDAMENTALS)
                or set(archive.namelist()) != names or len(archive.namelist()) != len(names)):
            raise ValueError(f"{path.name}: invalid capture day or indicator evidence")
        started = utc_timestamp(receipt["started_utc"])
        completed = utc_timestamp(receipt["completed_utc"])
        if not started <= completed <= now or started >= cutoff(day, Market.IDA3):
            raise ValueError(f"{path.name}: invalid capture chronology")
        rows = []
        for name, info in receipt["accepted"].items():
            raw = archive.read(f"{name}.json")
            received = utc_timestamp(info["received_utc"])
            if (not started <= received <= completed or received >= cutoff(day, Market.IDA3)
                    or fingerprint(raw) != info["sha256"]):
                raise ValueError(f"{path.name}: invalid source receipt for {name}")
            selected = indicator_rows(raw, name, day, received)
            if not selected or len(selected) != info["hours"]:
                raise ValueError(f"{path.name}: normalized {name} rows differ from receipt")
            rows.extend(selected)
    return rows


def archive_rows(directory, start, end, now):
    """Verify every selected archive and return the replay's normalized receipts."""
    if end < start:
        raise ValueError("Choose an ordered delivery-date window")
    hashes, rows = {}, []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        for path in sorted((directory / day.isoformat()).glob("*.zip")):
            rows.extend(verify_capture(path, day, now))
            hashes[str(path.relative_to(directory))] = path.stem
    frame = pd.DataFrame(rows, columns=ARCHIVE_FIELDS)
    for column in (DELIVERY_HOUR, RECEIVED):
        frame[column] = pd.to_datetime(frame[column], utc=True).astype("datetime64[ns, UTC]")
    key = [DELIVERY_HOUR, RECEIVED, "indicator"]
    frame = frame.drop_duplicates()
    if frame.duplicated(key).any():
        raise ValueError("Conflicting forecasts share the same delivery hour, receipt and indicator")
    return frame.sort_values([RECEIVED, DELIVERY_HOUR, "indicator"]).reset_index(drop=True), hashes


def gate_coverage(receipts, start, end, now):
    records = []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        for market in GATES:
            gate = cutoff(day, market)
            if market == Market.IDA3:
                hours = pd.DatetimeIndex(Market.IDA3.eligible_periods(day).values()).floor("h").unique()
            else:
                hours = delivery_hours(day)
            snapshot = pd.DataFrame({"delivery_utc": hours})
            selected = as_of_fundamentals(snapshot, receipts, pd.Series(gate, index=snapshot.index))
            counts = {name: int(selected[name].count()) for name in FUNDAMENTALS}
            ready = all(count == len(hours) for count in counts.values())
            missing = {name: selected.loc[selected[name].isna(), "delivery_utc"].map(pd.Timestamp.isoformat).tolist()
                       for name in FUNDAMENTALS if counts[name] < len(hours)}
            state = "ready" if ready else "awaiting_receipts" if now < gate else "missed_coverage"
            records.append({"date": day.isoformat(), "market": str(market), "gate_utc": gate.isoformat(), "state": state,
                            "required_hours": len(hours), "available_hours": counts, "missing_hours_utc": missing})
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("capture", help="Fetch fresh ESIOS values and preserve their receipt times")
    live.add_argument("--date", type=date.fromisoformat, required=True)
    status = commands.add_parser("status", help="Review archived hours available for each decision gate")
    export = commands.add_parser("export", help="Publish normalized fundamental vintages for the existing replay")
    export.add_argument("--output", type=Path, required=True)
    for command in (status, export):
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat, required=True)
    for command in (live, status, export):
        command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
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
