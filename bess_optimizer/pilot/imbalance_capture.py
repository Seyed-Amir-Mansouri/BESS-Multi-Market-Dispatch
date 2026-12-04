"""Archive observed Spanish ESIOS imbalance prices for recovery pricing."""

import argparse
import json
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import pandas as pd

from bess_optimizer.market import MADRID

from .fundamental_capture import (
    ReceiptSeries, capture_series, fetch_indicator, fingerprint, json_bytes, now_utc, series_rows, verify_series,
)


PRICES = ("imbalance_up", "imbalance_down")
DELIVERY = "delivery_utc"
RECEIVED = "received_utc"
PERIOD = pd.Timedelta(minutes=15)
EXPORT = "imbalance-vintages.csv"


def midnight(day):
    return pd.Timestamp(datetime.combine(day, time.min, tzinfo=MADRID)).tz_convert("UTC")


def delivery_periods(day):
    return pd.date_range(midnight(day), midnight(day + timedelta(days=1)), freq=PERIOD, inclusive="left")


def imbalance_rows(payload, indicator, day, received):
    return series_rows(payload, indicator, delivery_periods(day), received,
                       timestamp_error="Non-quarter-hour, duplicate or out-of-day ESIOS imbalance timestamp",
                       value_error="Nonfinite ESIOS imbalance price")


IMBALANCE_SERIES = ReceiptSeries("esios_imbalance_capture", PRICES, "intervals", "No imbalance intervals in the response",
                                imbalance_rows)


def capture(day, directory, token, *, fetch=fetch_indicator, clock=now_utc):
    started = clock()
    if started < midnight(day + timedelta(days=1)):
        raise ValueError("Capture imbalance prices after the Spanish delivery day closes")
    return capture_series(day, directory, token, IMBALANCE_SERIES, started, fetch, clock)


def archive_rows(directory, start, end, now, *, before=None):
    if start > end:
        raise ValueError("Choose an ordered imbalance delivery-date window")
    rows, evidence = [], {}
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        for path in sorted((directory / day.isoformat()).glob("*.zip")):
            checked = verify_series(path, day, now, IMBALANCE_SERIES,
                                    started_at_or_after=midnight(day + timedelta(days=1)))
            visible = checked if before is None else [row for row in checked if row[1] < before]
            if visible:
                rows.extend(visible)
                evidence[path.relative_to(directory).as_posix()] = path.stem
    fields = [DELIVERY, RECEIVED, "indicator"]
    frame = pd.DataFrame(rows, columns=[*fields, "value"]).drop_duplicates()
    if frame.duplicated(fields).any():
        raise ValueError("Conflicting ESIOS imbalance prices share the delivery, receipt and direction")
    for name in (DELIVERY, RECEIVED):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    return frame, evidence


def paired_vintages(receipts):
    """Emit a new pair only when both directions are known and the pair changes."""
    data = (receipts.pivot(index=[DELIVERY, RECEIVED], columns="indicator", values="value")
            .reindex(columns=list(PRICES)).sort_index())
    paired = data.groupby(level=DELIVERY).ffill().dropna()
    previous = paired.groupby(level=DELIVERY).shift()
    return paired.loc[~paired.eq(previous).all(axis=1)].reset_index().rename_axis(columns=None)


def delivery_coverage(receipts, vintages, start, end):
    coverage = []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        expected = delivery_periods(day)
        paired = pd.DatetimeIndex(vintages.loc[vintages[DELIVERY].isin(expected), DELIVERY].unique())
        missing = expected.difference(paired)
        available = {name: int(receipts.loc[receipts["indicator"].eq(name) & receipts[DELIVERY].isin(expected),
                                            DELIVERY].nunique()) for name in PRICES}
        coverage.append({"date": day.isoformat(), "expected_quarters": len(expected), "paired_quarters": len(paired),
                         "direction_quarters": available, "missing_quarters_utc": [period.isoformat() for period in missing]})
    return coverage


def export_vintages(directory, start, end, output, now):
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write derived imbalance prices outside the immutable archive directory")
    if output.exists():
        raise ValueError("Choose a fresh imbalance export directory")
    receipts, evidence = archive_rows(directory, start, end, now)
    vintages = paired_vintages(receipts)
    if vintages.empty:
        raise ValueError("No complete imbalance price pairs are available in the requested archive")
    csv = vintages.to_csv(index=False, lineterminator="\n").encode()
    report = {"kind": "esios_imbalance_vintages", "output": str(output / EXPORT), "sha256": fingerprint(csv),
              "observed_vintages": len(vintages), "coverage": delivery_coverage(receipts, vintages, start, end),
              "archive_sha256": evidence}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "imbalance"
        staged.mkdir()
        (staged / EXPORT).write_bytes(csv)
        (staged / "evidence.json").write_bytes(json_bytes(report))
        staged.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("capture", help="Fetch and archive both ESIOS imbalance price directions")
    export = commands.add_parser("export", help="Verify and publish paired imbalance price vintages")
    export.add_argument("--output", type=Path, required=True)
    for command in (live, export):
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat, help="Defaults to the start delivery date")
        command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    end = args.end or args.start
    if end < args.start:
        parser.error("Choose an ordered imbalance delivery-date window")
    try:
        if args.command == "capture":
            token = os.environ.get("ESIOS_API_KEY")
            if not token:
                raise ValueError("Set ESIOS_API_KEY for the operator capture")
            if now_utc() < midnight(end + timedelta(days=1)):
                raise ValueError("Capture imbalance prices after every requested Spanish delivery day closes")
            complete = True
            for timestamp in pd.date_range(args.start, end):
                day = timestamp.date()
                receipt = capture(day, args.archive, token, clock=now_utc)
                expected = len(delivery_periods(day))
                complete &= not receipt["rejected"] and all(row["intervals"] == expected for row in receipt["accepted"].values())
                print(json.dumps(receipt, allow_nan=False), flush=True)
            return 0 if complete else 2
        report = export_vintages(args.archive, args.start, end, args.output, now_utc())
        print(json.dumps(report, allow_nan=False))
        return 2 if any(row["missing_quarters_utc"] for row in report["coverage"]) else 0
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
