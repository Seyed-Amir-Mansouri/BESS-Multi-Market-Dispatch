"""Archive observed public aFRR capacity and activation inputs from ESIOS."""

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES, SERIES
from bess_optimizer.market import MADRID, afrr_capacity_times

from .fundamental_capture import (
    ReceiptSeries, capture_series, fetch_indicator_id, fingerprint, json_bytes, now_utc, series_rows, verify_series,
)
from .imbalance_capture import DELIVERY, RECEIVED, delivery_periods, midnight
from .schedule import utc_timestamp


SUPPLY = ("afrr_reserve_up_mw", "afrr_reserve_down_mw")
CALLS = ("afrr_activation_up_mwh", "afrr_activation_down_mwh")
ENERGY_PRICES = ("afrr_energy_up_price", "afrr_energy_down_price")
ACTIVATION = (*SUPPLY, *CALLS)
SYSTEM = (*CAPACITY_PRICES, *ACTIVATION, *ENERGY_PRICES)
PRICE_VINTAGES = "reserve-price-vintages.csv"
ACTIVATION_VINTAGES = "activation-vintages.csv"
SYSTEM_PROFILE = "system-profile.csv"


def read_afrr_rows(payload, name, day, received):
    rows = series_rows(payload, name, delivery_periods(day), received, indicator_id=SERIES[name],
                       timestamp_error="Non-quarter-hour, duplicate or out-of-day ESIOS aFRR timestamp",
                       value_error="Nonfinite ESIOS aFRR value")
    if name in ACTIVATION and any(row[-1] < 0 for row in rows):
        raise ValueError(f"{name} must be a nonnegative market volume")
    return rows


AFRR_SERIES = {
    "capacity": ReceiptSeries("esios_afrr_capacity_capture", (*CAPACITY_PRICES, *SUPPLY), "intervals",
                              "No capacity quarters in the response", read_afrr_rows),
    "activation": ReceiptSeries("esios_afrr_activation_capture", (*CALLS, *ENERGY_PRICES), "intervals",
                                "No activation quarters in the response", read_afrr_rows),
}


def first_observation(kind, day):
    if kind == "capacity":
        return pd.Timestamp(afrr_capacity_times(day)[1]).tz_convert("UTC")
    return midnight(day + timedelta(days=1))


def fetch_afrr(name, day, token):
    return fetch_indicator_id(SERIES[name], day, token)


def capture(kind, day, directory, token, *, fetch=fetch_afrr, clock=now_utc):
    started = clock()
    if started < first_observation(kind, day):
        raise ValueError(f"Capture aFRR {kind} after {first_observation(kind, day).isoformat()}")
    return capture_series(day, directory / kind, token, AFRR_SERIES[kind], started, fetch, clock)


def archive_rows(directory, start, end, now, before, *, kinds=tuple(AFRR_SERIES)):
    if start > end:
        raise ValueError("Choose an ordered aFRR delivery-date range")
    evidence, rows = {}, []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        for kind in kinds:
            series = AFRR_SERIES[kind]
            folder = directory / kind / day.isoformat()
            for path in sorted(folder.glob("*.zip")):
                checked = verify_series(path, day, now, series, started_at_or_after=first_observation(kind, day))
                visible = [row for row in checked if row[1] < before]
                if visible:
                    rows.extend(visible)
                    evidence[path.relative_to(directory).as_posix()] = path.stem
    fields = [DELIVERY, RECEIVED, "indicator"]
    frame = pd.DataFrame(rows, columns=[*fields, "value"]).drop_duplicates()
    if frame.duplicated(fields).any():
        raise ValueError("Conflicting aFRR values share the delivery quarter, indicator and receipt time")
    for name in (DELIVERY, RECEIVED):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    return frame, evidence


def observed_values(rows):
    values = (rows.pivot(index=[DELIVERY, RECEIVED], columns="indicator", values="value")
              .reindex(columns=list(SYSTEM)).sort_index())
    return values.groupby(level=DELIVERY).ffill()


def changed_vintages(values, fields):
    known = values[list(fields)].dropna()
    previous = known.groupby(level=DELIVERY).shift()
    return known.loc[~known.eq(previous).all(axis=1)].reset_index().rename_axis(columns=None)


def system_profile(latest):
    complete = latest[[*CAPACITY_PRICES, *ACTIVATION]].notna().all(axis=1)
    for call, supply, price in zip(CALLS, SUPPLY, ENERGY_PRICES, strict=True):
        active = latest[call].gt(0)
        complete &= ~active | (latest[supply].gt(0) & latest[price].notna())
    return latest.loc[complete, list(SYSTEM)].reset_index().rename_axis(columns=None)


def export_vintages(directory, start, end, output, now, before):
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write derived aFRR inputs outside the immutable archive directory")
    if output.exists():
        raise ValueError("Choose a fresh aFRR export directory")
    if before > now:
        raise ValueError("The export snapshot cannot be in the future")
    rows, evidence = archive_rows(directory, start, end, now, before)
    if rows.empty:
        raise ValueError("No verified public aFRR receipts are available at the export snapshot")
    visible = observed_values(rows)
    prices = changed_vintages(visible, CAPACITY_PRICES)
    activation = changed_vintages(visible, ACTIVATION)
    settlement = system_profile(visible.groupby(level=DELIVERY).tail(1))
    products = {PRICE_VINTAGES: prices, ACTIVATION_VINTAGES: activation, SYSTEM_PROFILE: settlement}
    quarters = rows[DELIVERY].dt.tz_convert(MADRID).dt.date
    coverage = []
    for timestamp in pd.date_range(start, end):
        day = timestamp.date()
        expected = delivery_periods(day)
        valid = expected.intersection(settlement[DELIVERY])
        captured = rows.loc[quarters.eq(day)].groupby("indicator")[DELIVERY].nunique()
        coverage.append({"date": day.isoformat(), "expected_quarters": len(expected),
                         "direction_quarters": {name: int(captured.get(name, 0)) for name in SYSTEM},
                         "capacity_price_quarters": int(expected.intersection(prices[DELIVERY]).size),
                         "activation_history_quarters": int(expected.intersection(activation[DELIVERY]).size),
                         "system_profile_quarters": len(valid),
                         "missing_system_quarters_utc": [stamp.isoformat() for stamp in expected.difference(valid)]})
    blobs = {name: frame.to_csv(index=False, lineterminator="\n").encode() for name, frame in products.items()}
    report = {"kind": "esios_afrr_market_history", "snapshot_utc": before.isoformat(), "directory": str(output),
              "files_sha256": {name: fingerprint(data) for name, data in blobs.items()},
              "archive_sha256": evidence, "coverage": coverage}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "afrr"
        staged.mkdir()
        for name, data in blobs.items():
            (staged / name).write_bytes(data)
        (staged / "evidence.json").write_bytes(json_bytes(report))
        staged.rename(output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("capture", help="Fetch original capacity or activation responses")
    live.add_argument("--kind", choices=tuple(AFRR_SERIES), required=True)
    export = commands.add_parser("export", help="Publish verified model, protection and public system inputs")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--as-of", help="Optional UTC-offset snapshot for verified receipts")
    for command in (live, export):
        command.add_argument("--start", type=date.fromisoformat, required=True)
        command.add_argument("--end", type=date.fromisoformat)
        command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    end = args.end or args.start
    if end < args.start:
        parser.error("Choose an ordered aFRR delivery-date range")
    try:
        if args.command == "capture":
            token = os.environ.get("ESIOS_API_KEY")
            if not token:
                raise ValueError("Set ESIOS_API_KEY for the operator capture")
            if now_utc() < first_observation(args.kind, end):
                raise ValueError("The requested aFRR delivery window is too early for capture")
            complete = True
            for timestamp in pd.date_range(args.start, end):
                day = timestamp.date()
                receipt = capture(args.kind, day, args.archive, token, clock=now_utc)
                expected = len(delivery_periods(day))
                complete &= not receipt["rejected"] and all(row["intervals"] == expected for row in receipt["accepted"].values())
                print(json.dumps(receipt, allow_nan=False), flush=True)
            return 0 if complete else 2
        now = now_utc()
        report = export_vintages(args.archive, args.start, end, args.output, now, utc_timestamp(args.as_of) if args.as_of else now)
        print(json.dumps(report, allow_nan=False))
        return 2 if any(row["missing_system_quarters_utc"] for row in report["coverage"]) else 0
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
