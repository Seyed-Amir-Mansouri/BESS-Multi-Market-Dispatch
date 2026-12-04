"""Capture and verify timestamped OMIE day-ahead and intraday auction results."""

import argparse
import csv
import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import pandas as pd

from bess_optimizer.market import IDA_START, MADRID, Market
from bess_optimizer.omie import AuctionRow, Source, atomic_write, parse_cancellations, parse_prices, parse_volumes

from .fundamental_capture import fingerprint, json_bytes, now_utc
from .schedule import utc_timestamp


MAX_FILE_BYTES = 1024 * 1024
MANIFEST = "receipt.json"
VINTAGES = "auction-vintages.csv"
EXPORT_FIELDS = [*AuctionRow.__dataclass_fields__, "received_utc", "report_vintage"]


def sources(day, market, versions):
    stems = ({"prices": "marginalpdbc", "volume": "pdbc_tot"} if market == Market.DAY_AHEAD else
             {"prices": "marginalpibc", "volume": "pibci_tot", "cancellation": "omanulaintra"})
    return {role: Source(stem, day, market, versions[role]) for role, stem in stems.items()}


def fetch_result(source):
    request = Request(source.url, headers={"User-Agent": "BESS Optimizer/0.1", "Cache-Control": "no-cache"})
    try:
        with urlopen(request, timeout=20) as response:
            data = response.read(MAX_FILE_BYTES + 1)
    except HTTPError as exc:
        if exc.code == 404:
            return None
        raise ValueError(f"{source.filename}: OMIE HTTP {exc.code}") from None
    except (URLError, TimeoutError, OSError):
        raise ValueError(f"{source.filename}: OMIE request failed") from None
    if not data or len(data) > MAX_FILE_BYTES or data.lstrip().startswith(b"<"):
        raise ValueError(f"{source.filename}: invalid OMIE response body")
    return data


def local_issue(timestamp):
    stamp = pd.Timestamp(timestamp).tz_localize(None).tz_localize(MADRID, ambiguous="NaT", nonexistent="NaT")
    if pd.isna(stamp):
        raise ValueError("The OMIE source issue time is ambiguous or invalid in Madrid")
    return stamp


def cancellation_details(payload, day, market):
    cancelled = parse_cancellations(payload, day, market, has_prices=True)
    fields = payload.splitlines()[1].decode("ascii").strip().rstrip(";").split(";")
    values = [int(field) for field in fields[:6]]
    if len(values) != 6 or values[5] != int(market.session):
        raise ValueError("The OMIE cancellation notice names a different auction")
    return cancelled, local_issue(datetime(*values[:5]))


def normalize(day, market, raw, receipt_times):
    periods = market.eligible_periods(day)
    gate = pd.Timestamp(market.auction_gate(day))
    prices = parse_prices(raw["prices"], day, market) if "prices" in raw else {}
    cancelled, issued = set(), {}
    if "cancellation" in raw:
        cancelled, issued["cancellation"] = cancellation_details(raw["cancellation"], day, market)
    if cancelled.difference(periods) or set(prices).difference(periods) or set(prices) & cancelled:
        raise ValueError("OMIE prices and cancellations disagree with the auction products")
    if "cancellation" in raw and "prices" in raw and not prices:
        # OMIE can list a period in the notice and publish an explicitly empty price file for the cancelled auction.
        cancelled = set(periods)
    cleared = set(periods) - cancelled
    if set(prices) != cleared or (cleared and "volume" not in raw):
        raise ValueError("OMIE has no complete price and volume clearing or cancellation evidence")
    buy, sell = {}, {}
    if "volume" in raw:
        if market != Market.DAY_AHEAD:
            first = raw["volume"].splitlines()[0].decode("latin-1")
            session = re.search(r"Sesión\s*-\s*N[º°]\s*(\d+)", first, re.IGNORECASE)
            if not session or int(session[1]) != int(market.session):
                raise ValueError("The OMIE volume report names a different auction")
        buy, sell, volume_issue = parse_volumes(raw["volume"], day, market)
        if volume_issue is None:
            raise ValueError("The OMIE volume report needs its original issue time")
        issued["volume"] = local_issue(volume_issue)
        if any(not cleared.issubset(values) or any(values[period] < 0 for period in cleared)
               for values in (buy, sell)):
            raise ValueError("OMIE has incomplete or invalid Spanish clearing volumes")
    if any(stamp > receipt_times[role] for role, stamp in issued.items()):
        raise ValueError("An OMIE source claims an issue time later than its receipt")
    available = max(receipt_times.values())
    duration = int(market.duration(day).total_seconds() // 60)
    rows = []
    for period, stamp in periods.items():
        published = issued["cancellation"] if period in cancelled else issued["volume"]
        row = AuctionRow(day, market, period, stamp, duration, "cancelled" if period in cancelled else "cleared",
                         prices.get(period), buy.get(period) if period in cleared else None,
                         sell.get(period) if period in cleared else None, published.isoformat())
        rows.append({**asdict(row), "received_utc": available.isoformat()})
    summary = {"eligible_products": len(rows), "cleared_products": len(cleared), "cancelled_products": len(cancelled),
               "available_utc": available.isoformat(), "source_issue_utc": {role: stamp.tz_convert("UTC").isoformat()
                                                                          for role, stamp in issued.items()},
               "source_issue_before_gate": sorted(role for role, stamp in issued.items() if stamp < gate)}
    return rows, summary


def capture(day, market, directory, versions, *, fetch=fetch_result, clock=now_utc):
    start = clock()
    if (market != Market.DAY_AHEAD and day < IDA_START) or start < market.auction_gate(day):
        raise ValueError("Capture a supported OMIE auction after its gate has closed")
    requests = sources(day, market, versions)
    if any(source.version < 1 for source in requests.values()):
        raise ValueError("OMIE file versions must be positive integers")

    def request(source):
        body = fetch(source)
        return body, clock()

    raw, receipt_times, files = {}, {}, {}
    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        pending = {role: pool.submit(request, source) for role, source in requests.items()}
        for role, source in requests.items():
            body, stamp = pending[role].result()
            files[role] = {"filename": source.filename, "version": source.version, "url": source.url,
                           "received_utc": stamp.isoformat(), "sha256": fingerprint(body) if body is not None else None}
            receipt_times[role] = stamp
            if body is not None:
                raw[role] = body
    completed = clock()
    if any(not start <= stamp <= completed for stamp in receipt_times.values()):
        raise ValueError("The OMIE capture clock moved backwards")
    _, summary = normalize(day, market, raw, receipt_times)
    receipt = {"schema": 1, "kind": "omie_auction_capture", "date": day.isoformat(), "market": market.value,
               "started_utc": start.isoformat(), "completed_utc": completed.isoformat(), "files": files, **summary}
    encoded = BytesIO()
    with ZipFile(encoded, "w") as archive:
        archive.writestr(ZipInfo(MANIFEST), json_bytes(receipt), compress_type=ZIP_DEFLATED)
        for role, body in sorted(raw.items()):
            archive.writestr(ZipInfo(files[role]["filename"]), body, compress_type=ZIP_DEFLATED)
    payload = encoded.getvalue()
    target = directory / day.isoformat() / market.value / f"{fingerprint(payload)}.zip"
    atomic_write(target, payload)
    return {**receipt, "archive": str(target), "archive_sha256": target.stem}


def verify_capture(path, day, market, now):
    payload = path.read_bytes()
    if fingerprint(payload) != path.stem:
        raise ValueError(f"{path.name}: the capture checksum differs from its filename")
    with ZipFile(BytesIO(payload)) as archive:
        entries = archive.infolist()
        if len(entries) != len(set(archive.namelist())) or any(entry.file_size > MAX_FILE_BYTES for entry in entries):
            raise ValueError(f"{path.name}: invalid OMIE receipt archive contents")
        receipt = json.loads(archive.read(MANIFEST))
        if (receipt["kind"], receipt["schema"], receipt["date"], receipt["market"]) != (
                "omie_auction_capture", 1, day.isoformat(), market.value):
            raise ValueError(f"{path.name}: invalid OMIE receipt day or market")
        if market != Market.DAY_AHEAD and day < IDA_START:
            raise ValueError(f"{path.name}: IDA precedes the supported OMIE auction calendar")
        started = utc_timestamp(receipt["started_utc"])
        completed = utc_timestamp(receipt["completed_utc"])
        if not market.auction_gate(day) <= started <= completed <= now:
            raise ValueError(f"{path.name}: invalid OMIE capture chronology")
        files = receipt["files"]
        expected = sources(day, market, {role: row["version"] for role, row in files.items()})
        if set(files) != set(expected):
            raise ValueError(f"{path.name}: invalid OMIE source list")
        raw, times, members = {}, {}, {MANIFEST}
        for role, source in expected.items():
            info = files[role]
            stamp = utc_timestamp(info["received_utc"])
            if (source.version < 1 or info["filename"] != source.filename or info["url"] != source.url
                    or not started <= stamp <= completed):
                raise ValueError(f"{path.name}: invalid OMIE source receipt for {role}")
            times[role] = stamp
            if info["sha256"] is not None:
                body = archive.read(source.filename)
                if fingerprint(body) != info["sha256"]:
                    raise ValueError(f"{path.name}: OMIE source checksum failed for {role}")
                raw[role] = body
                members.add(source.filename)
        if members != set(archive.namelist()):
            raise ValueError(f"{path.name}: unexpected files in OMIE capture")
    rows, summary = normalize(day, market, raw, times)
    if any(receipt[name] != value for name, value in summary.items()):
        raise ValueError(f"{path.name}: normalized auction evidence differs from its receipt")
    return rows, summary


def observed_vintages(directory, first, last, markets, now, *, before=None):
    """Rebuild complete report vintages from verified raw receipts."""
    if first > last:
        raise ValueError("Choose an ordered OMIE delivery-date range")
    hashes, snapshots, uncovered, timing_warnings = {}, {}, [], []
    for timestamp in pd.date_range(first, last):
        day = timestamp.date()
        for market in markets:
            folder = directory / day.isoformat() / market.value
            observed = False
            for path in sorted(folder.glob("*.zip")):
                rows, summary = verify_capture(path, day, market, now)
                if before is not None and utc_timestamp(summary["available_utc"]) >= before:
                    continue
                observed = True
                hashes[path.relative_to(directory).as_posix()] = path.stem
                if summary["source_issue_before_gate"]:
                    timing_warnings.append({"date": day.isoformat(), "market": market.value, "archive_sha256": path.stem,
                                            "sources": summary["source_issue_before_gate"]})
                identity = fingerprint(json_bytes([{key: str(value) for key, value in row.items()
                                                    if key != "received_utc"} for row in rows]))
                if identity not in snapshots or utc_timestamp(rows[0]["received_utc"]) < utc_timestamp(snapshots[identity][0]["received_utc"]):
                    snapshots[identity] = [{**row, "report_vintage": identity} for row in rows]
            if not observed:
                uncovered.append({"date": day.isoformat(), "market": market.value})
    vintages = sorted(snapshots.values(), key=lambda rows: (rows[0]["delivery_date"], rows[0]["market"],
                                                           utc_timestamp(rows[0]["received_utc"]), rows[0]["report_vintage"]))
    return vintages, {"archive_sha256": hashes, "uncovered": uncovered, "source_timing_warnings": timing_warnings}


def export_vintages(directory, first, last, markets, output, now):
    if output.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Write derived OMIE vintages outside the raw receipt archive")
    if output.exists():
        raise ValueError("Choose a fresh output directory for each verified OMIE export")
    vintages, evidence = observed_vintages(directory, first, last, markets, now)
    if not vintages:
        raise ValueError("No verified auction receipts for the requested OMIE coverage")
    buffer = StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=EXPORT_FIELDS, lineterminator="\n")
    writer.writeheader()
    for group in vintages:
        writer.writerows(group)
    content = buffer.getvalue().encode()
    result = {"output": str(output / VINTAGES), "sha256": fingerprint(content), "vintages": len(vintages), **evidence}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "export"
        staged.mkdir()
        (staged / VINTAGES).write_bytes(content)
        (staged / "evidence.json").write_bytes(json_bytes(result))
        staged.rename(output)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    download = commands.add_parser("capture", help="Archive the original public clearing files and receipt times")
    download.add_argument("--date", type=date.fromisoformat, required=True)
    download.add_argument("--market", choices=tuple(Market), required=True)
    for role in ("price", "volume", "cancellation"):
        download.add_argument(f"--{role}-version", type=int, default=1)
    export = commands.add_parser("export", help="Verify receipts and export normalized auction vintages")
    export.add_argument("--start", type=date.fromisoformat, required=True)
    export.add_argument("--end", type=date.fromisoformat, required=True)
    export.add_argument("--markets", nargs="+", choices=tuple(Market), default=[Market.DAY_AHEAD])
    export.add_argument("--output", type=Path, required=True, help="Fresh directory for vintages and evidence")
    for command in (download, export):
        command.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "capture":
            versions = {"prices": args.price_version, "volume": args.volume_version, "cancellation": args.cancellation_version}
            result = capture(args.date, Market(args.market), args.archive, versions, clock=now_utc)
        else:
            markets = tuple(dict.fromkeys(Market(name) for name in args.markets))
            result = export_vintages(args.archive, args.start, args.end, markets, args.output, now_utc())
        print(json.dumps(result, allow_nan=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
