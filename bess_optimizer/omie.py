"""Download and validate public OMIE auction results."""

import argparse
import csv
import hashlib
import json
import os
import re
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from datetime import date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .market import IDA_START, MADRID, Market

DOWNLOAD = "https://www.omie.es/en/file-download"
RETRY_STATUS = {429, 500, 502, 503, 504}
DECOUPLINGS = {
    (date(2025, 2, 1), Market.IDA1): (
        "https://www.nemo-committee.eu/assets/files/sidc-opscom-report-on-automatic-partial-decoupling-"
        "with-regards-to-the-intraday-auction-(ida1)-for-delivery-date-1-february-2025.pdf"
    ),
    (date(2026, 3, 20), Market.IDA1): (
        "https://www.nordpoolgroup.com/en/trading/Operational-Message-List/2026/03/"
        "sidc-intraday-auction-ida-partial-decoupling-20260319133400/"
    ),
}
VERIFIED_ESIOS_FALLBACKS = {(date(2023, 5, 28), Market.DAY_AHEAD): 600, (date(2024, 7, 24), Market.IDA3): 614}


@dataclass(frozen=True)
class Source:
    stem: str
    day: date
    market: Market
    version: int = 1

    @property
    def filename(self) -> str:
        session = "" if self.market is Market.DAY_AHEAD else self.market.session
        return f"{self.stem}_{self.day:%Y%m%d}{session}.{self.version}"

    @property
    def url(self) -> str:
        return DOWNLOAD + "?" + urlencode({"filename": self.filename, "parents": self.stem})


@dataclass(frozen=True)
class AuctionRow:
    delivery_date: date
    market: Market
    period: int
    delivery_utc: datetime
    duration_minutes: int
    status: str
    price_eur_mwh: Decimal | None
    cleared_buy_mw: Decimal | None
    cleared_sell_mw: Decimal | None
    volume_report_issued_at: str | None


def atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(payload)
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def download(source: Source, raw_dir: Path, refresh: bool) -> tuple[bytes | None, dict]:
    path = raw_dir / source.stem / source.filename
    cached = path.exists() and not refresh
    data = path.read_bytes() if cached else None
    if not cached:
        for attempt in range(3):
            try:
                with urlopen(Request(source.url, headers={"User-Agent": "BESS Optimizer/0.1"}), timeout=25) as response:
                    data = response.read()
                if data.lstrip().lower().startswith((b"<!doctype html", b"<html")):
                    raise ValueError(f"{source.filename} returned HTML")
                atomic_write(path, data)
                break
            except HTTPError as exc:
                if exc.code == 404:
                    path.unlink(missing_ok=True)
                    break
                if exc.code not in RETRY_STATUS or attempt == 2:
                    raise RuntimeError(f"{source.filename}: HTTP {exc.code}") from exc
            except (URLError, TimeoutError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"{source.filename}: network request failed") from exc
            time.sleep(2**attempt)
    return data, {
        "file": source.filename,
        "url": source.url,
        "status": "available" if data is not None else "not_found",
        "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
    }


def _body(data: bytes, header: bytes) -> list[list[str]]:
    lines = data.decode("latin-1").strip().splitlines()
    if lines == ["*"]:
        return []
    if not lines or lines[0] != header.decode() + ";" or lines[-1] != "*":
        raise ValueError(f"Invalid {header.decode()} file header or terminator")
    return [line.rstrip(";").split(";") for line in lines[1:-1]]


def _period(row: list[str], day: date) -> int:
    if date(*(int(value) for value in row[:3])) != day:
        raise ValueError(f"Unexpected delivery date in row {row[:4]}")
    return int(row[3])


def _decimal(value: str) -> Decimal:
    result = Decimal(value)
    if not result.is_finite():
        raise ValueError(f"Non-finite market value {value!r}")
    return result


def parse_prices(data: bytes, day: date, market: Market) -> dict[int, Decimal]:
    header = b"MARGINALPDBC" if market is Market.DAY_AHEAD else b"MARGINALPIBC"
    result = {}
    for row in _body(data, header):
        if len(row) != 6:
            raise ValueError(f"Invalid price row {row}")
        period = _period(row, day)
        if period in result:
            raise ValueError(f"Duplicate clearing price for period {period}")
        result[period] = _decimal(row[5])
    return result


def parse_cancellations(data: bytes, day: date, market: Market, *, has_prices: bool) -> set[int]:
    rows = _body(data, b"OMANULAINTRA")
    if not rows or len(rows[0]) not in {6, 7, 8}:
        raise ValueError("Invalid OMIE cancellation notice")
    periods = {_period(row, day) for row in rows[1:]}
    return periods if has_prices and periods else set(market.eligible_periods(day))


def parse_volumes(data: bytes, day: date, market: Market) -> tuple[dict, dict, str | None]:
    rows = list(csv.reader(data.decode("latin-1").splitlines(), delimiter=";"))
    header = next((row for row in rows if row[:2] == ["Total", "Pais"]), None)
    if header is None or not rows[0][0].endswith("Mercado de electricidad"):
        raise ValueError("Invalid OMIE volume report")
    if datetime.strptime(rows[0][3], "%d/%m/%Y").date() != day:
        raise ValueError("Unexpected delivery date in volume report")
    emitted = re.search(r"(\d{2}/\d{2}/\d{4})\s*-\s*(\d{2}:\d{2})", rows[0][1])
    issued_at = None
    if emitted:
        issued_at = datetime.strptime(" ".join(emitted.groups()), "%d/%m/%Y %H:%M")
        issued_at = issued_at.replace(tzinfo=MADRID).isoformat()
    limit = len(market.periods(day))
    volumes = []
    for side in ("Total Compras", "Total Ventas"):
        matches = [row for row in rows if row[:2] == [side, "ES"]]
        if len(matches) != 1 or len(matches[0]) != len(header):
            raise ValueError(f"Missing or invalid ES {side} volume row")
        volumes.append({
            i: _decimal(value.replace(".", "").replace(",", "."))
            for i, value in enumerate(matches[0][2 : 2 + limit], start=1) if value
        })
    return volumes[0], volumes[1], issued_at


def esios_prices(token: str, indicator: int, day: date, market: Market, data_dir: Path, refresh: bool):
    from .fundamentals import esios_series

    values = esios_series(token, market.value, indicator, day, day, data_dir, refresh, geography=3)
    by_interval = {}
    for row in values:
        start = row["delivery_utc"].replace(minute=0, second=0, microsecond=0)
        by_interval.setdefault(start, set()).add(_decimal(str(row["value"])))
    expected = market.eligible_periods(day)
    if set(by_interval) != set(expected.values()) or any(len(prices) != 1 for prices in by_interval.values()):
        raise ValueError("ESIOS fallback does not match the original hourly auction products")
    return {period: next(iter(by_interval[stamp])) for period, stamp in expected.items()}


def load_auction(day: date, market: Market, raw_dir: Path, refresh: bool) -> tuple[list[AuctionRow], list[dict]]:
    sources = [
        Source("marginalpdbc" if market is Market.DAY_AHEAD else "marginalpibc", day, market),
        Source("pdbc_tot" if market is Market.DAY_AHEAD else "pibci_tot", day, market),
    ]
    if market is not Market.DAY_AHEAD:
        sources.append(Source("omanulaintra", day, market))
    downloads = [download(source, raw_dir, refresh) for source in sources]
    if downloads[0][0] is None:
        # The public archive can replace version one with a revised clearing file.
        for version in (2, 3):
            revised = download(replace(sources[0], version=version), raw_dir, refresh)
            if revised[0] is not None:
                downloads[0] = revised
                break
    files = [payload for payload, _ in downloads]
    periods = market.eligible_periods(day)
    try:
        prices = parse_prices(files[0], day, market) if files[0] else {}
        buy, sell, issued_at = parse_volumes(files[1], day, market) if files[1] else ({}, {}, None)
        cancelled = (parse_cancellations(files[2], day, market, has_prices=bool(prices))
                     if len(files) == 3 and files[2] else set())
        external_notice = DECOUPLINGS.get((day, market))
        if external_notice and not prices:
            cancelled = set(periods)
            downloads.append((None, {"file": None, "url": external_notice, "status": "decoupled", "sha256": None}))
        indicator = VERIFIED_ESIOS_FALLBACKS.get((day, market))
        token = os.environ.get("ESIOS_API_KEY")
        if not prices and not cancelled and indicator and token:
            data_dir = raw_dir.parent.parent
            prices = esios_prices(token, indicator, day, market, data_dir, refresh)
            source = data_dir / "raw" / "esios" / f"{indicator}_{day}_{day}.json"
            downloads.append((None, {
                "file": source.name, "url": f"https://api.esios.ree.es/indicators/{indicator}",
                "status": "historical_price_fallback", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }))
        if set(prices).difference(periods) or cancelled.difference(periods):
            raise ValueError("Auction results contain periods outside the auction horizon")
    except (ValueError, ArithmeticError) as exc:
        raise ValueError(f"{day} {market}: {exc}") from exc
    duration = int(market.duration(day).total_seconds() // 60)
    return [
        AuctionRow(day, market, period, stamp, duration,
                   "cancelled" if period in cancelled else "cleared" if period in prices else "missing",
                   None if period in cancelled else prices.get(period),
                   None if period in cancelled else buy.get(period),
                   None if period in cancelled else sell.get(period), issued_at)
        for period, stamp in periods.items()
    ], [entry for _, entry in downloads]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True, help="Inclusive delivery date")
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    if args.end < args.start or not 1 <= args.workers <= 12:
        parser.error("Use an ordered date range and between 1 and 12 workers")
    tasks = [
        (day, market, args.output / "raw" / "omie", args.refresh)
        for offset in range((args.end - args.start).days + 1)
        for day in [args.start + timedelta(days=offset)]
        for market in Market
        if day >= IDA_START or market is Market.DAY_AHEAD
    ]
    import io
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(AuctionRow.__dataclass_fields__))
    writer.writeheader()
    sources = []
    missing = cancelled = cleared = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rows, manifest in pool.map(lambda task: load_auction(*task), tasks):
            writer.writerows(asdict(row) for row in rows)
            missing += sum(row.status == "missing" for row in rows)
            cleared += sum(row.status == "cleared" for row in rows)
            cancelled += sum(row.status == "cancelled" for row in rows)
            sources.extend(manifest)
    label = f"{args.start}_{args.end}"
    path = args.output / f"omie_{label}.csv"
    atomic_write(path, output.getvalue().encode("utf-8"))
    atomic_write(path.with_suffix(".manifest.json"), json.dumps(sources, indent=2).encode("utf-8"))
    print(f"{path}: {cleared:,} cleared, {cancelled:,} cancelled, {missing:,} missing periods")


if __name__ == "__main__":
    main()
