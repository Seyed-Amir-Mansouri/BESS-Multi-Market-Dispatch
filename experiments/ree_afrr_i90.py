"""Read aFRR capacity awards and activation volumes from REE's public I90DIA archive."""

import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import DIRECTIONS, fetch_archive, read_closing
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.pilot.fundamental_capture import now_utc
from bess_optimizer.pilot.imbalance_capture import midnight
from bess_optimizer.pilot.afrr_capture import SUPPLY


ARCHIVE_ID = 34
MONTHS = ("enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre")
INITIAL = "I90DIA05"


def development_dates(start, end):
    """Keep the original collection cutoff without importing other trading workflows."""
    if not start <= end < date(2026, 12, 1):
        raise ValueError("Use ordered historical development dates before the registered study reservations")


def daily_table(day, archive, table):
    name = f"{table}_{day:%Y%m%d}.csv"
    with ZipFile(archive) as book:
        if book.namelist().count(name) != 1 or book.getinfo(name).file_size > 1_000_000:
            raise ValueError(f"{day}: expected one daily {table} table")
        return list(csv.reader(book.read(name).decode("cp1252").splitlines(), delimiter=";"))


def dated_periods(rows, first, day, timeline, units):
    label = f"{day.day:02d}-{MONTHS[day.month - 1]}-{day.year}"
    expected = [str(n) for n in range(1, len(timeline) + 1)]
    return (rows[2][first:] == expected and rows[0][first:] == [units] * len(timeline)
            and [value.lower() for value in rows[1][first:]] == [label] * len(timeline))


def provider_values(rows, first, day, timeline):
    if any(len(row) != first + len(timeline) or row[0] not in DIRECTIONS or not row[1] for row in rows[3:]):
        raise ValueError(f"{day}: malformed I90 provider rows")
    fields = [(DIRECTIONS[row[0]], row[1]) for row in rows[3:]]
    providers = pd.MultiIndex.from_tuples(fields, names=["direction", "provider"])
    values = np.array([[float(value.replace(",", ".")) for value in row[first:]] for row in rows[3:]])
    if not providers.is_unique or set(providers.get_level_values("direction")) != {"up", "down"} or not np.isfinite(values).all() or (values < 0.).any():
        raise ValueError(f"{day}: incomplete, duplicate or invalid I90 provider data")
    return pd.DataFrame(values, index=providers, columns=timeline)


def reserve_awards(day, archive):
    """Sum the original award by delivery interval and direction, in MW."""
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day), name="delivery_utc")
    rows = daily_table(day, archive, INITIAL)
    if len(rows) <= 3 or rows[2][:3] != ["Sentido", "Participante del Mercado", "Tipo Oferta"]:
        raise ValueError(f"{day}: unrecognized I90 reserve award header")
    first = rows[2].index("1") if "1" in rows[2] else -1
    if first not in (3, 4) or not dated_periods(rows, first, day, timeline, "MW") or any(row[2:3] != ["6"] for row in rows[3:]):
        raise ValueError(f"{day}: invalid initial reserve award date, periods, units or rows")
    by_side = provider_values(rows, first, day, timeline).groupby(level="direction").sum().T
    return by_side.rename(columns=dict(zip(("up", "down"), SUPPLY, strict=True)))[list(SUPPLY)]


def activation_volumes(day, archive):
    """Read I90DIA37's directional provider volumes, rounded to 0.1 MWh."""
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day), name="delivery_utc")
    rows = daily_table(day, archive, "I90DIA37")
    header = ["Sentido", "Participante del Mercado", "Cuarto de Hora del dia", "Total"]
    if len(rows) <= 3 or rows[2][:4] != header or not dated_periods(rows, 4, day, timeline, "MWh"):
        raise ValueError(f"{day}: invalid I90 activation date, periods or units")
    return provider_values(rows, 4, day, timeline)


def evidence_paths(day, directory):
    return directory / f"i90dia_{day:%Y%m%d}.zip", directory / f"i90dia_{day:%Y%m%d}.json"


def verified_archive(day, directory):
    path, receipt = evidence_paths(day, directory)
    evidence = json.loads(receipt.read_bytes())
    if (evidence["archive_id"], evidence["delivery_date"], evidence["sha256"]) != (ARCHIVE_ID, day.isoformat(), fingerprint(path)):
        raise ValueError(f"{day}: I90 reserve archive checksum or delivery date does not match the capture receipt")
    return path


def read_day(day, directory):
    return reserve_awards(day, verified_archive(day, directory))


def read_provider_activation(day, directory, closing_path):
    """Match the whole XML delivery day to the I90 participant quantities before using its settlement rates."""
    i90 = activation_volumes(day, verified_archive(day, directory))
    closing = read_closing(closing_path)
    if closing.duplicated(["delivery_utc", "provider"]).any() or closing["issued_at"].nunique() != 1:
        raise ValueError(f"{day}: expected one provider closing revision")
    discrepancies = []
    for direction in ("up", "down"):
        expected = i90.loc[direction].T.sort_index(axis=1)
        reported = closing.pivot(index="delivery_utc", columns="provider", values=f"{direction}_mwh")
        if not reported.index.equals(expected.index) or not reported.columns.equals(expected.columns):
            raise ValueError(f"{day}: provider closing must match every I90 delivery quarter and provider")
        delta = reported - expected
        if not np.isfinite(delta).all().all() or delta.abs().gt(.05 + 1e-9).any().any():
            raise ValueError(f"{day}: provider activation volumes differ from I90 by more than rounding")
        discrepancies.append(delta)
    evidence = {"issued_at": closing["issued_at"].iat[0].isoformat(), "quarters": len(i90.columns),
                "providers": closing["provider"].nunique(),
                "largest_provider_difference_mwh": max(float(delta.abs().max().max()) for delta in discrepancies),
                "largest_system_difference_mwh": max(float(delta.sum(axis=1).abs().max()) for delta in discrepancies)}
    return closing, evidence


def capture_day(day, directory, token):
    path, receipt = evidence_paths(day, directory)
    if receipt.exists():
        return read_day(day, directory)
    end = (midnight(day + timedelta(days=1)) - pd.Timedelta(seconds=1)).tz_convert(MADRID)
    query = urlencode({"date": end.isoformat(), "date_type": "datos", "locale": "es"})
    url = f"/archives/{ARCHIVE_ID}/download?{query}"
    raw = fetch_archive(url, token)
    received = now_utc()
    awards = reserve_awards(day, BytesIO(raw))
    atomic_write(path, raw)
    write_json(receipt, {"archive_id": ARCHIVE_ID, "delivery_date": day.isoformat(), "received_at_utc": received.isoformat(),
                         "download_path": url, "sha256": fingerprint(path)})
    return awards


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    development_dates(args.start, args.end)
    token = os.environ.get("ESIOS_API_KEY")
    if not token:
        parser.error("Set ESIOS_API_KEY to download the public I90 archive")
    args.output.mkdir(parents=True, exist_ok=True)
    days = pd.date_range(args.start, args.end).date
    with ThreadPoolExecutor(max_workers=4) as pool:
        awards = list(pool.map(partial(capture_day, directory=args.output, token=token), days))
    print(f"Verified initial reserve awards for {sum(len(frame) for frame in awards)} quarters across {len(days)} dates.", flush=True)


if __name__ == "__main__":
    main()
