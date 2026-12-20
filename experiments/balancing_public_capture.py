"""Capture the balancing study's public scoring inputs separately from frozen data."""

import argparse
import json
import math
import os
from datetime import date, datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

from bess_optimizer.afrr_public import fetch_archive
from bess_optimizer.fundamentals import monthly_ranges
from bess_optimizer.omie import atomic_write
from experiments.balancing_archive_audit import (
    END, MADRID, START, digest, local_day, read_table, report_date,
)

STUDY = Path("runs/balancing-opportunity")
ADDITIONAL = (date(2026, 3, 10), date(2026, 3, 29), date(2026, 8, 24),
              *(date(2026, 9, d) for d in range(16, 22)))


def price_file(directory, first, last):
    return directory / "esios" / "raw" / "esios" / f"2197_{first}_{last}.json"


def decode_prices(raw, first, last):
    """The scheduled marginal price can be negative, zero or absent."""
    series = json.loads(raw)["indicator"]
    if series["id"] != 2197 or [q["id"] for q in series["tiempo"]] != [218]:
        raise ValueError("Expected REE scheduled mFRR marginal prices at 15 minutes")
    result = {}
    for obs in series["values"]:
        stamp = datetime.fromisoformat(obs["datetime_utc"])
        rate = obs["value"]
        if (stamp.utcoffset() != timedelta(0) or obs["geo_id"] != 8741
                or not first <= stamp.astimezone(MADRID).date() <= last
                or stamp.minute % 15 or stamp.second or stamp.microsecond or stamp in result
                or type(rate) not in (int, float) or not math.isfinite(rate)):
            raise ValueError(f"{first} invalid 2197 observation")
        result[stamp] = rate
    if not result:
        raise ValueError(f"{first} empty marginal series")
    return result


def load_prices(directory):
    prices, sources = {}, {}
    for first, last in monthly_ranges(START, END):
        path = price_file(directory, first, last)
        raw = path.read_bytes()
        receipt = json.loads(path.with_suffix(".receipt.json").read_bytes())
        received = datetime.fromisoformat(receipt["received_at_utc"])
        updated = datetime.fromisoformat(json.loads(raw)["indicator"]["values_updated_at"])
        if (digest(raw) != receipt["sha256"] or received.utcoffset() != timedelta(0)
                or updated.utcoffset() is None or received < updated or received <= local_day(last)[-1]):
            raise ValueError(f"{path.name} invalid 2197 receipt")
        prices.update(decode_prices(raw, first, last))
        sources[path.name] = dict(receipt, series_updated_at=updated.isoformat())
    return prices, sources


def capture(directory, token):
    """Do not modify historical control inputs or overwrite an earlier receipt."""
    for first, last in monthly_ranges(START, END):
        path = price_file(directory, first, last)
        receipt = path.with_suffix(".receipt.json")
        if path.exists() or receipt.exists():
            continue
        query = urlencode({
            "start_date": local_day(first)[0].isoformat(),
            "end_date": (local_day(last)[-1] + timedelta(seconds=899)).isoformat(),
            "geo_ids": 8741,
        })
        raw = fetch_archive(f"/indicators/2197?{query}", token)
        received = datetime.now(timezone.utc).isoformat()
        decode_prices(raw, first, last)
        atomic_write(path, raw)
        atomic_write(receipt, json.dumps(dict(received_at_utc=received, sha256=digest(raw))).encode())
    prices, _ = load_prices(directory)
    for day in ADDITIONAL:
        path = directory / "i90-extra" / f"i90dia_{day:%Y%m%d}.zip"
        receipt = path.with_suffix(".json")
        if path.exists() or receipt.exists():
            if not (path.exists() and receipt.exists()):
                raise ValueError(f"{day} incomplete I90 capture")
            continue
        end = (local_day(day)[-1] + timedelta(seconds=899)).astimezone(MADRID)
        query = urlencode({"date": end.isoformat(), "date_type": "datos", "locale": "es"})
        url = f"/archives/34/download?{query}"
        raw = fetch_archive(url, token)
        received = datetime.now(timezone.utc).isoformat()
        with ZipFile(BytesIO(raw)) as archive:
            if report_date(read_table(archive, day, 0)[5][0]) != day:
                raise ValueError(f"{day} wrong I90 delivery date")
        atomic_write(path, raw)
        atomic_write(receipt, json.dumps(dict(archive_id=34, delivery_date=str(day), received_at_utc=received,
                                              download_path=url, sha256=digest(raw))).encode())
    print(f"Captured {len(prices)} scheduled prices. Run the separate archive audit to validate the I90 supplements.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=STUDY)
    args = parser.parse_args()
    if not os.environ.get("ESIOS_API_KEY"):
        parser.error("Set ESIOS_API_KEY to retrieve the public development records")
    capture(args.directory, os.environ["ESIOS_API_KEY"])
