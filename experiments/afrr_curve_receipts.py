"""Capture public ESIOS aFRR capacity curves and select versions visible at a bid gate."""

import argparse
import json
import os
from datetime import date, datetime, time
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode

import pandas as pd

from bess_optimizer.afrr_public import delivery_periods, fetch_archive, read_curves
from bess_optimizer.market import MADRID
from bess_optimizer.pilot.filesystem import publish_new_directory
from bess_optimizer.pilot.fundamental_capture import fingerprint, json_bytes, now_utc
from bess_optimizer.pilot.schedule import utc_timestamp


ARCHIVE = "Curvas_Ofertas_aFRR"


def capture(day, directory, token, *, fetch=fetch_archive, clock=now_utc):
    local_end = datetime.combine(day, time(23, 59, 59), MADRID)
    query = urlencode({"date": local_end.isoformat(), "locale": "es"})
    catalog = fetch(f"/archives?{query}", token)
    matches = [entry for entry in json.loads(catalog)["archives"] if entry["name"] == ARCHIVE]
    if len(matches) != 1:
        raise ValueError(f"{day}: ESIOS did not list one aFRR capacity curve")
    source = matches[0]["download"]["url"]
    payload = fetch(source, token)
    received = utc_timestamp(clock())
    day_dir = directory / day.isoformat()
    day_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=day_dir) as work:
        staged = Path(work) / "capture"
        staged.mkdir()
        name = f"afrr_curves_{day}.xls"
        curve = staged / name
        curve.write_bytes(payload)
        rows = read_curves(curve)
        if set(rows.date) != {day.isoformat()} or not rows.groupby("delivery_utc").direction.nunique().reindex(
                delivery_periods(day), fill_value=0).eq(2).all():
            raise ValueError(f"{day}: the capacity book is missing a delivery quarter or direction")
        record = {"delivery_date": day.isoformat(), "received_utc": received.isoformat(), "source": source,
                  "curve_sha256": fingerprint(payload), "catalog_sha256": fingerprint(catalog)}
        receipt = json_bytes(record)
        (staged / "manifest.json").write_bytes(receipt)
        (staged / "catalog.json").write_bytes(catalog)
        result = day_dir / fingerprint(receipt)
        if not result.exists():
            publish_new_directory(staged, result)
    return result


def books_before(directory, start, end, as_of):
    """Use the newest verified receipt strictly before the next gate, per delivery date."""
    gate = utc_timestamp(as_of)
    if start > end:
        raise ValueError("Choose an ordered aFRR curve delivery range")
    selected = {}
    for day in pd.date_range(start, end).date:
        versions = {}
        for manifest in sorted((directory / day.isoformat()).glob("*/manifest.json")):
            receipt = manifest.read_bytes()
            record = json.loads(receipt)
            received = utc_timestamp(record["received_utc"])
            if received >= gate:
                continue
            curve = manifest.with_name(f"afrr_curves_{day}.xls")
            catalog = manifest.with_name("catalog.json")
            if (record["delivery_date"] != day.isoformat() or manifest.parent.name != fingerprint(receipt)
                    or fingerprint(curve.read_bytes()) != record["curve_sha256"]
                    or fingerprint(catalog.read_bytes()) != record["catalog_sha256"]):
                raise ValueError(f"{day}: aFRR curve receipt failed validation")
            if received in versions and versions[received][0] != record["curve_sha256"]:
                raise ValueError(f"{day}: conflicting capacity books have the same receipt time")
            versions[received] = (record["curve_sha256"], curve)
        if versions:
            selected[day] = versions[max(versions)][1]
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, required=True)
    parser.add_argument("--end", type=date.fromisoformat, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    token = os.environ.get("ESIOS_API_KEY")
    if not token:
        parser.error("Set ESIOS_API_KEY before capturing public aFRR curves")
    if args.start > args.end:
        parser.error("Choose an ordered delivery-date range")
    for delivery in pd.date_range(args.start, args.end).date:
        print(capture(delivery, args.archive, token), flush=True)
