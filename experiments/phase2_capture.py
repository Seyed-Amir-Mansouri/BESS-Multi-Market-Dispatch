"""Public ESIOS phase 2 volume and average-price receipts for retrospective checks."""

import argparse
import json
import math
import os
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlencode

from bess_optimizer.afrr_public import fetch_archive
from bess_optimizer.fundamentals import monthly_ranges
from bess_optimizer.omie import atomic_write
from experiments.balancing_archive_audit import START, END, MADRID, local_day, digest
from experiments.balancing_public_capture import STUDY


INDICATORS = {703: ("up", "mwh"), 704: ("down", "mwh"),
              707: ("up", "mean_eur_mwh"), 708: ("down", "mean_eur_mwh")}


def decode(raw, code, first, last):
    series = json.loads(raw)["indicator"]
    expected = 13 if INDICATORS[code][1] == "mwh" else 23
    if (series["id"] != code or [x["id"] for x in series["tiempo"]] != [218]
            or [x["id"] for x in series["magnitud"]] != [expected]):
        raise ValueError(f"{first} unexpected indicator, unit or frequency for {code}")
    observations = {}
    for value in series["values"]:
        stamp = datetime.fromisoformat(value["datetime_utc"])
        rate = value["value"]
        if (stamp.utcoffset() != timedelta(0) or stamp.second or stamp.microsecond or stamp.minute % 15
                or not first <= stamp.astimezone(MADRID).date() <= last or stamp in observations
                or value["geo_id"] != 8741 or type(rate) not in (int, float) or not math.isfinite(rate)
                or (expected == 13 and rate < 0)):
            raise ValueError(f"{first} invalid {code} value")
        observations[stamp] = rate
    # Some months report no upward event at all. Never replace an absent price by zero.
    return observations, series["values_updated_at"]


def load(directory, token=None):
    records, sources = {}, {}
    for first, last in monthly_ranges(START, END):
        query = urlencode({
            "start_date": local_day(first)[0].isoformat(),
            "end_date": (local_day(last)[-1] + timedelta(seconds=899)).isoformat(),
            "geo_ids": 8741,
        })
        for code, (side, field) in INDICATORS.items():
            path = directory / "phase2-esios" / f"{code}_{first}_{last}.json"
            receipt = path.with_suffix(".receipt.json")
            url = f"/indicators/{code}?{query}"
            if token and not path.exists() and not receipt.exists():
                raw = fetch_archive(url, token)
                received = datetime.now(timezone.utc)
                decode(raw, code, first, last)
                atomic_write(path, raw)
                atomic_write(receipt, json.dumps(dict(received_at_utc=received.isoformat(),
                                                      path=url, sha256=digest(raw))).encode())
            raw = path.read_bytes()
            meta = json.loads(receipt.read_bytes())
            stamp = datetime.fromisoformat(meta["received_at_utc"])
            items, updated = decode(raw, code, first, last)
            if (meta["sha256"] != digest(raw) or meta["path"] != url or stamp.utcoffset() != timedelta(0)
                    or stamp <= local_day(last)[-1] or (items and not updated)
                    or (updated and datetime.fromisoformat(updated) > stamp)):
                raise ValueError(f"{path.name} invalid source receipt")
            sources[path.name] = dict(meta, last_revision=updated, observations=len(items))
            for t, x in items.items():
                records.setdefault((t, side), {})[field] = x
    return records, sources


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=STUDY)
    args = parser.parse_args()
    if not os.environ.get("ESIOS_API_KEY"):
        parser.error("Set ESIOS_API_KEY to retrieve the public phase 2 series")
    _, sources = load(args.directory, os.environ["ESIOS_API_KEY"])
    counts = Counter()
    for name, row in sources.items():
        counts[name.split("_")[0]] += row["observations"]
    print(f"Captured {len(sources)} development files. Quarterly values by indicator {dict(counts)}")
