"""Capture public program message clocks for the frozen phase 2 development cohort."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from xml.etree import ElementTree

from bess_optimizer.afrr_public import fetch_archive
from bess_optimizer.omie import atomic_write
from experiments.balancing_archive_audit import PARENT, START, MADRID, digest, export, load_control, local_day
from experiments.balancing_public_capture import STUDY


LAST = date(2026, 9, 21)
PROGRAMS = {18: ("totalpdbf", "Z61"), 20: ("totalpdvp", "Z64")}


def address(day, code):
    if not START <= day <= LAST or code not in PROGRAMS:
        raise ValueError("Outside the phase 2 development cohort")
    stamp = (local_day(day)[-1] + timedelta(seconds=899)).astimezone(MADRID)
    return f"/archives/{code}/download?" + urlencode({"date_type": "datos", "date": stamp.isoformat()})


def capture(item, folder, token):
    day, code = item
    url = address(day, code)
    path = folder / f"{PROGRAMS[code][0]}_{day:%Y%m%d}.xml"
    receipt = path.with_suffix(".json")
    if path.exists() or receipt.exists():
        if not (path.exists() and receipt.exists()):
            raise ValueError(f"{day} incomplete {code} receipt")
        return "cached"
    for attempt in range(3):
        try:
            raw = fetch_archive(url, token)
            break
        except (URLError, TimeoutError) as err:
            if isinstance(err, HTTPError) and err.code not in (429, 500, 502, 503, 504):
                return f"HTTP {err.code}"
            if attempt == 2:
                return "request failed"
            time.sleep(2 ** (attempt + 1))
    received = datetime.now(timezone.utc)
    if len(raw) > 400_000 or f"{PROGRAMS[code][0]}_{day:%Y%m%d}".encode() not in raw:
        return "unexpected response"
    atomic_write(path, raw)
    meta = dict(download_path=url, received_at_utc=received.isoformat(), sha256=digest(raw))
    atomic_write(receipt, json.dumps(meta, indent=2).encode())
    return "new"


def days():
    return [START + timedelta(days=n) for n in range((LAST - START).days + 1)]


def collect(folder):
    token = os.environ.get("ESIOS_API_KEY")
    if not token:
        raise ValueError("Set ESIOS_API_KEY to retrieve the public program clocks")
    jobs = [(d, code) for d in days() for code in PROGRAMS]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = pool.map(partial(capture, folder=folder, token=token), jobs)
        failures = [(str(d), code, status) for (d, code), status in zip(jobs, results, strict=True)
                    if status not in ("new", "cached")]
    print(f"{len(jobs) - len(failures)} of {len(jobs)} program messages cached. "
          f"First unresolved dates {failures[:10]}")


def message_time(raw, day, code, received):
    """Verify identity, Madrid horizon and at least one full quarter series."""
    root = ElementTree.fromstring(raw)
    series, kind = PROGRAMS[code]
    fields = {child.tag.split("}")[-1]: child.get("v") for child in root if not list(child)}
    if (root.tag != f"{{urn:sios.ree.es:{series}:1:0}}Total{series[5:].capitalize()}"
            or fields["IdentificacionMensaje"] != f"{series}_{day:%Y%m%d}"
            or fields["IdentificacionRemitente"] != "10XES-REE------E" or fields["TipoMensaje"] != kind
            or fields["TipoProceso"] != "A01" or int(fields["VersionMensaje"]) < 1):
        raise ValueError(f"{day} wrong program identity for {code}")
    issued = datetime.fromisoformat(fields["FechaHoraMensaje"])
    timeline = local_day(day)
    horizon = tuple(datetime.fromisoformat(s) for s in fields["Horizonte"].split("/"))
    expected = list(range(1, len(timeline) + 1))
    if (received.utcoffset() != timedelta(0) or issued.utcoffset() is None or issued > received
            or horizon != (timeline[0], timeline[-1] + timedelta(minutes=15))
            or issued < datetime.combine(day - timedelta(days=1), datetime.min.time(), MADRID).replace(hour=12)):
        raise ValueError(f"{day} invalid {series} clock")
    for period in root.findall("{*}SeriesTemporales/{*}Periodo"):
        if (period.find("{*}IntervaloTiempo").get("v") == fields["Horizonte"]
                and period.find("{*}Resolucion").get("v") == "PT15M"
                and [int(pos.get("v")) for pos in period.findall("{*}Intervalo/{*}Pos")] == expected
                and len(period.findall("{*}Intervalo")) == len(expected)):
            return issued, int(fields["VersionMensaje"])
    raise ValueError(f"{day} incomplete {series} calendar")


def load_day(folder, day):
    row = dict(date=str(day))
    for code, (program, _) in PROGRAMS.items():
        file = folder / f"{program}_{day:%Y%m%d}.xml"
        meta = json.loads(file.with_suffix(".json").read_bytes())
        raw = file.read_bytes()
        if digest(raw) != meta["sha256"] or meta["download_path"] != address(day, code):
            raise ValueError(f"{day} changed {program} receipt")
        issued, version = message_time(raw, day, code, datetime.fromisoformat(meta["received_at_utc"]))
        row[program + "_issue"] = issued.isoformat()
        row[program + "_version"] = version
        row[program + "_receipt"] = meta["received_at_utc"]
        row[program + "_sha256"] = meta["sha256"]
    return row


def windows(row):
    day = date.fromisoformat(row["date"])
    opening = datetime.combine(day - timedelta(days=1), datetime.min.time(), MADRID).replace(hour=12)
    reserve_gate = opening.replace(hour=16)
    base = datetime.fromisoformat(row["totalpdbf_issue"])
    result = datetime.fromisoformat(row["totalpdvp_issue"])
    # Later versions cannot establish the opening of the original update window.
    original = row["totalpdbf_version"] == row["totalpdvp_version"] == 1
    gate = base + timedelta(minutes=15)
    out = dict(original_pair=original, estimated_close=gate.isoformat() if original else None,
               to_reserve_minutes=(reserve_gate - result).total_seconds() / 60)
    for lag in (1, 5, 10, 15, 30):
        delay = timedelta(minutes=lag)
        # A separate two-minute computation and submission allowance per gate.
        buffer = timedelta(minutes=2)
        out[f"ready_{lag}m"] = (original and opening <= base < result
                                and base + delay + buffer < gate <= result
                                and result + delay + buffer < reserve_gate)
    return out


def audit(folder, output):
    control = load_control(PARENT)
    rows = []
    for d in days():
        row = load_day(folder, d)
        rows.append(dict(**row, control=d in control, **windows(row)))
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("xb") as stream:
        stream.write(export(rows))
    print(f"{len(rows)} dated records, {sum(r['original_pair'] for r in rows)} initial message pairs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=STUDY / "programs")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--output", type=Path, default=STUDY / "phase2-clocks.csv")
    args = parser.parse_args()
    if args.capture:
        collect(args.folder)
    audit(args.folder, args.output)
