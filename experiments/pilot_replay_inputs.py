"""Assemble and verify the evidence package for the closed prospective pilot."""

import argparse
import json
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_history import report_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.fundamental_history import load_archive
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_activation import system_profiles
from bess_optimizer.rolling_continuous import read_tape
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_prospective import PROTOCOL, WINDOW, protocol, require_closed_window
from experiments.forward_prospective_inputs import ARCHIVES, RESERVE_FORECAST_CUTOFFS, coverage_calendar, load_inputs
from experiments.forward_prospective_planning import receipt_features


DAY = pd.Timedelta(days=1)
MANIFEST = "input-package.json"
REQUIRED = (*ARCHIVES.values(), "fundamental_vintages.csv")
RESERVE = ("forecast/screen.json", "forecast/intervals.csv", "market.csv", "activation.csv")


def copy_evidence(source, output, name):
    dest = output / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source / name, dest)
    return dest


def check_receipts(path, dates):
    receipts, _ = load_archive(path)
    for market in Market:
        products, gates = [], []
        for day in dates.date:
            hours = pd.DatetimeIndex(market.eligible_periods(day).values()).floor("h").unique()
            products.extend(hours)
            gates.extend([market.auction_gate(day)] * len(hours))
        receipt_features(pd.DataFrame({"delivery_utc": products}), receipts, pd.Series(gates), market)


def continuous_evidence(source, output, dates):
    archives = sorted((source / "continuous").glob("*.zip"))
    if (source / "continuous.zip").is_file():
        archives.insert(0, source / "continuous.zip")
    needed = {day.strftime("%Y%m%d"): day for day in dates.union(dates - DAY)}
    selected, provenance = {}, {}
    with ExitStack() as stack:
        for path in archives:
            book = stack.enter_context(ZipFile(path))
            for entry in book.infolist():
                name = Path(entry.filename).name
                stem, _, version = name.partition(".")
                if not stem.startswith("trades_") or stem[7:] not in needed or not version.isascii() or not version.isdecimal():
                    continue
                day = needed[stem[7:]]
                number = int(version)
                previous = selected.get(day, [])
                if not previous or number > previous[0][0]:
                    previous = selected[day] = []
                if not previous or number == previous[0][0]:
                    previous.append((number, path, book, entry))
        if selected:
            with ZipFile(output / "continuous.zip", "w") as merged:
                for day, members in sorted(selected.items()):
                    version, _, book, entry = members[0]
                    raw = book.read(entry)
                    if any(raw != other.read(member) for _, _, other, member in members[1:]):
                        raise ValueError(f"{day.date()}: conflicting continuous tape at version {version}")
                    name = f"trades_{day:%Y%m%d}.{version}"
                    merged.writestr(ZipInfo(name), raw, compress_type=ZIP_DEFLATED)
                    provenance[day] = {"member": name, "sha256": sha256(raw).hexdigest(),
                                       "sources": [f"{path.relative_to(source).as_posix()}!{member.filename}"
                                                   for _, path, _, member in members]}
    coverage = {}
    if provenance:
        with ZipFile(output / "continuous.zip") as merged:
            for day in dates:
                missing = [session.date().isoformat() for session in (day - DAY, day) if session not in provenance]
                if missing:
                    coverage[day] = f"Missing continuous tape for {', '.join(missing)}"
                else:
                    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
                    read_tape(merged, provenance[day]["member"], timeline, prior_session=provenance[day - DAY]["member"])
    else:
        coverage = dict.fromkeys(dates, "Missing current and previous continuous tape sessions")
    return coverage, {day.date().isoformat(): record for day, record in provenance.items()}


def reserve_frame(path):
    frame = pd.read_csv(path)
    frame["delivery_utc"] = report_times(frame["delivery_utc"])
    frame = frame.set_index("delivery_utc")
    if frame.index.hasnans or not frame.index.is_unique:
        raise ValueError(f"{path.name}: aFRR evidence requires unique offset-aware delivery timestamps")
    return frame


def complete_clearing(results, timeline):
    expected = pd.MultiIndex.from_product([timeline, ("down", "up")])
    keys = pd.MultiIndex.from_frame(results[["delivery_utc", "direction"]])
    return keys.sort_values().equals(expected) and bool(results.matched.all())


def reserve_evidence(source, output, dates):
    sidecar = "forecast/capture-manifest.json"
    for name in (*RESERVE, sidecar):
        if (source / name).is_file():
            copy_evidence(source, output, name)
    for day in dates:
        name = f"curves/afrr_curves_{day:%Y-%m-%d}.xls"
        if (source / name).is_file():
            copy_evidence(source, output, name)
    if (output / sidecar).is_file():
        manifest = json.loads((output / sidecar).read_bytes())
        exports = {Path(name).name: fingerprint(output / name) for name in RESERVE[:2] if (output / name).is_file()}
        if set(exports) != {"screen.json", "intervals.csv"} or manifest["exports_sha256"] != exports:
            raise ValueError("The capacity forecast differs from its capture manifest")
    missing = [name for name in RESERVE if not (output / name).is_file()]
    if missing:
        return dict.fromkeys(dates, f"Missing aFRR evidence files: {', '.join(missing)}")
    settings = json.loads((output / RESERVE[0]).read_bytes())
    if any(settings.get(name) != expected for name, expected in RESERVE_FORECAST_CUTOFFS.items()):
        raise ValueError("aFRR capacity forecasts need the registered fit cutoff and training dates")
    first, last = (pd.Timestamp(settings[name]).date() for name in ("test_start", "test_end"))
    if first > last:
        raise ValueError("The capacity forecast start follows its end")
    forecast, market = (reserve_frame(output / name) for name in RESERVE[1:3])
    activation = output / RESERVE[3]
    reserve_frame(activation)
    try:
        profiles, _, _ = system_profiles(activation, dates[0].date(), dates[-1].date())
    except ValueError as exc:
        if str(exc) != "No complete activation days have matching public reserve volumes":
            raise
        profiles = {}
    history = read_activation_history(output / RESERVE[2])
    fields = [name for side in CAPACITY_QUANTILE_FIELDS for name in side]
    coverage = {}
    for day in dates:
        label = day.date().isoformat()
        curve = output / f"curves/afrr_curves_{label}.xls"
        if not curve.is_file():
            coverage[day] = "Missing public aFRR capacity curve"
            continue
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        quotes = forecast.reindex(timeline)
        received = report_times(quotes["received_utc"])
        gate = pd.Timestamp(afrr_capacity_times(day.date())[0])
        if (not first <= day.date() <= last or not np.isfinite(quotes[fields]).all().all() or not received.lt(gate).all()
                or any((np.diff(quotes[list(side)].to_numpy(), axis=1) < 0.).any() for side in CAPACITY_QUANTILE_FIELDS)):
            coverage[day] = "Incomplete, late or unordered aFRR capacity forecasts"
        elif label not in profiles:
            coverage[day] = "Incomplete public aFRR activation profile"
        elif repeat_call_fractions(history, timeline) is None:
            coverage[day] = "Insufficient pre-gate activation history for repeated-call protection"
        else:
            bids = quotes[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
            results = verify_curves(read_curves(curve), market, bids, round_awards=True)
            if not complete_clearing(results, timeline):
                coverage[day] = "Public aFRR capacity clearing could not be reproduced"
    return coverage


def file_hashes(directory):
    entries = sorted(directory.rglob("*"))
    if any(path.is_symlink() for path in entries):
        raise ValueError("The evidence package must contain independent files")
    return {path.relative_to(directory).as_posix(): fingerprint(path)
            for path in entries if path.is_file() and path != directory / MANIFEST}


def assemble(source, output, dates, protocol_sha256):
    if output.exists():
        raise ValueError("Choose a fresh package path. Use --verify for an existing package")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as work:
        staged = Path(work) / "evidence"
        staged.mkdir()
        for name in REQUIRED:
            copy_evidence(source, staged, name)
        check_receipts(staged / "fundamental_vintages.csv", dates)
        continuous, provenance = continuous_evidence(source, staged, dates)
        reserve = reserve_evidence(source / "reserve", staged / "reserve", dates)
        ledger = pd.DataFrame([{"date": day.date().isoformat(), "continuous_available": day not in continuous,
                                "continuous_reason": continuous.get(day, ""), "afrr_available": day not in reserve,
                                "afrr_reason": reserve.get(day, "")} for day in dates])
        ledger.to_csv(staged / "market_availability.csv", index=False, lineterminator="\n")
        load_inputs(dates, staged)
        manifest = {"schema": 1, "protocol_sha256": protocol_sha256,
                    "window": [dates[0].date().isoformat(), dates[-1].date().isoformat()],
                    "eligible_dates": {"continuous": len(dates) - len(continuous), "afrr": len(dates) - len(reserve)},
                    "continuous_sessions": provenance, "files_sha256": file_hashes(staged)}
        (staged / MANIFEST).write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
        staged.rename(output)
    return manifest


def verify(output, dates, protocol_sha256):
    manifest = json.loads((output / MANIFEST).read_bytes())
    if (manifest["schema"] != 1 or manifest["protocol_sha256"] != protocol_sha256
            or manifest["window"] != [dates[0].date().isoformat(), dates[-1].date().isoformat()]
            or not {*REQUIRED, "market_availability.csv"}.issubset(manifest["files_sha256"])
            or manifest["files_sha256"] != file_hashes(output)):
        raise ValueError("The evidence package window, protocol or file fingerprints differ")
    availability = coverage_calendar(pd.read_csv(output / "market_availability.csv"), dates)
    if any(manifest["eligible_dates"][name] != int(availability[f"{name}_available"].sum())
           for name in ("continuous", "afrr")):
        raise ValueError("The evidence package coverage differs from its ledger")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="Local staging directory for source evidence")
    mode.add_argument("--verify", action="store_true", help="Check an existing package against its manifest")
    parser.add_argument("--output", type=Path, required=True, help="Replay input package directory")
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        require_closed_window(pd.Timestamp.now(tz="UTC"))
        protocol()
        dates = pd.date_range(*WINDOW)
        digest = fingerprint(PROTOCOL)
        manifest = verify(args.output, dates, digest) if args.verify else assemble(args.source, args.output, dates, digest)
        eligible = manifest["eligible_dates"]
        print(f"Verified package for {len(dates)} dates: continuous {eligible['continuous']}, aFRR {eligible['afrr']}")
        print(f"Manifest SHA-256 {fingerprint(args.output / MANIFEST)}")
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
