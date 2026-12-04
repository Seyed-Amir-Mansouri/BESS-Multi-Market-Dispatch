"""Freeze, capture and export pre-gate aFRR capacity forecasts for the pilot."""

import argparse
import json
import os
from datetime import date
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.fundamental_history import load_archive
from bess_optimizer.market import Market, afrr_capacity_times
from experiments.capacity_gate_model import QUOTE_FIELDS, RECIPE, delivery_times, live_features, quotes, restore_fits, sha256, train_models
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_horizon_selection import WINDOW


LOCK = Path("docs/capacity-gate-evidence-lock.json")
INPUTS = ("auctions", "fundamentals", "market")
RECORDS = ("date", "delivery_utc", "received_utc", *QUOTE_FIELDS)


def now_utc():
    return pd.Timestamp.now(tz="UTC")


def json_bytes(record):
    return (json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def atomic_create(path, data, *, validate_publication=None):
    """Publish a complete immutable file without replacing an earlier receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as staged:
        temporary = Path(staged.name)
        try:
            staged.write(data)
            staged.close()
            identity = temporary.stat()
            if validate_publication is not None:
                validate_publication()
            if os.name == "nt":
                temporary.rename(path)
            else:
                os.link(temporary, path)
            if validate_publication is not None:
                try:
                    validate_publication()
                except ValueError:
                    if os.path.samestat(identity, path.stat()):
                        path.unlink()
                    raise
        except FileExistsError as error:
            raise ValueError(f"{path} already exists. Preserve the earlier evidence.") from error
        finally:
            temporary.unlink(missing_ok=True)


def source_fingerprints():
    names = ("experiments/capacity_gate_evidence.py", "experiments/capacity_gate_model.py",
             "bess_optimizer/balancing.py", "bess_optimizer/forecast.py", "bess_optimizer/auction_history.py",
             "bess_optimizer/fundamental_history.py", "bess_optimizer/market.py",
             "docs/forward-horizon-selection.json", "docs/forward-prospective-protocol.json")
    return {name: sha256(Path(name).read_bytes()) for name in names}


def environment():
    return {name: version(name) for name in ("lightgbm", "numpy", "pandas", "tzdata")}


def first_reserved_gate():
    return pd.Timestamp(Market.DAY_AHEAD.auction_gate(date.fromisoformat(WINDOW[0]))).tz_convert("UTC")


def verify_model(path):
    raw = path.read_bytes()
    lock = json.loads(LOCK.read_bytes())
    signed = pd.Timestamp(lock["locked_at_utc"])
    if (lock["kind"] != "capacity_gate_evidence_lock" or lock["window"] != list(WINDOW)
            or signed.tzinfo is None or signed >= first_reserved_gate()
            or lock["first_gate_utc"] != first_reserved_gate().isoformat() or lock["model_sha256"] != sha256(raw)
            or lock["code"] != source_fingerprints() or lock["environment"] != environment()):
        raise ValueError("Use the original pre-gate capacity model, code and environment")
    model = json.loads(raw)
    if model["kind"] != "frozen_capacity_model" or any(model.get(name) != value for name, value in RECIPE.items()):
        raise ValueError("The capacity model does not match the registered fit")
    return model, lock["model_sha256"]


def freeze(path):
    if LOCK.exists():
        return verify_model(path)[0]
    if now_utc() >= first_reserved_gate():
        raise ValueError("Freeze the capacity evidence process before the first reserved DA gate")
    code = source_fingerprints()
    model = train_models()
    payload = json_bytes(model)
    signed = now_utc()
    if signed >= first_reserved_gate() or code != source_fingerprints():
        raise ValueError("The code or pre-gate time window changed while freezing the model")
    if path.exists():
        if path.read_bytes() != payload:
            raise ValueError("Choose a fresh model path to preserve the existing frozen fit")
    else:
        atomic_create(path, payload)
    lock = {"kind": "capacity_gate_evidence_lock", "window": list(WINDOW), "locked_at_utc": signed.isoformat(),
            "first_gate_utc": first_reserved_gate().isoformat(), "model_sha256": sha256(payload),
            "reproduced_historical_intervals": model["reproduced_historical_intervals"],
            "environment": environment(), "code": code}
    atomic_create(LOCK, json_bytes(lock))
    return model


def capacity_gate(day):
    return pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")


def check_snapshot(day, snapshot):
    if snapshot.tzinfo is None or not Market.DAY_AHEAD.auction_gate(day) <= snapshot < capacity_gate(day):
        raise ValueError(f"{day}: capture after the DA gate and strictly before {capacity_gate(day).isoformat()}")


def prediction(fits, inputs, day, snapshot):
    with TemporaryDirectory() as work:
        archive = Path(work) / "fundamentals.csv"
        archive.write_bytes(inputs["fundamentals"])
        fundamentals, _ = load_archive(archive)
    auctions = pd.read_csv(BytesIO(inputs["auctions"]))
    market = pd.read_csv(BytesIO(inputs["market"]))
    return quotes(fits, live_features(auctions, fundamentals, market, day, snapshot))


def capture(fits, model_hash, paths, day, output, *, clock=now_utc):
    check_snapshot(day, clock())
    if output.exists():
        raise ValueError(f"{output} already contains the archived forecast for {day}")
    inputs = {name: paths[name].read_bytes() for name in INPUTS}
    snapshot = clock()
    check_snapshot(day, snapshot)
    estimates, coverage = prediction(fits, inputs, day, snapshot)
    received = clock()
    check_snapshot(day, received)
    if received < snapshot:
        raise ValueError("The capture clock moved backwards")
    estimates["received_utc"] = received.isoformat()
    csv = estimates[list(RECORDS)].to_csv(index=False).encode()
    receipt = {"schema_version": 1, "kind": "pre_gate_capacity_forecast", "date": day.isoformat(),
               "snapshot_utc": snapshot.isoformat(), "received_utc": received.isoformat(), "gate_utc": capacity_gate(day).isoformat(),
               "model_sha256": model_hash, "coverage": coverage, "quotes_sha256": sha256(csv),
               "inputs": {name: sha256(payload) for name, payload in inputs.items()}}
    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as book:
        book.writestr("receipt.json", json_bytes(receipt))
        book.writestr("quotes.csv", csv)
        for name, data in inputs.items():
            book.writestr(f"sources/{name}.csv", data)
    def validate_publication():
        archived = clock()
        if archived < received or archived >= capacity_gate(day):
            raise ValueError(f"{day}: archival publication must occur before the gate and after the prediction")

    atomic_create(output, payload.getvalue(), validate_publication=validate_publication)
    return receipt


def verify_capture(fits, model_hash, path):
    payload = path.read_bytes()
    with ZipFile(BytesIO(payload)) as book:
        names = {"receipt.json", "quotes.csv", *(f"sources/{name}.csv" for name in INPUTS)}
        if set(book.namelist()) != names or len(book.namelist()) != len(names):
            raise ValueError(f"{path.name}: incomplete capture")
        receipt = json.loads(book.read("receipt.json"))
        csv = book.read("quotes.csv")
        inputs = {name: book.read(f"sources/{name}.csv") for name in INPUTS}
    day = date.fromisoformat(receipt["date"])
    snapshot, received = (pd.Timestamp(receipt[name]) for name in ("snapshot_utc", "received_utc"))
    check_snapshot(day, snapshot)
    check_snapshot(day, received)
    if (receipt["kind"] != "pre_gate_capacity_forecast" or receipt["schema_version"] != 1
            or receipt["gate_utc"] != capacity_gate(day).isoformat() or received < snapshot or path.stem != day.isoformat()
            or receipt["model_sha256"] != model_hash or receipt["quotes_sha256"] != sha256(csv)
            or receipt["inputs"] != {name: sha256(data) for name, data in inputs.items()}):
        raise ValueError(f"{path.name}: invalid capture receipt or source fingerprints")
    rows = pd.read_csv(BytesIO(csv), usecols=list(RECORDS))
    expected, coverage = prediction(fits, inputs, day, snapshot)
    if (not rows.date.eq(day.isoformat()).all() or not delivery_times(rows, "received_utc").eq(received).all()
            or not pd.DatetimeIndex(delivery_times(rows, "delivery_utc")).equals(pd.DatetimeIndex(expected.delivery_utc))
            or coverage != receipt["coverage"]
            or not np.allclose(rows[list(QUOTE_FIELDS)], expected[list(QUOTE_FIELDS)], atol=1e-8, rtol=0.)):
        raise ValueError(f"{path.name}: published predictions cannot be reproduced from the captured inputs")
    return rows, sha256(payload)


def export(fits, model_hash, archive, output):
    records, hashes = [], {}
    for path in sorted(archive.glob("*.zip")):
        if WINDOW[0] <= path.stem <= WINDOW[-1]:
            rows, hashes[path.name] = verify_capture(fits, model_hash, path)
            records.append(rows)
    if not records:
        raise ValueError("No verified capacity receipts for the reserved delivery window")
    rows = pd.concat(records, ignore_index=True)
    screen = {**RECIPE, "test_start": rows.date.min(), "test_end": rows.date.max(),
              "capacity_duration_minutes": 15, "model_sha256": model_hash}
    files = {"intervals.csv": rows[list(RECORDS)].to_csv(index=False).encode(), "screen.json": json_bytes(screen)}
    files["capture-manifest.json"] = json_bytes({"archive_sha256": hashes, "exports_sha256": {name: sha256(data)
                                                for name, data in files.items()}, "intervals": len(rows)})
    if output.exists():
        if set(output.iterdir()) != {output / name for name in files} or any((output / name).read_bytes() != data for name, data in files.items()):
            raise ValueError("Choose a new export directory for a different set of receipts")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent) as work:
            staged = Path(work) / "forecast"
            staged.mkdir()
            for name, data in files.items():
                (staged / name).write_bytes(data)
            staged.rename(output)
    return len(records), len(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for action in ("freeze", "verify", "capture", "export"):
        commands.add_parser(action).add_argument("--model", type=Path, required=True)
    capture_command, export_command = commands.choices["capture"], commands.choices["export"]
    capture_command.add_argument("--date", type=date.fromisoformat, required=True)
    for name in INPUTS:
        capture_command.add_argument(f"--{name}", type=Path, required=True)
    for command in (capture_command, export_command):
        command.add_argument("--archive", type=Path, required=True)
    export_command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        if args.command == "freeze":
            model = freeze(args.model)
            print(f"Frozen fit reproduces {model['reproduced_historical_intervals']} historical capacity intervals")
            return
        model, model_hash = verify_model(args.model)
        if args.command == "verify":
            print(f"Verified the pre-gate capacity model {model_hash}")
        elif args.command == "capture":
            if not WINDOW[0] <= args.date.isoformat() <= WINDOW[-1]:
                raise ValueError("Select a delivery date in the reserved capacity forecast window")
            check_snapshot(args.date, now_utc())
            output = args.archive / f"{args.date}.zip"
            receipt = capture(restore_fits(model), model_hash, vars(args), args.date, output)
            print(f"Archived {args.date} capacity forecasts received at {receipt['received_utc']}")
        else:
            days, intervals = export(restore_fits(model), model_hash, args.archive, args.output)
            print(f"Exported {days} verified dates and {intervals} pre-gate capacity intervals")
    except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
