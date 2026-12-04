"""Issue or verify a frozen capacity forecast directly from operator receipt archives."""

import argparse
import json
from datetime import date
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.market import Market
from bess_optimizer.pilot.afrr_capture import archive_rows as afrr_rows, observed_values
from bess_optimizer.pilot.fundamental_capture import archive_rows as fundamental_rows, fingerprint, now_utc
from bess_optimizer.pilot.schedule import utc_timestamp
from experiments.capacity_gate_evidence import INPUTS, capture, check_snapshot, verify_capture, verify_model
from experiments.capacity_gate_model import RECIPE, restore_fits
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.pilot_da_prices import DAY
from experiments.pilot_ida_prices import observed_auctions


PROVENANCE = "operator_receipt_evidence"
LAGS = (7, 3)


def source_inputs(day, args, before, checked_at):
    days = pd.date_range(day - 14 * DAY, day)
    auctions_to_check = [(stamp.date(), Market.DAY_AHEAD) for stamp in days] + [(day, Market.IDA1)]
    auctions, omie = observed_auctions(args.omie_receipts, auctions_to_check, before, checked_at)
    fundamentals, esios = fundamental_rows(args.fundamental_receipts, day, day, checked_at, before=before)
    reserve_receipts, afrr = [], {}
    for lag in LAGS:
        delivery = day - lag * DAY
        rows, hashes = afrr_rows(args.afrr_receipts, delivery, delivery, checked_at, before, kinds=("capacity",))
        reserve_receipts.append(rows.loc[rows["indicator"].isin(CAPACITY_PRICES)])
        afrr.update({name: digest for name, digest in hashes.items() if name.startswith("capacity/")})
    visible = observed_values(pd.concat(reserve_receipts, ignore_index=True))
    market = visible[list(CAPACITY_PRICES)].dropna(how="all").reset_index().rename_axis(columns=None)
    provenance = {"schema": 1, "delivery_date": day.isoformat(), "input_cutoff_utc": before.isoformat(),
                  "omie_receipts": omie, "fundamental_receipts": {name.replace("\\", "/"): value for name, value in esios.items()},
                  "afrr_capacity_receipts": afrr}
    # The frozen model ignores this extra column; the original receipt binds the entire CSV by checksum.
    auctions[PROVENANCE] = ""
    auctions.loc[auctions.index[0], PROVENANCE] = json.dumps(provenance, sort_keys=True, separators=(",", ":"))
    inputs = {"auctions": auctions, "fundamentals": fundamentals, "market": market}
    return {name: frame.to_csv(index=False, lineterminator="\n").encode() for name, frame in inputs.items()}


def issue(args, *, clock=now_utc):
    day, latest = args.date, clock()
    check_snapshot(day, latest)
    if day <= date.fromisoformat(RECIPE["calibration_end"]):
        raise ValueError("Choose a capacity delivery date following the registered calibration window")
    output = args.archive / f"{day}.zip"
    if output.exists():
        raise ValueError(f"{output} already contains the archived forecast for {day}")

    def gate_clock():
        nonlocal latest
        current = clock()
        if current < latest:
            raise ValueError("The capacity issuance clock moved backwards")
        latest = current
        check_snapshot(day, current)
        return current

    model, model_sha = verify_model(args.model)
    fits = restore_fits(model)
    before = gate_clock()
    payloads = source_inputs(day, args, before, gate_clock())
    with TemporaryDirectory() as work:
        paths = {name: Path(work) / f"{name}.csv" for name in INPUTS}
        for name, payload in payloads.items():
            paths[name].write_bytes(payload)
        result = capture(fits, model_sha, paths, day, output, clock=gate_clock)
    return result, output


def verify(args, *, clock=now_utc):
    checked_at = clock()
    target = args.archive / f"{args.date}.zip"
    model, model_sha = verify_model(args.model)
    rows, digest = verify_capture(restore_fits(model), model_sha, target)
    payload = target.read_bytes()
    if fingerprint(payload) != digest:
        raise ValueError("The capacity forecast changed while it was being verified")
    with ZipFile(BytesIO(payload)) as book:
        receipt = json.loads(book.read("receipt.json"))
        raw_inputs = {name: book.read(f"sources/{name}.csv") for name in INPUTS}
    extra = pd.read_csv(BytesIO(raw_inputs["auctions"]), usecols=[PROVENANCE])[PROVENANCE].dropna()
    if len(extra) != 1:
        raise ValueError("The capacity forecast requires protected operator receipt evidence")
    evidence = json.loads(extra.iat[0])
    cutoff = utc_timestamp(evidence["input_cutoff_utc"])
    check_snapshot(args.date, cutoff)
    if (evidence["schema"] != 1 or evidence["delivery_date"] != args.date.isoformat()
            or not cutoff <= utc_timestamp(receipt["snapshot_utc"]) <= utc_timestamp(receipt["received_utc"]) <= checked_at):
        raise ValueError("The capacity forecast receipt and input cutoffs do not agree")
    rebuilt = source_inputs(args.date, args, cutoff, checked_at)
    if rebuilt != raw_inputs:
        raise ValueError("Verified source receipts cannot reproduce the original capacity forecast inputs")
    return {"forecast": str(target), "forecast_sha256": digest, "verified_quarters": len(rows),
            "input_cutoff_utc": cutoff.isoformat(), "receipt_evidence": evidence}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("issue", help="Issue a capacity forecast at the current open gate")
    audit = commands.add_parser("verify", help="Rebuild an archived forecast and check the original source receipts")
    for command in (live, audit):
        command.add_argument("--date", type=date.fromisoformat, required=True)
        command.add_argument("--model", type=Path, required=True)
        command.add_argument("--archive", type=Path, required=True, help="Capacity forecast archive")
        for provider in ("omie", "fundamental", "afrr"):
            command.add_argument(f"--{provider}-receipts", type=Path, required=True)
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        if args.command == "issue":
            receipt, path = issue(args)
            print(json.dumps({"forecast": str(path), "received_utc": receipt["received_utc"], "coverage": receipt["coverage"]},
                             allow_nan=False))
        else:
            print(json.dumps(verify(args), allow_nan=False))
    except (OSError, KeyError, TypeError, ValueError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
