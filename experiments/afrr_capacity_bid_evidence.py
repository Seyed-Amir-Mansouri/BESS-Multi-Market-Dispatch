"""Issue capacity quotes from verified earlier auctions for operator review."""

import argparse
import json
from datetime import date, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.pilot.afrr_capture import SUPPLY, archive_rows, observed_values
from bess_optimizer.pilot.schedule import utc_timestamp
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, read_capacity_books
from experiments.afrr_bid_evaluation import lower_capacity_quote
from experiments.afrr_book_quote_policy import quote_from_books
from experiments.afrr_curve_receipts import books_before
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc, sha256
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.pilot_capacity_forecast import verify as verify_capacity_model_forecast


QUOTE_FIELDS = tuple(field for side in CAPACITY_QUANTILE_FIELDS for field in side)
REFERENCE_MW = 5


def bid_inputs(args, snapshot, checked_at):
    forecast = verify_capacity_model_forecast(args, clock=lambda: checked_at)
    source = (args.archive / f"{args.date}.zip").read_bytes()
    if sha256(source) != forecast["forecast_sha256"]:
        raise ValueError("The archived capacity forecast changed while preparing the bid")
    with ZipFile(BytesIO(source)) as book:
        price = pd.read_csv(BytesIO(book.read("quotes.csv")))
    price["delivery_utc"] = price.delivery_utc.map(utc_timestamp)
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(args.date))
    if not pd.DatetimeIndex(price.delivery_utc).equals(timeline) or not price.received_utc.map(utc_timestamp).le(snapshot).all():
        raise ValueError("The capacity forecast must cover the delivery day and precede the bid snapshot")
    first = args.date - timedelta(days=CURVE_LOOKBACK_DAYS)
    last = args.date - timedelta(days=CURVE_DELAY_DAYS)
    paths = books_before(args.curve_receipts, first, last, snapshot)
    rows, capacity_evidence = archive_rows(args.afrr_receipts, first, last, checked_at, snapshot, kinds=("capacity",))
    books = {}
    if paths and not rows.empty:
        visible = observed_values(rows).groupby(level="delivery_utc").tail(1)
        clearing = visible[[*CAPACITY_PRICES, *SUPPLY]].reset_index().drop(columns="received_utc")
        books = read_capacity_books(list(paths.values()), StringIO(clearing.to_csv(index=False)))
    price = price.set_index("delivery_utc")
    quoted, used = quote_from_books(books, timeline, price, REFERENCE_MW)
    if used is None:
        quoted = lower_capacity_quote(price)
    evidence = {"capacity_forecast_sha256": forecast["forecast_sha256"], "curve_receipts": {
                    day.isoformat(): {"receipt_sha256": path.parent.name, "curve_sha256": sha256(path.read_bytes())}
                    for day, path in paths.items()}, "book_capacity_receipts": capacity_evidence,
                "rule": "earlier_curves" if used else "lower_quartile", "selected_books": used}
    return quoted[list(QUOTE_FIELDS)].rename_axis("delivery_utc").reset_index(), evidence


def issue(args, *, clock=now_utc):
    snapshot = clock()
    gate = utc_timestamp(afrr_capacity_times(args.date)[0])
    if snapshot >= gate:
        raise ValueError("Prepare capacity bid quotes before the corresponding reserve gate")
    checked_at = clock()
    if not snapshot <= checked_at < gate:
        raise ValueError("The capacity receipt check missed the gate or the clock moved backwards")
    quotes, evidence = bid_inputs(args, snapshot, checked_at)
    received = clock()
    if not checked_at <= received < gate:
        raise ValueError("The capacity quotes completed after their reserve gate")
    quotes["received_utc"] = received.isoformat()
    ledger = quotes.to_csv(index=False, lineterminator="\n").encode()
    receipt = {"scope": "operator_review", "delivery_date": args.date.isoformat(), "snapshot_utc": snapshot.isoformat(),
               "received_utc": received.isoformat(), "quotes_sha256": sha256(ledger), "evidence": evidence}

    def check_publication():
        if not received <= clock() < gate:
            raise ValueError("The capacity bid quotes missed their archive deadline")

    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as book:
        book.writestr("quotes.csv", ledger)
        book.writestr("receipt.json", json_bytes(receipt))
    atomic_create(args.output, payload.getvalue(), validate_publication=check_publication)
    return receipt


def verify(args, *, clock=now_utc):
    checked_at = clock()
    with ZipFile(args.output) as book:
        if sorted(book.namelist()) != ["quotes.csv", "receipt.json"]:
            raise ValueError("The capacity bid package has unexpected entries")
        ledger, receipt = book.read("quotes.csv"), json.loads(book.read("receipt.json"))
    snapshot, received = (utc_timestamp(receipt[name]) for name in ("snapshot_utc", "received_utc"))
    gate = utc_timestamp(afrr_capacity_times(args.date)[0])
    if (receipt["scope"] != "operator_review" or receipt["delivery_date"] != args.date.isoformat()
            or receipt["quotes_sha256"] != sha256(ledger) or not snapshot <= received < gate or received > checked_at):
        raise ValueError("The archived capacity bid package failed its hash, date or receipt timing check")
    quotes, evidence = bid_inputs(args, snapshot, checked_at)
    quotes["received_utc"] = received.isoformat()
    if evidence != receipt["evidence"] or quotes.to_csv(index=False, lineterminator="\n").encode() != ledger:
        raise ValueError("Original pre-snapshot receipts do not reproduce the archived capacity bid quotes")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("issue", "verify"):
        command = commands.add_parser(name)
        command.add_argument("--date", type=date.fromisoformat, required=True)
        for path in ("model", "archive", "omie-receipts", "fundamental-receipts", "afrr-receipts", "curve-receipts", "output"):
            command.add_argument(f"--{path}", type=Path, required=True)
    args = parser.parse_args()
    require_local_execution()
    result = (issue if args.command == "issue" else verify)(args)
    print(f"Verified capacity bid quotes for {args.date} using {result['evidence']['rule']}")


if __name__ == "__main__":
    main()
