"""Reproduce the volume-specific aFRR capacity bid using only pre-gate receipts."""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from io import BytesIO, StringIO
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from xml.etree.ElementTree import ParseError
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import repeat_call_fractions
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.balancing import CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.market import MADRID, Market
from bess_optimizer.pilot.afrr_capture import SUPPLY, archive_rows, observed_values
from bess_optimizer.pilot.omie_capture import observed_vintages
from bess_optimizer.pilot.schedule import read_schedule, utc_timestamp
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers
from bess_optimizer.reserve_commitment import ReserveCommitment
from experiments.afrr_annual_backfill import capture_total_award, parse_total_award, total_award_paths
from experiments.afrr_book_input_validation import read_validated_capacity_books
from experiments.afrr_capacity_book_replay import build_bid
from experiments.afrr_curve_receipts import books_before
from experiments.afrr_fixed_quote_book_sizing import CAPACITY_FIELDS, checked_size_bid
from experiments.afrr_shadow_headroom import visible_call_history
from experiments.afrr_weekend_headroom import WEEKEND_TAIL
from experiments.afrr_weekend_shadow import verified_issued_pair
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc, sha256
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.pilot_capacity_forecast import verify as verify_capacity_forecast
from experiments.ree_afrr_i90 import capture_day, evidence_paths, read_day


CLEARING_FIELDS = (*CAPACITY_PRICES, *SUPPLY)
BID_FIELDS = ("delivery_utc", *PRICE_FIELDS, *CAPACITY_FIELDS)
BID_SECONDS = 6.
READY = "volume bids"
FALLBACK = "parent bids"


def review_capacity_gate(day):
    """Use the earlier of the two published normal schedules for review decisions."""
    return utc_timestamp(datetime.combine(day - timedelta(days=1), time(16), MADRID))


def first_complete_clearing(rows, timeline, fields=CLEARING_FIELDS):
    observed = observed_values(rows).loc[:, list(fields)]
    complete = observed.dropna()
    first_by_period = complete.reset_index().groupby("delivery_utc").received_utc.min().reindex(timeline)
    if first_by_period.isna().any():
        return None, None
    available = first_by_period.max()
    known = observed.loc[observed.index.get_level_values("received_utc") <= available]
    return available, known.groupby(level="delivery_utc").tail(1).droplevel("received_utc").reindex(timeline)


def original_awards(archive, day, snapshot):
    """Return original system allocations whose downloaded bytes were available at the snapshot."""
    i90 = archive / "i90"
    path, receipt = evidence_paths(day, i90)
    if receipt.is_file():
        record = json.loads(receipt.read_bytes())
        received = utc_timestamp(record["received_at_utc"])
        if received < snapshot:
            yield read_day(day, i90), {"source": "I90 initial award", "received_utc": received.isoformat(),
                                      "source_sha256": record["sha256"], "receipt_sha256": fingerprint(receipt)}
    path, receipt = total_award_paths(day, archive)
    if receipt.is_file():
        record = json.loads(receipt.read_bytes())
        received = utc_timestamp(record["received_at"])
        if received < snapshot:
            raw = path.read_bytes()
            awards, issued = parse_total_award(day, raw)
            if (record["delivery_date"] != day.isoformat() or record["sha256"] != sha256(raw)
                    or not Market.DAY_AHEAD.auction_gate(day) <= issued <= received or utc_timestamp(record["issued_at"]) != issued):
                raise ValueError(f"{day}: invalid original capacity award receipt")
            yield awards, {"source": "REE original aggregate award", "issued_utc": issued.isoformat(),
                           "received_utc": received.isoformat(), "source_sha256": record["sha256"],
                           "receipt_sha256": fingerprint(receipt)}


def book_history(curve_archive, capacity_archive, award_archive, delivery, snapshot, checked_at):
    first = delivery - timedelta(days=CURVE_LOOKBACK_DAYS)
    last = delivery - timedelta(days=CURVE_DELAY_DAYS)
    paths = books_before(curve_archive, first, last, snapshot)
    rows, capacity_evidence = archive_rows(capacity_archive, first, last, checked_at, snapshot, kinds=("capacity",))
    retained, clearings, coverage = [], [], []
    for day, path in paths.items():
        receipt = json.loads(path.with_name("manifest.json").read_bytes())
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        observed, market = first_complete_clearing(rows.loc[rows.delivery_utc.isin(timeline)], timeline)
        item = {"date": day.isoformat(), "curve_receipt_sha256": path.parent.name,
                "curve_received_utc": receipt["received_utc"], "curve_sha256": receipt["curve_sha256"],
                "clearing_observed_utc": observed.isoformat() if observed is not None else None}
        status = "missing complete clearing before snapshot"
        if market is not None:
            curves = read_curves(path)
            products = pd.MultiIndex.from_product([timeline, ("up", "down")])
            actual = pd.MultiIndex.from_frame(curves[["delivery_utc", "direction"]].drop_duplicates())
            if not actual.sort_values().equals(products.sort_values()):
                raise ValueError(f"{day}: the received offer book does not span the delivery grid")
            status = "latest visible curve differs from the first observed clearing"
            candidates = [(market.assign(**awards.loc[:, list(SUPPLY)]), proof)
                          for awards, proof in original_awards(award_archive, day, snapshot)]
            item["original_awards_considered"] = [proof for _, proof in candidates]
            candidates.append((market, {"source": "First complete public capacity receipt"}))
            for candidate, proof in candidates:
                if verify_curves(curves, candidate).matched.all():
                    status = "verified"
                    item["matched_award_source"] = proof["source"]
                    retained.append(path)
                    clearings.append(candidate)
                    break
        coverage.append({**item, "status": status})
    books = {}
    if retained:
        prices = pd.concat(clearings).rename_axis("delivery_utc").reset_index()
        books = read_validated_capacity_books(retained, StringIO(prices.to_csv(index=False)))
    return books, {"days": coverage, "capacity_receipts": capacity_evidence, "books": len(books)}


def observed_day_ahead(archive, day, snapshot, checked_at):
    vintages, receipts = observed_vintages(archive, day, day, (Market.DAY_AHEAD,), checked_at, before=snapshot)
    evidence = receipts["archive_sha256"]
    if not vintages:
        return None, {"receipts": evidence, "selected": None}
    latest = max(utc_timestamp(vintage[0]["received_utc"]) for vintage in vintages)
    selected = [rows for rows in vintages if utc_timestamp(rows[0]["received_utc"]) == latest]
    if len(selected) != 1:
        raise ValueError("Conflicting day-ahead clearings share their latest observed receipt time")
    frame = pd.DataFrame(selected[0]).sort_values("period")
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
    complete = (pd.DatetimeIndex(frame.delivery_utc).equals(timeline) and frame.status.eq("cleared").all()
                and np.isfinite(frame[["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]]).all().all())
    record = {"receipts": evidence, "selected": str(frame.report_vintage.iat[0]), "observed_utc": latest.isoformat(),
              "complete": bool(complete)}
    if not complete:
        return None, record
    return frame, record


def capacity_prices(args, day, timeline, snapshot, checked_at):
    proof_args = SimpleNamespace(date=day, model=args.capacity_model, archive=args.capacity_forecasts,
                                 omie_receipts=args.omie_receipts, fundamental_receipts=args.fundamentals,
                                 afrr_receipts=args.afrr_receipts)
    proof = verify_capacity_forecast(proof_args, clock=lambda: checked_at)
    payload = (args.capacity_forecasts / f"{day}.zip").read_bytes()
    if sha256(payload) != proof["forecast_sha256"]:
        raise ValueError("The verified capacity forecast changed while preparing the bid")
    with ZipFile(BytesIO(payload)) as package:
        price = pd.read_csv(package.open("quotes.csv"))
    price["delivery_utc"] = price.delivery_utc.map(utc_timestamp)
    if not pd.DatetimeIndex(price.delivery_utc).equals(timeline) or not price.received_utc.map(utc_timestamp).le(snapshot).all():
        raise ValueError("The archived capacity forecast must cover the delivery day and precede the bid snapshot")
    return price.set_index("delivery_utc"), proof["forecast_sha256"]


@dataclass(frozen=True)
class BidInputs:
    battery: Battery
    position: np.ndarray
    prices: pd.DataFrame
    duty: np.ndarray | None
    menu: dict
    evidence: dict
    fallback: str | None


def bid_inputs(args, day, snapshot, checked_at):
    label = day.isoformat()
    path = args.shadow / f"{label}.json"
    pack = verified_issued_pair(path, day, args.weekend_record, args.forecasts / label,
                                args.comparisons / label, args.afrr_receipts, clock=lambda: checked_at)
    if utc_timestamp(pack["received_utc"]) >= snapshot:
        raise ValueError("The weekend day-ahead schedule must precede the bid snapshot")
    schedule = pack["paired_schedules"][WEEKEND_TAIL]
    rows = read_schedule(schedule)
    timeline = pd.DatetimeIndex(rows.delivery_utc)
    battery = Battery(**{**schedule["battery"], "terminal_soc_mwh": schedule["closing_soc_mwh"]})
    position = (rows.exported_mwh - rows.imported_mwh).to_numpy()
    day_ahead, da_evidence = observed_day_ahead(args.omie_receipts, day, snapshot, checked_at)
    prices, forecast_sha = capacity_prices(args, day, timeline, snapshot, checked_at)
    history, activation = visible_call_history(args.afrr_receipts, day, utc_timestamp(pack["snapshot_utc"]), checked_at)
    duty = repeat_call_fractions(history, timeline) if history is not None else None
    evidence = {"weekend_schedule_sha256": fingerprint(path), "day_ahead": da_evidence,
                "capacity_forecast_sha256": forecast_sha, "activation_receipts": activation}
    menu, fallback = {}, None
    recovery = len(timeline) - RECOVERY_QUARTERS
    zero = np.zeros(len(timeline))
    if day_ahead is None:
        fallback = "day-ahead position unconfirmed"
    elif duty is None:
        fallback = "insufficient earlier activation receipts"
    elif not ReserveCommitment(zero, zero, 1, 2.).baseline_is_feasible(position, np.full(len(zero), .25), battery, recovery, None):
        fallback = "short recovery unavailable"
    else:
        books, proof = book_history(args.curve_receipts, args.afrr_receipts, args.original_awards, day, snapshot, checked_at)
        quantiles = np.stack([prices[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
        if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0.).any():
            raise ValueError("The reserve forecast must supply an ordered quantile grid for each product")
        offers = capacity_offers(books, timeline, quantiles, (battery.export_mw, battery.import_mw))
        menu, used = offers if offers is not None else ({}, None)
        evidence.update(book_history=proof, selected_books=used)
        if not menu:
            fallback = "insufficient earlier offer books"
    return BidInputs(battery, position, prices, duty, menu, evidence, fallback)


def verify_offers(frame, inputs):
    if tuple(frame.columns) != BID_FIELDS or not pd.DatetimeIndex(frame.delivery_utc).equals(inputs.prices.index):
        raise ValueError("Issued reserve offers need the exact delivery grid and bid columns")
    amounts = frame[list(CAPACITY_FIELDS)].to_numpy(dtype=float)
    quotes = frame[list(PRICE_FIELDS)].to_numpy(dtype=float)
    if not np.isfinite([amounts, quotes]).all() or (amounts < 0.).any() or (amounts != np.rint(amounts)).any():
        raise ValueError("Reserve offers require whole MW and finite prices")
    if (amounts > [inputs.battery.export_mw, inputs.battery.import_mw]).any() or amounts[-RECOVERY_QUARTERS:].any():
        raise ValueError("Reserve offers exceed qualified power or use a charge recovery quarter")
    expected = 0.
    for t, side in np.argwhere(amounts > 0):
        offered = next((offer for offer in inputs.menu.get((t, side), ()) if offer.mw == amounts[t, side]), None)
        if offered is None or offered.quote_eur_mw != quotes[t, side]:
            raise ValueError("A reserve offer differs from the verified pre-gate size and price menu")
        expected += offered.expected_capacity_eur
    commitment = ReserveCommitment(*amounts.T, 1, 2., repeat_fractions=inputs.duty,
                                    combine_full_call=True, mode_specific_efficiency=True)
    if not commitment.baseline_is_feasible(inputs.position, np.full(len(frame), .25),
                                           inputs.battery, len(frame) - RECOVERY_QUARTERS, None):
        raise ValueError("The issued offers fail the independent battery and recovery check")
    return expected


def issue(args, rule, *, clock=now_utc):
    started = perf_counter()
    gate = review_capacity_gate(args.date)
    snapshot, checked_at = clock(), clock()
    check_window(rule, args.date, snapshot, checked_at, gate)
    inputs = bid_inputs(args, args.date, snapshot, checked_at)
    bids, fallback, expected, solver_note = None, inputs.fallback, None, None
    if fallback is None:
        solver = make_solver("gurobi")
        solver[1].options["Threads"] = 1
        outcome, solver_note = checked_size_bid(
            lambda: build_bid(inputs.prices.index, inputs.prices, inputs.position, inputs.battery, solver,
                              inputs.duty, inputs.menu, rule["bid_seconds"]), solver)
        if outcome is None:
            fallback = "capacity solve has no verified bid"
        else:
            offers, _, _ = outcome
            bids = offers.reset_index()[list(BID_FIELDS)]
            expected = verify_offers(bids, inputs)
    received = clock()
    check_window(rule, args.date, snapshot, received, gate)
    if checked_at > received:
        raise ValueError("The bid receipt clock moved backwards")
    payload = bids.to_csv(index=False, lineterminator="\n").encode() if bids is not None else b""
    result = {"scope": "operator_review", "delivery_date": args.date.isoformat(), "recipe_sha256": fingerprint(args.record),
              "snapshot_utc": snapshot.isoformat(), "received_utc": received.isoformat(), "gate_utc": gate.isoformat(),
              "policy": READY if bids is not None else FALLBACK, "fallback": fallback, "solver_check": solver_note,
              "offers_sha256": sha256(payload), "evidence": inputs.evidence, "expected_capacity_eur": expected,
              "runtime_seconds": perf_counter() - started}

    def check_publication():
        published = clock()
        check_window(rule, args.date, snapshot, published, gate)
        if published < received:
            raise ValueError("The bid publication clock moved backwards")

    data = BytesIO()
    with ZipFile(data, "w", compression=ZIP_DEFLATED) as package:
        package.writestr("offers.csv", payload)
        package.writestr("receipt.json", json_bytes(result))
    atomic_create(args.output, data.getvalue(), validate_publication=check_publication)
    return result


def check_window(rule, day, snapshot, received, gate):
    if not (rule["window"][0] <= day.isoformat() <= rule["window"][1]
            and utc_timestamp(rule["locked_at_utc"]) <= snapshot <= received < gate):
        raise ValueError("Issue the volume-specific bids within the frozen study and before the capacity gate")


def verify(args, rule, *, clock=now_utc):
    checked_at = clock()
    gate = review_capacity_gate(args.date)
    with ZipFile(args.output) as package:
        if sorted(package.namelist()) != ["offers.csv", "receipt.json"]:
            raise ValueError("The volume bid package has unexpected entries")
        payload, result = package.read("offers.csv"), json.loads(package.read("receipt.json"))
    snapshot, received = (utc_timestamp(result[field]) for field in ("snapshot_utc", "received_utc"))
    check_window(rule, args.date, snapshot, received, gate)
    if (result["scope"] != "operator_review" or result["delivery_date"] != args.date.isoformat()
            or result["recipe_sha256"] != fingerprint(args.record) or utc_timestamp(result["gate_utc"]) != gate
            or result["offers_sha256"] != sha256(payload) or received > checked_at
            or not np.isfinite(result["runtime_seconds"]) or result["runtime_seconds"] < 0.):
        raise ValueError("The volume bid receipt failed its hash, date or timing check")
    inputs = bid_inputs(args, args.date, snapshot, checked_at)
    if inputs.evidence != result["evidence"]:
        raise ValueError("The original pre-gate receipt evidence cannot be reproduced")
    if result["policy"] == READY and inputs.fallback is None and result["fallback"] is None:
        offers = pd.read_csv(BytesIO(payload))
        offers["delivery_utc"] = offers.delivery_utc.map(utc_timestamp)
        expected = verify_offers(offers, inputs)
        if not np.isclose(expected, result["expected_capacity_eur"], rtol=0, atol=1e-8):
            raise ValueError("The issued expected capacity receipts do not reconcile to the offer menu")
    elif (result["policy"] == FALLBACK and not payload and result["expected_capacity_eur"] is None
          and result["fallback"] == (inputs.fallback or "capacity solve has no verified bid")):
        offers = None
    else:
        raise ValueError("The issued volume bid policy contradicts its pre-gate evidence")
    return result, inputs, offers


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    audit = commands.add_parser("audit-history")
    audit.add_argument("--date", type=date.fromisoformat, required=True)
    audit.add_argument("--as-of")
    for name in ("curve-receipts", "afrr-receipts", "original-awards"):
        audit.add_argument(f"--{name}", type=Path, required=True)
    capture = commands.add_parser("capture-original")
    capture.add_argument("--date", type=date.fromisoformat, required=True)
    capture.add_argument("--original-awards", type=Path, required=True)
    args = parser.parse_args(argv)
    require_local_execution()
    checked = now_utc()
    if args.action == "capture-original":
        token = os.environ.get("ESIOS_API_KEY")
        if not token:
            parser.error("Set ESIOS_API_KEY to capture REE original capacity awards")
        if checked < review_capacity_gate(args.date):
            parser.error("Collect the original award after the capacity bid cutoff")
        failures = []
        try:
            result = capture_total_award(args.date, args.original_awards, token, None)
            if result in {"downloaded", "cached"}:
                print(f"{args.date}: REE original aggregate award {result}")
                return
            failures.append(result)
        except (ValueError, OSError, ParseError) as error:
            failures.append(str(error))
        try:
            result = capture_day(args.date, args.original_awards / "i90", token)
        except (ValueError, OSError, BadZipFile) as error:
            failures.append(str(error))
            parser.exit(1, f"{args.date}: no verified original award. {' / '.join(failures)}\n")
        print(f"{args.date}: verified I90 initial awards for {len(result)} quarters")
        return
    snapshot = utc_timestamp(args.as_of) if args.as_of else checked
    if snapshot > checked or snapshot > review_capacity_gate(args.date):
        parser.error("Choose an observed snapshot at or before the capacity gate")
    _, coverage = book_history(args.curve_receipts, args.afrr_receipts, args.original_awards, args.date, snapshot, checked)
    print(json.dumps({"delivery": args.date.isoformat(), "snapshot_utc": snapshot.isoformat(), **coverage}, indent=2))


if __name__ == "__main__":
    main()
