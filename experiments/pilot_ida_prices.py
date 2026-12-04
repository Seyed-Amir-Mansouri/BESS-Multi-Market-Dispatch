"""Build gate-timestamped IDA forecasts for the owner shadow order review."""

import argparse
import json
import pickle
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times, report_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import AUCTIONS, make_auction_stages, prepare_auction_forecast
from bess_optimizer.fundamental_history import FUNDAMENTALS, as_of_fundamentals
from bess_optimizer.ida1 import spread_frame
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import parse_csv_source, read_source
from bess_optimizer.pilot.fundamental_capture import archive_rows, cutoff, now_utc
from bess_optimizer.pilot.imbalance_capture import archive_rows as imbalance_archive_rows, delivery_periods, paired_vintages
from bess_optimizer.pilot.intraday import confirmed_after, forecast_snapshot, periods_for
from bess_optimizer.pilot.omie_capture import verify_capture
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution
from experiments.pilot_da_prices import AUCTION_FIELDS, DAY, delivery_dates, frozen_inputs, rehearsal_receipts


DA = Market.DAY_AHEAD
SETTLEMENT = ["imbalance_up", "imbalance_down"]
FIELDS = [*AUCTION_FIELDS, "cleared_buy_mw", "cleared_sell_mw"]
FIT_CHECK_DAY = "2026-07-18"


def relevant_markets(market, historic):
    return (DA, market) if historic else (DA, *AUCTIONS[:AUCTIONS.index(market)])


def checked_reports(directory, first, market, snapshot, checked_at):
    days_and_markets = ((timestamp.date(), earlier) for timestamp in pd.date_range(first - 31 * DAY, first)
                        for earlier in relevant_markets(market, timestamp.date() < first))
    rows, hashes = observed_auctions(directory, days_and_markets, snapshot, checked_at)
    return rows[FIELDS], hashes


def observed_auctions(directory, days_and_markets, snapshot, checked_at):
    reports, hashes = [], {}
    for day, earlier in days_and_markets:
        folder = directory / day.isoformat() / earlier.value
        available, content = None, None
        for path in sorted(folder.glob("*.zip")):
            rows, proof = verify_capture(path, day, earlier, checked_at)
            seen = pd.Timestamp(proof["available_utc"])
            if seen >= snapshot:
                continue
            hashes[path.relative_to(directory).as_posix()] = path.stem
            if available == seen and rows != content:
                raise ValueError(f"{day} {earlier}: different OMIE results share the same receipt time")
            if available is None or seen > available:
                available, content = seen, rows
        if content is not None:
            # The verified receipt is the conservative availability bound, including for suspect source headers.
            for row in content:
                row["volume_report_issued_at"] = available.isoformat()
            reports.extend(content)
    if not reports:
        raise ValueError("No verified earlier OMIE results are visible at the forecast snapshot")
    frame = pd.DataFrame(reports, columns=[*FIELDS, "duration_minutes"])
    frame["delivery_utc"] = report_times(frame["delivery_utc"])
    frame[["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]] = frame[
        ["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]].astype(float)
    return frame, hashes


def checked_imbalance(historical, recent, snapshot):
    if recent is not None:
        for name in ("delivery_utc", "received_utc"):
            recent[name] = report_times(recent[name])
            if recent[name].isna().any():
                raise ValueError(f"Imbalance vintages require offset-aware {name} timestamps")
        observed = recent.loc[recent["received_utc"].lt(snapshot)].copy()
        if (observed["received_utc"].lt(observed["delivery_utc"] + pd.Timedelta(minutes=15)).any()
                or observed.duplicated(["delivery_utc", "received_utc"]).any()):
            raise ValueError("Imbalance prices need unique vintages received after delivery")
        past = delivery_dates(observed["delivery_utc"]).dt.date
        expected = {stamp for day in past.unique() for stamp in delivery_periods(day)}
        if not observed["delivery_utc"].isin(expected).all():
            raise ValueError("Imbalance receipts must match Spanish quarter-hour products")
        observed[SETTLEMENT] = observed[SETTLEMENT].astype(float)
        if not np.isfinite(observed[SETTLEMENT]).all().all():
            raise ValueError("Both observed imbalance price directions must be finite")
        observed = observed.sort_values("received_utc").drop_duplicates("delivery_utc", keep="last")
        historical = pd.concat([historical.loc[~historical["delivery_utc"].isin(observed["delivery_utc"])],
                                observed[["delivery_utc", *SETTLEMENT]]])
    return historical.set_index("delivery_utc")[SETTLEMENT]


def forecast_history(historical, recent, day, market, snapshot, rehearsal):
    dates = delivery_dates(historical["delivery_utc"])
    target = pd.Timestamp(day)
    past = dates.between(target - 31 * DAY, target, inclusive="left") & historical["market"].isin(relevant_markets(market, True))
    earlier = dates.eq(target) & historical["market"].isin(relevant_markets(market, False))
    rows = historical.loc[past | earlier, FIELDS].copy()
    issued = report_times(rows["volume_report_issued_at"])
    if rehearsal:
        rows = rows.loc[~issued.ge(snapshot)]
    else:
        historical_dates = delivery_dates(rows["delivery_utc"])
        own_cutoffs = pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns, UTC]")
        for earlier in relevant_markets(market, False) + (market,):
            selected = rows["market"].eq(earlier)
            own_cutoffs.loc[selected] = gate_times(historical_dates.loc[selected], earlier).astype("datetime64[ns, UTC]")
        # Current-day results require real receipts, even when a historical archive already covers the date.
        rows = rows.loc[issued.ge(own_cutoffs) & issued.lt(snapshot) & historical_dates.lt(target)]
    if recent is not None:
        keys = ["market", "delivery_utc"]
        rows = pd.concat([rows, recent], ignore_index=True).drop_duplicates(keys, keep="last")
    return rows


def known_auction_frame(auctions, esios, gas, market, imbalance):
    frame = spread_frame(auctions, esios, gas, market, as_of=market).join(imbalance, on="delivery_utc", validate="one_to_one")
    for earlier in AUCTIONS[:AUCTIONS.index(market)]:
        book = auctions.loc[auctions["market"].eq(earlier)].set_index("delivery_utc")
        prior = book.reindex(frame["delivery_utc"]).reset_index(drop=True)
        issued = confirmed_issues(prior["volume_report_issued_at"], gate_times(frame["date"], earlier))
        available = issued.lt(frame["gate"]) & prior["status"].eq("cleared")
        frame[f"{earlier.value.lower()}_known_spread"] = prior["price_eur_mwh"].where(available) - frame["da_price"]
    return frame


def predict(day, market, snapshot, inputs, settings, receipts, *, recent=None, settlement=None, rehearsal=False):
    auctions, esios, gas = inputs
    auctions = auctions.assign(delivery_utc=report_times(auctions["delivery_utc"]))
    esios = esios.assign(delivery_utc=report_times(esios["delivery_utc"]))
    calendar = periods_for(market, day)
    known = forecast_history(auctions, recent, day, market, snapshot, rehearsal)
    imbalance = checked_imbalance(esios, settlement, snapshot)
    frame = known_auction_frame(known, esios, gas, market, imbalance)
    required = pd.DatetimeIndex(DA.periods(day))
    da = frame.loc[frame["date"].eq(pd.Timestamp(day))]
    if not pd.DatetimeIndex(da["delivery_utc"]).equals(required) or not da["da_known"].all():
        raise ValueError("The forecast needs a verified complete DA result before this IDA snapshot")
    target = da.loc[da["delivery_utc"].isin(calendar)].copy()
    if target["ida_price"].notna().any():
        raise ValueError("The selected IDA result must be unobserved when issuing its forecast")
    refreshed = as_of_fundamentals(target, receipts, pd.Series(snapshot, index=target.index))
    if not np.isfinite(refreshed[FUNDAMENTALS]).all().all():
        raise ValueError("Every eligible IDA hour needs a verified pre-snapshot fundamental forecast")
    fit_data = {**settings, "test_start": FIT_CHECK_DAY, "test_end": FIT_CHECK_DAY}
    fit = prepare_auction_forecast(auctions, esios, gas, market, esios.set_index("delivery_utc")[SETTLEMENT], fit_data)
    model = fit[3]
    estimates = model.predict(refreshed, refreshed, update_offsets=False) + refreshed["da_price"].to_numpy()[:, None]
    stage = make_auction_stages((frame, refreshed, estimates, model, None), settings["scenarios"])[pd.Timestamp(day)]
    return stage, fit[-1]["published_history"]


def verify_stage(day, market, audit, stage):
    path = CALIBRATION / "prepared/stages_current.pickle"
    payload, digest = read_source(path)
    if digest != audit["prepared_files"][path.name]:
        raise ValueError("The signed historical IDA forecast stages changed")
    old, prices, economics = pickle.loads(payload)[market][pd.Timestamp(day)]
    rows, quantiles, measured = stage
    values = (quantiles, *measured)
    reference = (prices, *economics)
    if (not rows.index.equals(old.index) or any(np.asarray(a).shape != np.asarray(b).shape
            or not np.allclose(a, b, atol=1e-8, rtol=0.) for a, b in zip(values, reference, strict=True))):
        raise ValueError(f"The {market} rehearsal differs from the signed forecast, depth or recovery evidence")
    return digest


def issue(args, *, clock=now_utc):
    started = perf_counter()
    day, market = args.date, Market(args.market)
    gate = cutoff(day, market)
    rehearsal = args.command == "rehearsal"
    snapshot = gate - pd.Timedelta(seconds=1) if rehearsal else clock()
    if not confirmed_after(market, day) <= snapshot < gate:
        raise ValueError("Issue the IDA forecast after the preceding gates and before its own gate closes")
    if args.output.exists():
        raise ValueError("Choose a fresh IDA forecast output directory")
    inputs, settings, audit, evidence = frozen_inputs()
    evidence["adapter_sha256"] = fingerprint(Path(__file__))
    if pd.Timestamp(day) <= pd.Timestamp(settings["calibration_end"]):
        raise ValueError("IDA price forecasts require delivery dates after the registered calibration window")
    recent = settlement = None
    if rehearsal:
        if not settings["test_start"] <= day.isoformat() <= settings["test_end"] or snapshot >= clock():
            raise ValueError("Choose a closed rehearsal date from the signed historical year")
        receipts = rehearsal_receipts(day, snapshot, inputs[1])
        evidence["synthetic_fundamental_receipt_times"] = True
    else:
        receipts, hashes = archive_rows(args.fundamentals, day, day, snapshot)
        evidence["fundamental_receipts_sha256"] = hashes
        recent, hashes = checked_reports(args.auctions, day, market, snapshot, clock())
        evidence["omie_receipts_sha256"] = hashes
        if args.imbalance is not None:
            body, evidence["imbalance_sha256"] = read_source(args.imbalance)
            settlement = parse_csv_source(body, args.imbalance)
        elif getattr(args, "imbalance_archive", None) is not None:
            imbalance_rows, hashes = imbalance_archive_rows(
                args.imbalance_archive, day - 31 * DAY, day - 3 * DAY, clock(), before=snapshot)
            settlement = paired_vintages(imbalance_rows)
            evidence["imbalance_receipts_sha256"] = hashes
    stage, history = predict(day, market, snapshot, inputs, settings, receipts, recent=recent, settlement=settlement,
                             rehearsal=rehearsal)
    if rehearsal:
        evidence["signed_stage_sha256"] = verify_stage(day, market, audit, stage)
    rows, quantiles, (volume, premiums, paths) = stage
    received = snapshot if rehearsal else clock()
    if not rehearsal and not snapshot <= received < gate:
        raise ValueError("The IDA forecast finished after its gate or the clock moved backwards")
    forecast = {"delivery_date": day.isoformat(), "market": market.value, "received_utc": received.isoformat(),
                "delivery_utc": [value.isoformat() for value in rows.index], "quantiles_eur_mwh": quantiles.tolist(),
                "price_scenarios_eur_mwh": paths.tolist(), "opposing_market_sell_mw": volume[:, 0].tolist(),
                "opposing_market_buy_mw": volume[:, 1].tolist(), "recovery_premiums_eur_mwh": premiums.tolist()}
    payload = (json.dumps(forecast, allow_nan=False, separators=(",", ":")) + "\n").encode()
    forecast_snapshot(payload, day, market, periods_for(market, day))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "forecast"
        staged.mkdir()
        target = staged / "forecast.json"
        target.write_bytes(payload)
        record = {"schema": 1, "kind": "frozen_ida_control_forecast", "market": market.value, "delivery_date": day.isoformat(),
                  "historical_rehearsal": rehearsal, "input_snapshot_utc": snapshot.isoformat(), "gate_utc": gate.isoformat(),
                  "received_utc": received.isoformat(), "forecast_sha256": fingerprint(target), "fit_history": history,
                  "inputs": evidence, "intervals": len(rows), "scenarios": len(paths), "runtime_seconds": perf_counter() - started}
        (staged / "evidence.json").write_bytes((json.dumps(record, indent=2, allow_nan=False) + "\n").encode())
        if not rehearsal and not received <= clock() < gate:
            raise ValueError("The IDA forecast package missed its gate or the clock moved backwards")
        staged.rename(args.output)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("issue", help="Issue a forecast from current, verified market receipts")
    live.add_argument("--fundamentals", type=Path, required=True, help="Verified ESIOS forecast archive")
    live.add_argument("--auctions", type=Path, required=True, help="Verified OMIE receipt archive")
    imbalance = live.add_mutually_exclusive_group()
    imbalance.add_argument("--imbalance", type=Path, help="Observed imbalance prices with offset-aware receipt times")
    imbalance.add_argument("--imbalance-archive", type=Path, help="Verified ESIOS imbalance receipt archive")
    rehearsal = commands.add_parser("rehearsal", help="Reproduce a signed historical forecast and risk inputs")
    for command in (live, rehearsal):
        command.add_argument("--market", choices=AUCTIONS, required=True)
        command.add_argument("--date", type=date.fromisoformat, required=True)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        result = issue(args)
        print(f"Verified {result['intervals']} {args.market} prices and {result['scenarios']} joint scenarios "
              f"for {args.date} in {result['runtime_seconds']:.2f} s")
    except (ValueError, KeyError, OSError, TypeError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
