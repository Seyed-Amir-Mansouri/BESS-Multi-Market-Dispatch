"""Issue two-day shadow price forecasts with the registered day-ahead control fit."""

import argparse
import json
import platform
from datetime import date, timedelta
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, confirmed_prices, gate_times, published_history, report_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.forecast import feature_frame, fit_forecast
from bess_optimizer.fundamental_history import ARCHIVE_FIELDS, DELIVERY_HOUR, FUNDAMENTALS, RECEIVED, as_of_fundamentals
from bess_optimizer.market import DA_QUARTER_HOUR, MADRID, Market
from bess_optimizer.market_inputs import parse_csv_source, read_market_inputs, read_source
from bess_optimizer.pilot.fundamental_capture import archive_rows, coverage_at_gate, cutoff, now_utc
from bess_optimizer.pilot.omie_capture import observed_vintages
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution
from experiments.forward_prospective import PROTOCOL, SELECTION
from experiments.two_day_results import INPUTS


DAY = timedelta(days=1)
DA = Market.DAY_AHEAD
AUCTION_FIELDS = ["market", "delivery_utc", "status", "price_eur_mwh", "volume_report_issued_at"]
PRICE_FILES = ("forecasts.csv", "evidence.json")
CASH_SCREEN_INPUTS = "cash-screen-inputs.json"


def frozen_inputs():
    selection_bytes, selection_sha = read_source(SELECTION)
    lock = json.loads(PROTOCOL.read_bytes())
    if lock["selection_sha256"] != selection_sha:
        raise ValueError("The forecast selection differs from the frozen replay protocol")
    environment = {"python": platform.python_version(),
                   **{pkg: version(pkg) for pkg in ("pandas", "numpy", "lightgbm", "tzdata")}}
    if any(lock["environment"][key] != value for key, value in environment.items()):
        raise ValueError("Use the registered price model environment")
    signed = json.loads(selection_bytes)["sources"]
    directory = CALIBRATION / "prepared"
    settings_path, audit_path = directory / "settings.json", directory / "audit.json"
    for path in (Path(name) for name in signed if name.startswith("bess_optimizer/") and name.endswith(".py")):
        if fingerprint(path) != signed[path.as_posix()]:
            raise ValueError(f"Frozen price model source changed: {path}")
    records = []
    for path in (settings_path, audit_path):
        body, digest = read_source(path)
        if digest != signed[path.as_posix()]:
            raise ValueError(f"Frozen price model artifact changed: {path}")
        records.append(json.loads(body))
    settings, audit = records
    inputs, hashes = read_market_inputs(INPUTS / "omie.csv", INPUTS / "esios.csv", INPUTS / "mibgas.csv",
                                        expected=settings["day_ahead_market_inputs_sha256"], reference="frozen DA training")
    evidence = {"selection_sha256": selection_sha, "settings_sha256": signed[settings_path.as_posix()],
                "fit_audit_sha256": signed[audit_path.as_posix()], "historical_inputs_sha256": hashes,
                "environment": environment, "adapter_sha256": fingerprint(Path(__file__))}
    return inputs, settings, audit, evidence


def delivery_dates(stamps):
    return stamps.dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()


def visible_updates(source, first, earliest, snapshot):
    """Choose one complete, published and received DA report per prior delivery date."""
    revision = ["report_vintage"] if "report_vintage" in source else []
    data = source.loc[source["market"].eq(DA), [*AUCTION_FIELDS, RECEIVED, *revision]].copy()
    for field in ("delivery_utc", RECEIVED):
        data[field] = report_times(data[field])
        if data[field].isna().any():
            raise ValueError(f"The recent DA archive requires offset-aware {field} timestamps")
    data["date"] = delivery_dates(data["delivery_utc"])
    visible = data.loc[data["date"].between(earliest, first, inclusive="left") & data[RECEIVED].lt(snapshot)].copy()
    visible["price_eur_mwh"] = pd.to_numeric(visible["price_eur_mwh"], errors="raise")
    published = visible["volume_report_issued_at"] = report_times(visible["volume_report_issued_at"])
    gates = gate_times(visible["date"], DA)
    if (published.isna() | published.lt(gates) | visible[RECEIVED].lt(published)).any():
        raise ValueError("Recent DA reports need an offset-aware publication at or after their gate and at or before receipt")
    if revision and visible[revision[0]].fillna("").astype(str).str.strip().eq("").any():
        raise ValueError("Provide a vintage ID for every recent DA report")
    visible = visible.sort_values(RECEIVED).drop_duplicates([*AUCTION_FIELDS, "date", *revision])
    if visible.duplicated(["delivery_utc", "volume_report_issued_at", *revision]).any():
        raise ValueError("Conflicting DA records share the same report publication")
    confirmed = {}
    for key, group in visible.groupby(["date", "volume_report_issued_at", *revision], sort=True):
        day, publication = key[:2]
        group = group.sort_values("delivery_utc")
        timeline = pd.DatetimeIndex(DA.periods(day.date()))
        if (pd.DatetimeIndex(group["delivery_utc"]).equals(timeline) and group["status"].eq("cleared").all()
                and np.isfinite(group["price_eur_mwh"]).all()):
            available = publication, group[RECEIVED].max()
            if day in confirmed and available == confirmed[day][0]:
                raise ValueError("Different DA revisions have the same publication and receipt time")
            if day not in confirmed or available > confirmed[day][0]:
                confirmed[day] = available, group
    return (pd.concat([group for _, group in confirmed.values()], ignore_index=True) if confirmed
            else visible.iloc[0:0])


def planning_auctions(historical, recent, first, calibration_end, snapshot):
    day = pd.Timestamp(first)
    base = historical.loc[historical["market"].eq(DA), AUCTION_FIELDS].copy()
    base["delivery_utc"] = report_times(base["delivery_utc"])
    if base["delivery_utc"].isna().any() or base["delivery_utc"].duplicated().any():
        raise ValueError("The signed DA archive needs unique dated products")
    base["date"] = delivery_dates(base["delivery_utc"])
    training = base.loc[base["date"].le(calibration_end)]
    history = base.loc[base["date"].gt(calibration_end) & base["date"].lt(day)].sort_values("delivery_utc")
    history = history.assign(known_at=confirmed_prices(history)).loc[lambda rows: rows.known_at.lt(snapshot)]
    if recent is not None:
        updates = visible_updates(recent, day, calibration_end + DAY, snapshot)
        previous = history.groupby("date")["known_at"].max()
        updates = updates.loc[updates["volume_report_issued_at"].ge(updates["date"].map(previous))
                              | ~updates["date"].isin(previous.index)]
        history = pd.concat([history.loc[~history["date"].isin(updates["date"])], updates], ignore_index=True)
    preceding = day - DAY
    available = preceding in history["date"].unique()
    if preceding <= calibration_end:
        prior = training.loc[training["date"].eq(preceding)].sort_values("delivery_utc")
        available = not prior.empty and confirmed_prices(prior).lt(snapshot).all()
    if not available:
        raise ValueError("A complete, available DA report for the previous delivery day is required for the two-day prices")
    today = pd.DatetimeIndex(DA.periods(first))
    following = pd.DatetimeIndex(DA.periods(first + DAY))
    awaiting = pd.DataFrame({"market": DA.value, "delivery_utc": today.append(following), "status": "unsettled",
                             "price_eur_mwh": np.nan, "volume_report_issued_at": pd.NaT})
    return pd.concat([training[AUCTION_FIELDS], history[AUCTION_FIELDS], awaiting], ignore_index=True), today, following


def predict(first, snapshot, inputs, settings, frozen, receipts, recent=None, *, cash_screen=False):
    calibration_end = pd.Timestamp(settings["calibration_end"])
    if first < DA_QUARTER_HOUR or pd.Timestamp(first) <= calibration_end:
        raise ValueError("Price issuance needs quarter-hour delivery after the registered calibration window")
    gate = cutoff(first, DA)
    if not pd.Timestamp(frozen["day_ahead_fit"]["calibration_cutoff_utc"]) <= snapshot < gate:
        raise ValueError("The forecast snapshot must follow model calibration and precede the DA gate")
    auctions, esios, gas = inputs
    auctions, today, following = planning_auctions(auctions, recent, first, calibration_end, snapshot)
    history = feature_frame(auctions, esios, gas, as_of=DA)
    history["known_at"] = confirmed_prices(history)
    train, calibration, audit = published_history(history, pd.Timestamp(settings["train_end"]) + DAY, calibration_end + DAY)
    if audit != frozen["day_ahead_fit"]:
        raise ValueError("The DA fit differs from the registered preparation")
    rows = history.set_index("delivery_utc").loc[today].rename_axis("delivery_utc").reset_index()
    selected = as_of_fundamentals(rows, receipts, pd.Series(snapshot, index=rows.index))
    missing = selected[FUNDAMENTALS].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"Missing a pre-snapshot forecast receipt for {selected.loc[missing, 'delivery_utc'].iloc[0].isoformat()}")
    model = fit_forecast(train, calibration, use_gas=False, rolling=False)
    lead_one = model.predict(selected, calibration, update_offsets=False)
    forecast_days = today.append(following) if cash_screen else following
    forward, unknown, forward_audit = forward_forecast((auctions, esios, gas), settings, forecast_days)
    if forward_audit != frozen["second_day_fit"] or not np.isnan(unknown).all():
        raise ValueError("The frozen second-day fit or unobserved planning calendar differs")
    if not np.isfinite(lead_one).all() or not np.isfinite(forward).all():
        raise ValueError("The two-day price predictions must be finite")
    prices = pd.DataFrame({"delivery_utc": today.append(following), "price_eur_mwh": np.r_[lead_one[:, 4], forward[-len(following):]]})
    cash_inputs = None
    if cash_screen:
        scenarios = model.scenarios(lead_one, selected.quarter.to_numpy(), settings["scenarios"], int(first.strftime("%Y%m%d")))
        if not np.isfinite(scenarios).all():
            raise ValueError("The frozen cash screen requires finite first-day forecast scenarios")
        cash_inputs = {"schema": 1, "kind": "frozen_day_ahead_cash_inputs", "delivery_date": first.isoformat(),
                       "delivery_utc": today.map(pd.Timestamp.isoformat).tolist(),
                       "first_day_forward_prices_eur_mwh": forward[:len(today)].tolist(),
                       "scenario_prices_eur_mwh": scenarios.tolist()}
    return prices, lead_one, cash_inputs


def rehearsal_receipts(first, snapshot, historical):
    hours = pd.DatetimeIndex(DA.periods(first)).floor("h").unique()
    recorded = historical.assign(**{DELIVERY_HOUR: report_times(historical["delivery_utc"])})
    extracts = recorded.loc[recorded[DELIVERY_HOUR].isin(hours), [DELIVERY_HOUR, *FUNDAMENTALS]].copy()
    extracts[RECEIVED] = snapshot - pd.Timedelta(seconds=1)
    receipts = extracts.melt(id_vars=[DELIVERY_HOUR, RECEIVED], var_name="indicator", value_name="value")
    if receipts[DELIVERY_HOUR].isna().any() or not np.isfinite(receipts["value"]).all():
        raise ValueError("The rehearsal needs finite historical fundamentals")
    return receipts[ARCHIVE_FIELDS].astype({field: "datetime64[ns, UTC]" for field in (DELIVERY_HOUR, RECEIVED)})


def verify_rehearsal(first, quantiles, inputs, settings, audit, prices):
    path = CALIBRATION / "prepared/da_current_annual.csv"
    payload, checksum = read_source(path)
    if checksum != audit["prepared_files"][path.name]:
        raise ValueError("The signed historical quantiles changed")
    saved = parse_csv_source(payload, path).loc[lambda rows: rows["date"].eq(first.isoformat())].copy()
    settlement_times = report_times(saved["delivery_utc"])
    lead_one, lead_two = prices.iloc[:len(quantiles)], prices.iloc[len(quantiles):]
    reference, _, _ = forward_forecast(inputs, settings, pd.DatetimeIndex(lead_two.delivery_utc))
    if (not pd.DatetimeIndex(lead_one.delivery_utc).equals(pd.DatetimeIndex(settlement_times))
            or not np.allclose(quantiles[:, [2, 4, 6]], saved[["q10", "q50", "q90"]], atol=1e-8, rtol=0)
            or not np.allclose(lead_two.price_eur_mwh, reference, atol=1e-8, rtol=0)):
        raise ValueError("The forecast rehearsal differs from the registered control")
    return {"first_day_reference_sha256": checksum, "first_day_quantiles_verified": 3,
            "second_day_reference_intervals": len(reference), "synthetic_fundamental_receipt_times": True}


def live_price_inputs(args, snapshot, checked_at):
    receipts, hashes = archive_rows(args.receipts, args.date, args.date, checked_at, before=snapshot)
    evidence = {"fundamental_receipts_sha256": hashes}
    coverage = coverage_at_gate(receipts, args.date, DA, snapshot)
    if coverage["state"] != "ready":
        hours = ", ".join(f"{name} {count}/{coverage['required_hours']}" for name, count in coverage["available_hours"].items())
        raise ValueError(f"Incomplete pre-snapshot DA fundamentals for {args.date}: {hours}")
    recent = None
    directory = getattr(args, "omie_archive", None)
    if directory is not None:
        vintages, omie = observed_vintages(directory, args.date - 14 * DAY, args.date - DAY, (DA,),
                                           checked_at, before=snapshot)
        if not vintages:
            raise ValueError("No verified earlier OMIE DA clearing receipts are visible at the forecast snapshot")
        recent = pd.DataFrame([row for vintage in vintages for row in vintage])
        evidence.update(omie_receipts_sha256=omie["archive_sha256"], omie_uncovered=omie["uncovered"],
                        omie_source_timing_warnings=omie["source_timing_warnings"], omie_vintages=len(vintages))
    elif args.recent_auctions is not None:
        payload, digest = read_source(args.recent_auctions)
        recent = parse_csv_source(payload, args.recent_auctions)
        evidence["recent_auctions_sha256"] = digest
    return receipts, recent, evidence


def issue(args, *, clock=now_utc):
    tick = perf_counter()
    first = args.date
    rehearsal = args.command == "rehearsal"
    gate = cutoff(first, DA)
    snapshot = gate - pd.Timedelta(seconds=1) if rehearsal else clock()
    if snapshot >= gate:
        raise ValueError("The DA gate has closed. Price issuance requires a current pre-gate snapshot")
    if args.output.exists():
        raise ValueError("Choose a new output directory for each price vintage")
    recent, live_evidence = None, {}
    if not rehearsal:
        checked_at = clock()
        if not snapshot <= checked_at < gate:
            raise ValueError("The DA input check missed the gate or the clock moved backwards")
        receipts, recent, live_evidence = live_price_inputs(args, snapshot, checked_at)
    inputs, settings, audit, evidence = frozen_inputs()
    evidence.update(live_evidence)
    if rehearsal:
        label = first.isoformat()
        if not settings["test_start"] <= label <= settings["test_end"] or snapshot >= clock():
            raise ValueError("Rehearse on an already closed date in the signed historical year")
        receipts = rehearsal_receipts(first, snapshot, inputs[1])
    prices, quantiles, cash_inputs = predict(first, snapshot, inputs, settings, audit, receipts, recent,
                                            cash_screen=getattr(args, "cash_screen_inputs", False))
    if rehearsal:
        evidence["historical_verification"] = verify_rehearsal(first, quantiles, inputs, settings, audit, prices)
    received = snapshot if rehearsal else clock()
    if not snapshot <= received < gate:
        raise ValueError("The forecast finished after the DA gate or the clock moved backwards")
    prices[RECEIVED] = received.isoformat()
    csv = prices[["delivery_utc", RECEIVED, "price_eur_mwh"]].to_csv(index=False, lineterminator="\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "prices"
        staged.mkdir()
        path = staged / PRICE_FILES[0]
        path.write_bytes(csv)
        payload = {"schema": 1, "kind": "frozen_day_ahead_control_prices", "historical_rehearsal": rehearsal,
                   "delivery_date": first.isoformat(), "input_snapshot_utc": snapshot.isoformat(),
                   "received_utc": received.isoformat(), "gate_utc": gate.isoformat(), "lookahead_days": 2,
                   "forecast_intervals": len(prices), "first_day_intervals": len(quantiles),
                   "forecasts_sha256": fingerprint(path), "inputs": evidence,
                   "runtime_seconds": perf_counter() - tick}
        if cash_inputs is not None:
            inputs_path = staged / CASH_SCREEN_INPUTS
            inputs_path.write_bytes((json.dumps(cash_inputs, allow_nan=False, separators=(",", ":")) + "\n").encode())
            payload["cash_screen_inputs_sha256"] = fingerprint(inputs_path)
        (staged / PRICE_FILES[1]).write_bytes((json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        if not rehearsal and not received <= clock() < gate:
            raise ValueError("The forecast package missed the DA gate or the clock moved backwards")
        staged.rename(args.output)
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("issue", help="Produce forecasts from verified receipts before the current DA gate")
    live.add_argument("--receipts", type=Path, required=True, help="Verified ESIOS archive directory")
    auctions = live.add_mutually_exclusive_group()
    auctions.add_argument("--omie-archive", type=Path, help="Verify original OMIE receipts for earlier DA clearing reports")
    auctions.add_argument("--recent-auctions", type=Path, help="Causal normalized DA history after the frozen archive")
    rehearsal = commands.add_parser("rehearsal", help="Reproduce the forecasts of a signed historical market day")
    for command in (live, rehearsal):
        command.add_argument("--date", type=date.fromisoformat, required=True)
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--cash-screen-inputs", action="store_true", help="Save the frozen scenarios for an optional shadow comparison")
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        result = issue(args)
        print(f"Verified {result['forecast_intervals']} two-day prices for {args.date} in {result['runtime_seconds']:.2f} s")
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
