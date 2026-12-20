"""Freeze and issue the earlier aFRR capacity forecasts used for day-ahead dispatch."""

import argparse
import json
from datetime import date
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.forecast import FEATURES, Forecast, feature_frame, fit_forecast
from bess_optimizer.fundamental_history import FUNDAMENTALS, RECEIVED, as_of_fundamentals
from bess_optimizer.market import Market
from bess_optimizer.pilot.schedule import utc_timestamp
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc, sha256
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.pilot_da_prices import live_price_inputs, planning_auctions


PLAN = Path("docs/afrr-strategy-study.json")
HISTORY = Path("data/fresh/day_ahead_study")
HISTORICAL = {name: HISTORY / f"{name}_combined.csv" for name in ("omie", "esios", "mibgas")}
TARGETS = Path("data/balancing.csv")
BENCHMARK = Path("runs/balancing_august/intervals.csv")
TRAIN_END = "2026-05-31"
CALIBRATION_END = "2026-07-31"
QUOTE_FIELDS = tuple(f"{name}_{level}" for name in CAPACITY_PRICES for level in ("q10", "q50", "q90"))
QUOTE_INDICES = [2, 4, 6]


def gate(day):
    return utc_timestamp(Market.DAY_AHEAD.auction_gate(day))


def first_validation_gate():
    registration = json.loads(PLAN.read_bytes())["untouched_evaluation"]
    return gate(date.fromisoformat(registration["start"]))


def locked_code():
    paths = (Path(__file__), PLAN, Path("experiments/pilot_da_prices.py"), Path("experiments/capacity_gate_evidence.py"),
             *(Path("bess_optimizer") / name for name in ("balancing.py", "forecast.py", "auction_history.py", "fundamental_history.py",
                                                          "market.py", "pilot/omie_capture.py", "pilot/fundamental_capture.py")))
    return {path.as_posix(): fingerprint(path) for path in paths}


def environment():
    return {name: version(name) for name in ("lightgbm", "numpy", "pandas", "tzdata")}


def historical_inputs():
    return {name: pd.read_csv(path) for name, path in HISTORICAL.items()}


def fit_registered():
    data = historical_inputs()
    features = feature_frame(data["omie"], data["esios"], data["mibgas"], as_of=Market.DAY_AHEAD)
    market = pd.read_csv(TARGETS, usecols=["delivery_utc", *CAPACITY_PRICES])
    market["delivery_utc"] = pd.to_datetime(market.delivery_utc, utc=True, format="mixed")
    frame = features.join(market.set_index("delivery_utc"), on="delivery_utc", validate="one_to_one")
    saved = pd.read_csv(BENCHMARK, usecols=["delivery_utc", *QUOTE_FIELDS])
    saved["delivery_utc"] = pd.to_datetime(saved.delivery_utc, utc=True, format="mixed")
    test = frame.set_index("delivery_utc").loc[pd.DatetimeIndex(saved.delivery_utc)]
    models = {}
    for name in CAPACITY_PRICES:
        training = frame.loc[frame.date.le(TRAIN_END)].assign(price_eur_mwh=lambda x: x[name])
        calibration = frame.loc[frame.date.gt(TRAIN_END) & frame.date.le(CALIBRATION_END)].assign(price_eur_mwh=lambda x: x[name])
        fit = fit_forecast(training, calibration, use_gas=False, rolling=False, min_complete_days=0)
        prices = fit.predict(test, calibration)[:, QUOTE_INDICES]
        columns = [field for field in QUOTE_FIELDS if field.startswith(name)]
        if not np.allclose(prices, saved[columns], atol=1e-8, rtol=0):
            raise ValueError(f"{name}: the rebuilt DA capacity forecast differs from the signed August archive")
        models[name] = {"boosters": [model.model_to_string() for model in fit.models], "offsets": fit.offsets.tolist()}
    return models, len(saved)


def freeze(model_path, *, clock=now_utc):
    cutoff = first_validation_gate()
    if clock() >= cutoff:
        raise ValueError("The untouched window already opened. Register a fresh window before freezing the model.")
    paths = (*HISTORICAL.values(), TARGETS, BENCHMARK)
    raw_hashes = {path.as_posix(): fingerprint(path) for path in paths}
    models, compared = fit_registered()
    if any(fingerprint(Path(path)) != digest for path, digest in raw_hashes.items()):
        raise ValueError("Historical input changed while fitting the earlier capacity forecast")
    signed = clock()
    if signed >= cutoff:
        raise ValueError("The model was not completed before the first gate")
    model = {"kind": "afrr_capacity_before_day_ahead", "train_end": TRAIN_END, "calibration_end": CALIBRATION_END,
             "locked_at_utc": signed.isoformat(), "first_validation_gate_utc": cutoff.isoformat(),
             "code": locked_code(), "environment": environment(), "training_sources": raw_hashes,
             "reproduced_historical_quarters": compared, "models": models}
    atomic_create(model_path, json_bytes(model))
    return model_path, compared


def load_model(path):
    payload = path.read_bytes()
    model = json.loads(payload)
    cutoff = first_validation_gate()
    if (model.get("kind") != "afrr_capacity_before_day_ahead" or model["code"] != locked_code()
            or model["environment"] != environment() or model["first_validation_gate_utc"] != cutoff.isoformat()
            or utc_timestamp(model["locked_at_utc"]) >= cutoff or model["train_end"] != TRAIN_END
            or model["calibration_end"] != CALIBRATION_END):
        raise ValueError("Use the original earlier-capacity modeling code and environment frozen before the validation gate")
    auction = HISTORICAL["omie"]
    if fingerprint(auction) != model["training_sources"][auction.as_posix()]:
        raise ValueError("The historical OMIE archive no longer matches the frozen model")
    fits = {name: Forecast([lgb.Booster(model_str=source) for source in info["boosters"]], FEATURES,
                           np.array(info["offsets"]), np.empty((0, 96)), False) for name, info in model["models"].items()}
    return fits, sha256(payload), utc_timestamp(model["locked_at_utc"])


def predict(fits, historical, recent, fundamentals, day, snapshot):
    auctions, timeline, _ = planning_auctions(historical, recent, day, pd.Timestamp(CALIBRATION_END), snapshot)
    empty_fundamentals = pd.DataFrame(columns=["delivery_utc", *FUNDAMENTALS])
    empty_gas = pd.DataFrame(columns=["gas_delivery_date", "gas_eur_mwh"])
    features = feature_frame(auctions, empty_fundamentals, empty_gas, as_of=Market.DAY_AHEAD)
    rows = features.set_index("delivery_utc").loc[timeline].rename_axis("delivery_utc").reset_index()
    rows = as_of_fundamentals(rows, fundamentals, pd.Series(snapshot, index=rows.index))
    if not np.isfinite(rows[FUNDAMENTALS]).all().all() or not rows.price_eur_mwh.isna().all():
        raise ValueError(f"{day}: the forecast requires complete pre-snapshot fundamentals and an uncleared delivery grid")
    result = rows[["delivery_utc"]].copy()
    for name in CAPACITY_PRICES:
        fields = [field for field in QUOTE_FIELDS if field.startswith(name)]
        result[fields] = fits[name].predict(rows, rows.iloc[:0])[:, QUOTE_INDICES]
    if not np.isfinite(result[list(QUOTE_FIELDS)]).all().all():
        raise ValueError(f"{day}: the earlier capacity forecast contains nonfinite quotes")
    return result


def reproduce(args, fits, snapshot, checked_at):
    fundamentals, recent, provenance = live_price_inputs(args, snapshot, checked_at)
    quotes = predict(fits, pd.read_csv(HISTORICAL["omie"]), recent, fundamentals, args.date, snapshot)
    return quotes, provenance


def issue(args, *, clock=now_utc):
    snapshot = clock()
    cutoff = gate(args.date)
    if snapshot >= cutoff:
        raise ValueError("Issue capacity prices before the corresponding day-ahead gate")
    fits, model_hash, signed = load_model(args.model)
    checked_at = clock()
    if not signed <= snapshot <= checked_at < cutoff:
        raise ValueError("The model or receipt check missed the day-ahead gate")
    quotes, evidence = reproduce(args, fits, snapshot, checked_at)
    received = clock()
    if not checked_at <= received < cutoff:
        raise ValueError("The earlier capacity forecast completed after its day-ahead gate")
    quotes[RECEIVED] = received.isoformat()
    forecast = quotes.to_csv(index=False, lineterminator="\n").encode()
    meta = {"date": args.date.isoformat(), "model_sha256": model_hash, "forecast_sha256": sha256(forecast),
            "input_cutoff_utc": snapshot.isoformat(), "received_utc": received.isoformat(), "provenance": evidence}
    target = args.archive / f"{args.date}.zip"

    def check_publication():
        if not received <= clock() < cutoff:
            raise ValueError("The earlier capacity forecast missed its archive deadline")

    payload = BytesIO()
    with ZipFile(payload, "w", compression=ZIP_DEFLATED) as book:
        book.writestr("forecast.csv", forecast)
        book.writestr("receipt.json", json_bytes(meta))
    atomic_create(target, payload.getvalue(), validate_publication=check_publication)
    return target


def verify(args, *, clock=now_utc):
    checked = clock()
    target = args.archive / f"{args.date}.zip"
    fits, model_hash, locked = load_model(args.model)
    with ZipFile(target) as book:
        if sorted(book.namelist()) != ["forecast.csv", "receipt.json"]:
            raise ValueError(f"{target}: the forecast package has unexpected entries")
        forecast, meta = book.read("forecast.csv"), json.loads(book.read("receipt.json"))
    snapshot, received = (utc_timestamp(meta[key]) for key in ("input_cutoff_utc", "received_utc"))
    if (meta["model_sha256"] != model_hash or meta["forecast_sha256"] != sha256(forecast)
            or meta["date"] != args.date.isoformat() or not locked <= snapshot <= received < gate(args.date) or received > checked):
        raise ValueError(f"{target}: the forecast failed the model, hash or timing check")
    rebuilt, evidence = reproduce(args, fits, snapshot, checked)
    rebuilt[RECEIVED] = received.isoformat()
    if evidence != meta["provenance"] or rebuilt.to_csv(index=False, lineterminator="\n").encode() != forecast:
        raise ValueError(f"{target}: original pre-snapshot receipts do not reproduce the forecast")
    return target, rebuilt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    frozen = commands.add_parser("freeze")
    frozen.add_argument("--model", type=Path, required=True)
    for command in ("issue", "verify"):
        action = commands.add_parser(command)
        action.add_argument("--model", type=Path, required=True)
        action.add_argument("--date", type=date.fromisoformat, required=True)
        action.add_argument("--archive", type=Path, required=True)
        action.add_argument("--receipts", type=Path, required=True)
        action.add_argument("--omie-archive", type=Path, required=True)
    args = parser.parse_args()
    require_local_execution()
    if args.command == "freeze":
        path, quarters = freeze(args.model)
        print(f"Froze the earlier capacity model at {path} after reproducing {quarters} historical quarters")
    elif args.command == "issue":
        print(issue(args))
    else:
        path, quotes = verify(args)
        print(f"Verified {len(quotes)} quarters in {path} from the original pre-gate receipts")


if __name__ == "__main__":
    main()
