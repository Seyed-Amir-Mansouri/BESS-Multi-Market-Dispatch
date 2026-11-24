"""Compare a frozen continuous price forecast using matched auction positions and tape fills."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction
from .continuous_forecast import SCENARIOS, collect_windows, expiry_cutoff, fit_endpoints, fit_model, score_windows
from .day_ahead_study import summarize
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .ida1 import AuctionAssumptions, BASELINE
from .market import MADRID
from .omie import atomic_write
from .rolling_continuous import (
    CALIBRATED, ORDER_COLUMNS, RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day,
)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def run(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    config, spec = metadata["rolling_continuous"], metadata["auction_stack"]
    hashes = {name: digest(getattr(args, name)) for name in ("train_archive", "calibration_archive", "archive", "auctions", "esios", "gas")}
    if hashes["archive"] != config["archive_sha256"]:
        raise ValueError("Match the evaluation archive used by the saved replay")
    input_hashes = {name: hashes[name] for name in ("auctions", "esios", "gas")}
    if metadata.get("market_input_sha256", input_hashes) != input_hashes:
        raise ValueError("Match the market input files used by the saved replay")
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    auctions["date"] = auctions["delivery_utc"].dt.tz_convert(MADRID).dt.tz_localize(None).dt.normalize()
    share = config["volume_share"]
    first, last = (pd.Timestamp(metadata[key]) for key in ("test_start", "test_end"))
    with ZipFile(args.train_archive) as book:
        train, _ = collect_windows(book, auctions, share)
        print(f"Collected {len(train)} training windows", flush=True)
    with ZipFile(args.calibration_archive) as book:
        calibration, _ = collect_windows(book, auctions, share)
        calibration_start = min(archive_days(book))
        print(f"Collected {len(calibration)} calibration windows", flush=True)
    train, calibration = fit_endpoints(train, calibration, calibration_start, first)
    model = fit_model(train, calibration, share)
    dispatch = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    dispatch["delivery_utc"] = pd.to_datetime(dispatch["delivery_utc"], utc=True, format="mixed")
    reference = dispatch.loc[dispatch["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    baseline = dispatch.loc[dispatch["strategy"].eq(RECENT)]
    stable = dispatch.loc[dispatch["strategy"].eq(STACK_LABELS[-1])]
    expected = pd.date_range(first, last, name="date")
    if any(not table.groupby("date").size().index.equals(expected) for table in (reference, baseline, stable)):
        raise ValueError("Evaluate the complete saved replay with each market strategy present")
    control = baseline.groupby("date")["net_eur"].sum()
    costs, asset = TradingCosts(**metadata["costs"]), Battery(**metadata["battery"])
    assumptions = AuctionAssumptions(**spec["assumptions"])
    continuous = replace(assumptions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=share,
                         quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"])
    tolerance, risk = spec["max_terminal_error_mwh"], spec["risk_weight"]
    settlement = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    history = recovery_history(settlement, auctions)
    stages = {market: fit_auction(auctions, esios, gas, market, settlement, metadata)[0] for market in AUCTIONS}
    ida1 = dispatch.loc[dispatch["strategy"].eq(STACK_LABELS[0])].sort_values("delivery_utc")
    saved_ida1 = dict(tuple(ida1.groupby("date")))
    if saved_ida1 and not ida1.groupby("date").size().index.equals(expected):
        raise ValueError("The saved first auction must cover the complete replay")
    solver = make_solver(args.solver)
    results, orders = [], []
    with ZipFile(args.archive) as book:
        test, recent = collect_windows(book, auctions, share, first=first, last=last)
        predicted, chances = model.predict(test)
        scores = {RECENT: score_windows(test, recent, 1.), CALIBRATED: score_windows(test, predicted, chances)}
        print(json.dumps(scores), flush=True)
        names = archive_days(book)
        for day, rows in reference.groupby("date", sort=True):
            rows = rows.drop(columns=settlement.columns, errors="ignore").join(settlement, on="delivery_utc", validate="one_to_one")
            rows = rows.reset_index(drop=True)
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            prior = names.get(day - pd.Timedelta(days=1)) if config.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=prior)
            premium = recovery_premiums(history, day)
            battery = battery_for_delivery(asset, rows)
            baseline_rows, baseline_orders = replay_day(
                rows, day, stages, tape, premium, battery, costs, assumptions, continuous, solver, risk, tolerance,
                RECENT, config["slippage_eur_mwh"], ida1_snapshot=saved_ida1.get(day),
                quote_quantiles=tuple(spec.get("quote_quantiles", ())), quote_seconds=spec.get("quote_seconds", 5.),
            )
            if abs(baseline_rows["net_eur"].sum() - control.at[day]) > .02:
                raise RuntimeError(f"{day:%Y-%m-%d}: matched control did not reproduce saved profit")
            candidate, proposed = replay_day(
                rows, day, stages, tape, premium, battery, costs, assumptions, continuous, solver, risk, tolerance,
                CALIBRATED, config["slippage_eur_mwh"], price_model=model, ida1_snapshot=saved_ida1.get(day),
                quote_quantiles=tuple(spec.get("quote_quantiles", ())), quote_seconds=spec.get("quote_seconds", 5.),
            )
            results.extend([baseline_rows, candidate])
            orders.extend([*baseline_orders, *proposed])
            print(f"{day:%Y-%m-%d}: matched continuous forecast replay", flush=True)

    dispatch = pd.concat([reference, stable, *results], ignore_index=True)
    daily = dispatch.groupby(["date", "strategy"], as_index=False).agg(net_eur=("net_eur", "sum"))
    summary = summarize(daily.assign(window="evaluation"), control=RECENT)["evaluation"]
    order_table = pd.DataFrame(orders, columns=ORDER_COLUMNS)
    for strategy, rows in order_table.groupby("strategy"):
        summary[strategy].update(orders=len(rows), filled_orders=int(rows["filled_mwh"].ne(0).sum()),
                                 filled_mwh=float(rows["filled_mwh"].abs().sum()))
    audit = {}
    for label, frame, cutoff in (("training", train, expiry_cutoff(calibration_start)), ("calibration", calibration, expiry_cutoff(first))):
        audit[label] = {"first": frame["date"].min().date().isoformat(), "last": frame["date"].max().date().isoformat(),
                        "windows": len(frame), "last_outcome_utc": frame["expiry"].max().isoformat(), "cutoff_utc": cutoff.isoformat()}
    report = {"first": first.date().isoformat(), "last": last.date().isoformat(), "days": len(expected), "tape_windows": len(test),
              "liquid_windows": int(test["active"].sum()), "scores": scores, "summary": summary, "fit": audit,
              "inputs_sha256": hashes, "scenarios": SCENARIOS, "solver": solver[0], "source_replay": args.baseline.name}
    settings = {**metadata, "market": "Calibrated continuous price study", "solver": solver[0],
                "auction_stack": {**spec, "strategies": [CALIBRATED, RECENT, STACK_LABELS[-1], BASELINE]}}
    for name, rows in (("dispatch.csv", dispatch), ("daily.csv", daily), ("orders.csv", order_table)):
        atomic_write(args.output / name, rows.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(settings, indent=2).encode("utf-8"))
    atomic_write(args.output / "continuous_forecast_study.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"train_archive": "data/raw/continuous/trades_202606.zip", "calibration_archive": "data/raw/continuous/trades_202607.zip",
             "archive": "data/fresh/november24/trades_202608_with_prior.zip", "baseline": "runs/overnight_cash_august/carry",
             "auctions": "data/fresh/shape_holdout/omie_combined.csv", "esios": "data/fresh/shape_holdout/esios_combined.csv",
             "gas": "data/fresh/shape_holdout/mibgas_combined.csv", "output": "runs/continuous_forecast_august"}
    for name, path in paths.items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, default=Path(path))
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    args = parser.parse_args()
    if args.baseline.resolve() == args.output.resolve():
        parser.error("Use a separate output directory for the comparison")
    run(args)


if __name__ == "__main__":
    main()
