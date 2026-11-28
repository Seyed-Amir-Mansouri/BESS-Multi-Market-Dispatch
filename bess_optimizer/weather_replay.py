"""Measure the effect of decision-time weather on day-ahead and IDA1 profit."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_history import confirmed_prices, published_history
from .auction_stack import bid_at_gate, fit_auction, settle
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import QUANTILES, feature_frame, fit_forecast
from .fundamental_history import ARCHIVE_KEY, load_archive
from .ida1 import AuctionAssumptions
from .market import Market
from .omie import atomic_write
from .weather import WEATHER_COLUMNS, weather_features

STRATEGIES = ("Current inputs", "Morning weather only", "Weather at each auction")
TIMESTAMP_COLUMNS = ["delivery_hour_utc", "run_utc", "eligible_utc", "cutoff_utc"]


def score(actual, estimates):
    error = actual[:, None] - estimates
    return {"median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
            "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
            "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean())}


def day_ahead(frame, weather, settings):
    if weather is not None:
        frame = weather_features(frame, weather, Market.DAY_AHEAD)
    one_day = pd.Timedelta(days=1)
    train, calibration, audit = published_history(frame, pd.Timestamp(settings["train_end"]) + one_day,
                                                 pd.Timestamp(settings["calibration_end"]) + one_day)
    test = frame.loc[frame["date"].between(settings["test_start"], settings["test_end"])].copy()
    for label, partition in (("training", train), ("calibration", calibration), ("test", test)):
        if partition.empty or not np.isfinite(partition["price_eur_mwh"]).all():
            raise ValueError(f"Missing day-ahead outcomes in {label} data")
    model = fit_forecast(train, calibration, use_gas=False, rolling=False,
                         extra_features=WEATHER_COLUMNS if weather is not None else ())
    estimates = model.predict(test, calibration)
    test["q10"], test["q50"], test["q90"] = estimates[:, [2, 4, 6]].T
    return test, score(test["price_eur_mwh"].to_numpy(), estimates), audit


def replay(da, ida, archive, battery, costs, assumptions, solver, settings, label, oracle_market=None):
    ledger = []
    for day, intervals in da.groupby("date", sort=True):
        timeline = pd.DatetimeIndex(intervals["delivery_utc"])
        if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))) or not intervals["duration_minutes"].eq(15).all():
            raise ValueError(f"{day:%Y-%m-%d}: incomplete quarter-hour auction timeline")
        rows = intervals.join(archive, on="delivery_utc", validate="one_to_one")
        hours = rows["duration_minutes"].to_numpy() / 60
        da_input = "price_eur_mwh" if oracle_market == Market.DAY_AHEAD else "q50"
        dispatch = solve_dispatch(rows[da_input].to_numpy(), hours, battery, costs, solver)
        da_net = dispatch.exported_mwh - dispatch.imported_mwh
        stage = ida[day]
        if oracle_market == Market.IDA1 and stage[2] is not None and stage[0]["ida_status"].eq("cleared").all():
            market_rows, quantiles, (volume, premium, paths) = stage
            truth = market_rows["ida_price"].to_numpy()[:, None]
            stage = (market_rows, np.broadcast_to(truth, quantiles.shape),
                     (volume, premium, np.broadcast_to(truth.T, paths.shape)))
        fills, auction_cash, bid_ledger, _ = bid_at_gate(
            Market.IDA1, stage, timeline, da_net, battery, costs, assumptions, solver,
            settings["risk_weight"], None, settings["max_terminal_error_mwh"],
        )
        da_only = settle(rows, da_net, da_net, np.zeros(len(rows)), battery, costs, assumptions, solver, 0)
        combined = settle(rows, da_net, da_net + fills, auction_cash, battery, costs, assumptions, solver, 0)
        keep = ["date", "delivery_utc", "price_eur_mwh", "q10", "q50", "q90", "duration_minutes"]
        ledger.append(rows[keep].assign(strategy=label, **bid_ledger, **combined,
                                        day_ahead_only_eur=da_only["net_eur"]))
    return pd.concat(ledger, ignore_index=True)


def summarize(data):
    summary = {}
    for label, rows in data.groupby("strategy", sort=False):
        daily = rows.groupby("date")["net_eur"].sum().sort_values()
        mass = len(daily) * 0.10
        whole = int(mass)
        tail = (daily.iloc[:whole].sum() + (mass - whole) * daily.iloc[whole]) / mass
        summary[label] = {"day_ahead_only_eur": float(rows["day_ahead_only_eur"].sum()),
                          "with_ida1_eur": float(daily.sum()), "worst_10pct_eur": float(tail),
                          "ida1_filled_mwh": float(rows["ida1_filled_mwh"].abs().sum())}
    return summary


def report_weather_coverage(weather, start, end):
    date = weather["delivery_hour_utc"].dt.tz_convert("Europe/Madrid").dt.date
    rows = weather.loc[date.between(pd.Timestamp(start).date(), pd.Timestamp(end).date())].assign(date=date)
    runs = rows.groupby(["date", "market"])["run_utc"].first().unstack()
    delay = (rows["eligible_utc"] - rows["run_utc"]).dt.total_seconds().div(60).unique()
    return {
        "weather_updated_days": int(runs["IDA1"].gt(runs["DA"]).sum()),
        "weather_release_delay_minutes": sorted(float(minutes) for minutes in delay),
        "weather_missing_hours": {str(market): int(group[list(WEATHER_COLUMNS)].isna().any(axis=1).sum())
                                  for market, group in rows.groupby("market")},
    }


def run(args):
    for key in ("train_end", "calibration_end", "test_start", "test_end"):
        date = pd.Timestamp(getattr(args, key))
        if date.date().isoformat() != getattr(args, key):
            raise ValueError(f"Provide {key} as YYYY-MM-DD")
    if not args.train_end < args.calibration_end < args.test_start <= args.test_end:
        raise ValueError("Use chronological training, calibration and test cutoffs")
    settings = {key: getattr(args, key) for key in ("train_end", "calibration_end", "test_start", "test_end")}
    settings.update(scenarios=32, risk_weight=0.10, max_terminal_error_mwh=2.0)
    fundamental_archive = None
    if args.fundamental_vintages is not None:
        fundamental_archive, settings[ARCHIVE_KEY] = load_archive(args.fundamental_vintages)
    weather = pd.read_csv(args.weather, parse_dates=TIMESTAMP_COLUMNS)
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    auctions["delivery_utc"] = pd.to_datetime(auctions["delivery_utc"], utc=True, format="mixed")
    esios["delivery_utc"] = pd.to_datetime(esios["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    frame = feature_frame(auctions, esios, gas, as_of=Market.DAY_AHEAD, fundamental_archive=fundamental_archive)
    frame = frame.loc[frame["date"].le(args.test_end)]
    frame["known_at"] = confirmed_prices(frame)
    day_count = (pd.Timestamp(args.test_end) - pd.Timestamp(args.test_start)).days + 1
    if frame.loc[frame["date"].between(args.test_start, args.test_end), "date"].nunique() != day_count:
        raise ValueError("The auction archive does not cover the complete test period")
    if not frame.loc[frame["date"].between(args.test_start, args.test_end)].join(
        archive, on="delivery_utc", validate="one_to_one",
    )[["imbalance_up", "imbalance_down"]].notna().all().all():
        raise ValueError("The test period requires complete imbalance prices")

    battery, costs, assumptions = Battery(), TradingCosts(), AuctionAssumptions()
    solver = make_solver(args.solver)
    ledgers, scores = [], {}
    replay_auctions = auctions.loc[auctions["delivery_utc"].le(frame["delivery_utc"].max())]
    baseline_da, baseline_da_score, audit = day_ahead(frame, None, settings)
    morning_da, morning_da_score, _ = day_ahead(frame, weather, settings)
    for i, (label, da, da_score) in enumerate(zip(STRATEGIES,
            (baseline_da, morning_da, morning_da), (baseline_da_score, morning_da_score, morning_da_score), strict=True)):
        ida, ida_score = fit_auction(replay_auctions, esios, gas, Market.IDA1, archive, settings,
                                     weather=weather if i else None, update_weather=i == 2)
        result = replay(da, ida, archive, battery, costs, assumptions, solver, settings, label)
        ledgers.append(result)
        scores[label] = {"DA": da_score, "IDA1": ida_score}
        if i == 0:
            baseline_ida = ida
        print(f"{label}: €{result['net_eur'].sum():,.2f}", flush=True)
    diagnostic = {}
    if args.diagnose:
        for market in (Market.DAY_AHEAD, Market.IDA1):
            label = f"True {market} price supplied"
            result = replay(baseline_da, baseline_ida, archive, battery, costs, assumptions, solver, settings,
                            label, oracle_market=market)
            diagnostic.update(summarize(result))
            print(f"{label}: €{result['net_eur'].sum():,.2f}", flush=True)
    data = pd.concat(ledgers, ignore_index=True)
    summary = summarize(data)
    report = {**settings, "market": "Weather experiment", "solver": solver[0], "battery": asdict(battery),
              "costs": asdict(costs), "auction_assumptions": asdict(assumptions),
              "strategies": list(STRATEGIES), "forecast_scores": scores, "summary": summary,
              "day_ahead_published_history": audit,
              **report_weather_coverage(weather, args.test_start, args.test_end), "test_days": day_count,
              "price_diagnostic": diagnostic}
    atomic_write(args.output / "dispatch.csv", data.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "weather.json", json.dumps(report, indent=2).encode("utf-8"))
    print(pd.DataFrame.from_dict(summary, orient="index").round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"auctions": "data/fresh/omie_combined.csv", "esios": "data/fresh/esios_combined.csv",
             "gas": "data/fresh/mibgas_combined.csv", "weather": "data/weather.csv", "output": "runs/weather_november"}
    for key, default in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(default))
    parser.add_argument("--fundamental-vintages", type=Path, help="CSV of forecast values with their recorded receipt times")
    parser.add_argument("--train-end", default="2026-05-31")
    parser.add_argument("--calibration-end", default="2026-07-31")
    parser.add_argument("--test-start", default="2026-11-01")
    parser.add_argument("--test-end", default="2026-11-12")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--diagnose", action="store_true", help="Supply the true price to one simulated decision at a time")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
