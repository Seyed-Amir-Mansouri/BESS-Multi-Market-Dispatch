"""Forecast Spanish balancing prices and screen battery reserve headroom."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_history import confirmed_issues, gate_times, report_times
from .auction_stack import STACK_LABELS
from .dispatch import Battery
from .forecast import QUANTILES, feature_frame, fit_forecast
from .fundamental_history import ARCHIVE_KEY, as_of_fundamentals, coverage, saved_archive
from .fundamentals import esios_series, monthly_ranges
from .market import Market, afrr_capacity_times
from .omie import atomic_write

SERIES = {
    "afrr_reserve_up_price": 2130, "afrr_reserve_down_price": 634,
    "afrr_reserve_up_mw": 632, "afrr_reserve_down_mw": 633,
    "afrr_energy_up_price": 682, "afrr_energy_down_price": 683,
    "afrr_activation_up_mwh": 680, "afrr_activation_down_mwh": 681,
    "mfrr_scheduled_up_price": 10398, "mfrr_scheduled_down_price": 10399,
    "mfrr_scheduled_up_mwh": 675, "mfrr_scheduled_down_mwh": 674,
}
CAPACITY_PRICES = ("afrr_reserve_up_price", "afrr_reserve_down_price")
CAPACITY_GATE = "aFRR capacity"
RECENT_CAPACITY_LAGS = (3, 7)
CAPACITY_QUANTILE_FIELDS = tuple(tuple(f"{name}_q{round(level * 100):02d}" for level in QUANTILES)
                                 for name in CAPACITY_PRICES)


def capacity_gates(delivery_dates):
    decision_times = {day: afrr_capacity_times(day.date())[0] for day in delivery_dates.unique()}
    return pd.to_datetime(delivery_dates.map(decision_times), utc=True)


def capacity_features(frame, auctions):
    gate = capacity_gates(frame["date"])
    fields = {}
    for market, field in ((Market.DAY_AHEAD, "da_known_price"), (Market.IDA1, "ida1_known_price")):
        prices = auctions.loc[auctions["market"].eq(market)].copy()
        prices["delivery_utc"] = report_times(prices["delivery_utc"])
        snapshot = prices.set_index("delivery_utc").reindex(frame["delivery_utc"]).reset_index(drop=True)
        issue = confirmed_issues(snapshot["volume_report_issued_at"], gate_times(frame["date"], market))
        fields[field] = snapshot["price_eur_mwh"].where(snapshot["status"].eq("cleared") & issue.lt(gate))
    return frame.assign(da_known_price=fields["da_known_price"],
                        ida1_known_spread=fields["ida1_known_price"] - fields["da_known_price"])


def reserve_price_lags(frame, target):
    history = frame.groupby(["date", "quarter"])[target].mean()
    features = {}
    for days in RECENT_CAPACITY_LAGS:
        keys = pd.MultiIndex.from_arrays([frame["date"] - pd.Timedelta(days=days), frame["quarter"]])
        features[f"reserve_price_{days}d"] = history.reindex(keys).to_numpy()
    return features


def expected_capacity_payment(quantiles):
    """Approximate payment per offered MW for a median quote and full price-taking fills."""
    median = int(np.flatnonzero(QUANTILES == .5)[0])
    tail = np.maximum(quantiles[..., median:], 0.)
    levels = QUANTILES[median:]
    return ((tail[..., 1:] + tail[..., :-1]) @ (np.diff(levels) / 2)
            + tail[..., -1] * (1 - levels[-1]))


def download(start, end, root, output):
    token = os.environ.get("ESIOS_API_KEY")
    if not token:
        raise ValueError("Set ESIOS_API_KEY in the process environment")
    tasks = [(token, name, code, first, last, root, False) for first, last in monthly_ranges(start, end)
             for name, code in SERIES.items()]
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = [row for chunk in pool.map(lambda task: esios_series(*task), tasks) for row in chunk]
    data = pd.DataFrame(rows).pivot(index="delivery_utc", columns="indicator", values="value").sort_index()
    data = data.reindex(columns=list(SERIES))
    if data.isna().all().any():
        raise ValueError(f"No values for {', '.join(data.columns[data.isna().all()])}")
    atomic_write(output, data.to_csv().encode("utf-8"))
    print(data.count().to_string())


def reserve_headroom(net_mw, starting_soc, battery, duration):
    """One-direction capacity sustainable at full output through this interval."""
    safe_export = np.minimum(battery.export_mw, starting_soc * battery.discharge_efficiency / duration)
    safe_import = np.minimum(battery.import_mw, (battery.usable_mwh - starting_soc) / (duration * battery.charge_efficiency))
    return np.maximum(safe_export - net_mw, 0), np.maximum(net_mw + safe_import, 0)


def forecast(args):
    source = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    first, last = args.start or source["test_start"], args.end or source["test_end"]
    if not source["test_start"] <= first <= last <= source["test_end"]:
        raise ValueError("The balancing forecast window must be inside the energy replay")
    if not source["train_end"] < source["calibration_end"] < first:
        raise ValueError("Training and calibration must end before the balancing forecast window")
    battery = Battery(**source["battery"])
    market = pd.read_csv(args.data, parse_dates=["delivery_utc"]).set_index("delivery_utc").sort_index()
    market.index = pd.to_datetime(market.index, utc=True)
    auctions = pd.read_csv(args.auctions)
    fundamental_archive = saved_archive(source)
    features = feature_frame(auctions, pd.read_csv(args.esios), pd.read_csv(args.gas), as_of=Market.DAY_AHEAD,
                             fundamental_archive=fundamental_archive)
    frame = features.join(market, on="delivery_utc", validate="one_to_one")
    if args.capacity_gate:
        frame = capacity_features(frame, auctions)
        if fundamental_archive is not None:
            frame = as_of_fundamentals(frame, fundamental_archive, capacity_gates(frame["date"]))
    test = frame.loc[frame["date"].between(first, last)].reset_index(drop=True)
    if test.empty:
        raise ValueError("No matching forecast dates")
    output = test[["date", "delivery_utc"]].copy()
    scores = {}
    series = {name: SERIES[name] for name in CAPACITY_PRICES} if args.capacity_gate else SERIES
    if getattr(args, "afrr_only", False):
        series = {name: cadence for name, cadence in series.items() if name.startswith("afrr_")}
    for name in series:
        history = frame
        extra = ()
        if args.capacity_gate:
            lags = reserve_price_lags(history, name)
            history = history.assign(**lags)
            extra = ("da_known_price", "ida1_known_spread", *lags)
        training = history.loc[history["date"].le(source["train_end"])].assign(price_eur_mwh=lambda x: x[name])
        calibration = history.loc[history["date"].gt(source["train_end"])
                                  & history["date"].le(source["calibration_end"])].assign(price_eur_mwh=lambda x: x[name])
        fit = fit_forecast(training, calibration, use_gas=False, rolling=False, extra_features=extra, min_complete_days=0)
        estimate = fit.predict(history.loc[history["date"].between(first, last)], calibration)
        actual = test[name].to_numpy()
        error = actual[:, None] - estimate
        known = np.isfinite(actual)
        if not known.any():
            raise ValueError(f"No observed holdout values for {name}")
        error = error[known]
        scores[name] = {
            "observations": int(known.sum()), "expected_intervals": len(test),
            "median_mae": float(np.abs(error[:, 4]).mean()),
            "pinball": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
            "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()),
        }
        print(f"Calibrated {name} with {known.sum()} observed test intervals", flush=True)
        output[name] = actual
        quantiles = enumerate(QUANTILES) if args.capacity_gate else ((2, .1), (4, .5), (6, .9))
        for q, level in quantiles:
            label = f"q{round(level * 100):02d}"
            output[f"{name}_{label}"] = estimate[:, q]
    dispatch = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    strategy = "Median forecast" if source.get("market") == "Day-ahead" else STACK_LABELS[-1]
    dispatch = dispatch.loc[dispatch["strategy"].eq(strategy) & dispatch["date"].between(first, last)].copy()
    dispatch["delivery_utc"] = pd.to_datetime(dispatch["delivery_utc"], utc=True, format="mixed")
    dispatch = dispatch.sort_values("delivery_utc")
    start = dispatch.groupby("date")["soc_mwh"].shift().fillna(battery.initial_soc_mwh).to_numpy()
    net = (dispatch["exported_mwh"] - dispatch["imported_mwh"]).to_numpy() * 4
    up, down = reserve_headroom(net, start, battery, 0.25)
    headroom = dispatch[["delivery_utc"]].assign(reserve_up_mw=up, reserve_down_mw=down)
    output = output.merge(headroom, on="delivery_utc", validate="one_to_one")
    if len(output) != len(test):
        raise ValueError("Balancing and battery delivery periods differ")
    details = {"test_start": first, "test_end": last, "series": series,
               "train_end": source["train_end"], "calibration_end": source["calibration_end"],
               "price_feature_cutoff": CAPACITY_GATE if args.capacity_gate else Market.DAY_AHEAD.value,
               "forecast_scores": scores, "capacity_duration_minutes": 15,
               "reserve_up_mw_median": float(np.median(up)), "reserve_down_mw_median": float(np.median(down))}
    if args.capacity_gate:
        details["capacity_gate_features"] = {"known_day_ahead_prices": int(test["da_known_price"].count()),
                                             "known_ida1_spreads": int(test["ida1_known_spread"].count()),
                                             "reserve_price_lag_days": RECENT_CAPACITY_LAGS}
    if fundamental_archive is not None:
        details[ARCHIVE_KEY] = source[ARCHIVE_KEY]
        details["fundamental_availability"] = {"intervals": len(test), **coverage(test)}
    atomic_write(args.output / "intervals.csv", output.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "screen.json", json.dumps(details, indent=2).encode("utf-8"))
    print(pd.DataFrame(scores).T.round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    downloader = commands.add_parser("download")
    downloader.add_argument("--start", type=date.fromisoformat, required=True)
    downloader.add_argument("--end", type=date.fromisoformat, required=True)
    downloader.add_argument("--root", type=Path, default=Path("data"))
    downloader.add_argument("--output", type=Path, default=Path("data/balancing.csv"))
    screen = commands.add_parser("forecast")
    for name, path in {
        "data": "data/balancing.csv", "auctions": "data/fresh/omie_combined.csv",
        "esios": "data/fresh/esios_combined.csv", "gas": "data/fresh/mibgas_combined.csv",
        "baseline": "runs/auction_stack_november", "output": "runs/balancing_november",
    }.items():
        screen.add_argument(f"--{name}", type=Path, default=Path(path))
    screen.add_argument("--start", type=lambda text: date.fromisoformat(text).isoformat())
    screen.add_argument("--end", type=lambda text: date.fromisoformat(text).isoformat())
    screen.add_argument("--capacity-gate", action="store_true", help="Refresh capacity prices using observations before the reserve gate")
    screen.add_argument("--afrr-only", action="store_true", help="Fit only aFRR prices, volumes and activation")
    args = parser.parse_args()
    if args.command == "download":
        if args.start > args.end:
            parser.error("Provide an ordered date range")
        download(args.start, args.end, args.root, args.output)
    else:
        forecast(args)


if __name__ == "__main__":
    main()
