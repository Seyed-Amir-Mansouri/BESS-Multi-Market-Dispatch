"""Compare a daily charge reset with a rolling two-day day-ahead plan."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .day_ahead_study import PUBLISHED_SHAPE, confirmed_prices, published_history, summarize
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import feature_frame, verified_day_ahead_lags
from .market import MADRID, Market
from .omie import atomic_write

RESET = "Daily charge reset"
CARRY = "Rolling two-day plan"
ALIGNED_CARRY = "Rolling plan with aligned price levels"
GUARDED_CARRY = "Rolling plan with a charge buffer"
OVERNIGHT_MARGIN_FRACTION = 0.25
RESET_ORACLE = "Perfect foresight with daily reset"
REFERENCE = "Perfect foresight"
FORWARD_FEATURES = ("quarter", "weekday", "year_sin", "year_cos", "lag_2d", "lag_7d", "lag_14d", "previous_week_mean")


def forward_forecast(inputs, settings, timeline):
    history = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    history = history.assign(**verified_day_ahead_lags(history, Market.DAY_AHEAD, lead_days=1),
                             known_at=confirmed_prices(history))
    history["anchor"] = history["previous_week_mean"].fillna(0.)
    next_day = pd.Timedelta(days=1)
    train_end, calibration_end = (pd.Timestamp(settings[key]) for key in ("train_end", "calibration_end"))
    train, calibration, audit = published_history(history, train_end + next_day, calibration_end + next_day)
    model = lgb.train({"objective": "quantile", "alpha": 0.5, "verbosity": -1, "learning_rate": 0.045,
                       "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                       "deterministic": True, "force_col_wise": True},
                      lgb.Dataset(train[list(FORWARD_FEATURES)], label=train["price_eur_mwh"] - train["anchor"]),
                      num_boost_round=220)
    error = calibration["price_eur_mwh"] - calibration["anchor"] - model.predict(calibration[list(FORWARD_FEATURES)], num_threads=2)
    rows = history.set_index("delivery_utc").loc[timeline]
    prices = rows["anchor"].to_numpy() + model.predict(rows[list(FORWARD_FEATURES)], num_threads=2) + error.median()
    return prices, rows["price_eur_mwh"].to_numpy(), audit


def simulate(data, battery, costs, solver):
    """Commit one day's schedule, carrying its charge into the next solve."""
    if battery.target_soc_mwh != battery.initial_soc_mwh:
        raise ValueError("The comparison needs equal charge at the start and end of the full evaluation")
    actual = data["price_eur_mwh"].to_numpy()
    duration = data["duration_minutes"].to_numpy() / 60
    current_prices = data["forecast_eur_mwh"].to_numpy()
    forward_prices = data["forward_price_eur_mwh"].to_numpy()
    horizon_oracle = solve_dispatch(actual, duration, battery, costs, solver)
    days = list(data.groupby("date", sort=True).indices.values())
    strategies = (CARRY, ALIGNED_CARRY, GUARDED_CARRY)
    soc = dict.fromkeys(strategies, battery.initial_soc_mwh)
    margin = battery.usable_mwh * OVERNIGHT_MARGIN_FRACTION
    low, high = max(0., battery.initial_soc_mwh - margin), min(battery.usable_mwh, battery.initial_soc_mwh + margin)
    output = []
    for i, today in enumerate(days):
        hours = duration[today]
        forecast = current_prices[today]
        tomorrow = days[i + 1] if i + 1 < len(days) else np.array([], dtype=int)
        future_hours = np.concatenate([hours, duration[tomorrow]])
        reset = solve_dispatch(forecast, hours, battery, costs, solver)
        oracle = solve_dispatch(actual[today], hours, battery, costs, solver)
        comparison = [(RESET, reset, battery.initial_soc_mwh, slice(None), 0.),
                      (RESET_ORACLE, oracle, battery.initial_soc_mwh, slice(None), 0.),
                      (REFERENCE, horizon_oracle, horizon_oracle.soc_mwh[today[0] - 1] if i else battery.initial_soc_mwh,
                       today, 0.)]
        # Use today's earlier forecast from the same forward model to put the
        # two price curves on the same scale. Tomorrow retains the forward
        # model's own change in level between the delivery days.
        alignment = float(np.median(forecast) - np.median(forward_prices[today]))
        for strategy, shift in zip(strategies, (0., alignment, alignment), strict=True):
            prices = np.concatenate([forecast, forward_prices[tomorrow] + shift])
            opening = soc[strategy]
            bounds = (len(today) - 1, low, high) if strategy == GUARDED_CARRY and tomorrow.size else None
            rolling = solve_dispatch(prices, future_hours, replace(battery, initial_soc_mwh=opening), costs, solver,
                                     terminal_soc_mwh=battery.initial_soc_mwh, interim_soc_bounds=bounds)
            comparison.append((strategy, rolling, opening, slice(len(today)), shift if tomorrow.size else 0.))
            soc[strategy] = float(np.clip(rolling.soc_mwh[len(today) - 1], 0., battery.usable_mwh))
        for strategy, dispatch, start, periods, shift in comparison:
            committed = replace(dispatch, imported_mwh=dispatch.imported_mwh[periods],
                                exported_mwh=dispatch.exported_mwh[periods], soc_mwh=dispatch.soc_mwh[periods])
            output.append(data.iloc[today].assign(
                strategy=strategy, net_eur=committed.settle(actual[today], costs), imported_mwh=committed.imported_mwh,
                exported_mwh=committed.exported_mwh, soc_mwh=committed.soc_mwh, opening_soc_mwh=start,
                second_day_level_correction_eur_mwh=shift,
            ))
    return pd.concat(output, ignore_index=True)


def run(args):
    settings = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    if not (settings["calibration_end"] < args.start < args.end) or "shape_risk" not in settings:
        raise ValueError("Use at least two evaluation dates after calibration and a verified-history day-ahead study")
    source = pd.read_csv(args.study / "dispatch.csv")
    fields = ["date", "delivery_utc", "duration_minutes", "price_eur_mwh", "forecast_eur_mwh"]
    data = source.loc[source["strategy"].eq(PUBLISHED_SHAPE) & source["date"].between(args.start, args.end), fields].copy()
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data = data.sort_values("delivery_utc").reset_index(drop=True)
    dates = pd.date_range(args.start, args.end)
    expected = pd.DatetimeIndex([stamp for day in dates for stamp in Market.DAY_AHEAD.periods(day.date())])
    local_dates = data["delivery_utc"].dt.tz_convert(MADRID).dt.strftime("%Y-%m-%d")
    if (not expected.equals(pd.DatetimeIndex(data["delivery_utc"])) or not data["duration_minutes"].eq(15).all()
            or not data["date"].eq(local_dates).all()
            or not np.isfinite(data[["price_eur_mwh", "forecast_eur_mwh"]].to_numpy()).all()):
        raise ValueError("The day-ahead study must cover every requested quarter-hour")

    inputs = tuple(pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    prices, actual, training = forward_forecast(inputs, settings, pd.DatetimeIndex(data["delivery_utc"]))
    if not np.allclose(actual, data["price_eur_mwh"], rtol=0, atol=1e-8):
        raise ValueError("Day-ahead clearing prices differ between the study and the archives")
    data["forward_price_eur_mwh"] = prices
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    fee = settings["auction_assumptions"]["final_import_fee_eur_mwh"]
    all_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    solver = make_solver(args.solver)
    ledger = simulate(data, battery, all_costs, solver)
    daily = ledger.groupby(["date", "strategy"], as_index=False).agg(
        net_eur=("net_eur", "sum"), closing_soc_mwh=("soc_mwh", "last"), opening_soc_mwh=("opening_soc_mwh", "first"),
    )
    results = summarize(daily.assign(window="evaluation"), control=RESET)["evaluation"]
    forward = data.loc[data["date"].ne(args.start)]
    mae = float((forward["forward_price_eur_mwh"] - forward["price_eur_mwh"]).abs().mean())
    report = {"first": args.start, "last": args.end, "days": len(dates), "solver": solver[0],
              "train_end": settings["train_end"], "calibration_end": settings["calibration_end"],
              "starting_and_final_soc_mwh": battery.initial_soc_mwh, "battery": settings["battery"], "costs": settings["costs"],
              "auction_assumptions": settings["auction_assumptions"],
              "final_import_fee_eur_mwh": fee, "forward_mae_eur_mwh": mae, "forward_training": training,
              "forward_features": FORWARD_FEATURES, "overnight_margin_fraction": OVERNIGHT_MARGIN_FRACTION,
              "summary": results}
    for name, table in (("dispatch.csv", ledger), ("daily.csv", daily)):
        atomic_write(args.output / name, table.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "horizon_study.json", json.dumps(report, indent=2).encode("utf-8"))
    print(pd.DataFrame.from_dict(results, orient="index").round(2).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"study": "runs/day_ahead_shape_spreads", "output": "runs/day_ahead_horizon_november",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv", "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, path in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    args = parser.parse_args()
    if args.study.resolve() == args.output.resolve():
        parser.error("Use a separate output directory")
    run(args)


if __name__ == "__main__":
    main()
