"""Compare day-ahead price shapes with the existing battery trading policy."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_stack import bid_at_gate, fit_auction, settle
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import FEATURES, FUNDAMENTALS, feature_frame, fit_forecast
from .ida1 import AuctionAssumptions
from .market import Market
from .omie import atomic_write
from .settlement import metered_charges

BASELINE = "Current forecast"
REFERENCE = "Perfect foresight"
BLEND = "50% daily shape"
SHAPE = "Daily shape"
CANDIDATES = (BLEND, SHAPE)
WINDOWS = ("Development", "November check", "New dates")


def shape_features(frame):
    """Describe each interval relative to the other known inputs for that day."""
    grouped = frame.groupby("date", sort=False)
    columns = [*FUNDAMENTALS, "net_demand", "lag_1d", "lag_7d"]
    centered = {f"{name}_relative": frame[name] - grouped[name].transform("median") for name in columns}
    ranks = {f"{name}_rank": grouped[name].rank(pct=True) for name in ("net_demand", "lag_1d", "lag_7d")}
    ramps = {f"net_demand_change_{minutes}m": grouped["net_demand"].diff(minutes // 15) for minutes in (60, 180)}
    return frame.assign(**centered, **ranks, **ramps), FEATURES + list(centered) + list(ranks) + list(ramps)


def daily_center(values, dates):
    series = pd.Series(np.asarray(values))
    return (series - series.groupby(np.asarray(dates)).transform("median")).to_numpy()


def predict_shapes(train, test, base, features):
    target = daily_center(train["price_eur_mwh"], train["date"])
    model = lgb.train({"objective": "quantile", "alpha": 0.50, "verbosity": -1, "learning_rate": 0.045,
                       "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026,
                       "deterministic": True, "force_col_wise": True},
                      lgb.Dataset(train[features], label=target), num_boost_round=220)
    dates = test["date"]
    current_shape = daily_center(base, dates)
    relative = daily_center(model.predict(test[features], num_threads=2), dates)
    return base - current_shape + relative


def prices_for_window(day, development_end, comparison_end):
    if day <= development_end:
        return WINDOWS[0]
    return WINDOWS[1] if day <= comparison_end else WINDOWS[2]


def replay(test, forecasts, settings, battery, costs, solver, *, final_import_fee_eur_mwh):
    all_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + final_import_fee_eur_mwh)
    ledger = []
    attribution = []
    for day, rows in test.groupby("date", sort=True):
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
            raise ValueError(f"{day:%Y-%m-%d}: missing or duplicate day-ahead intervals")
        actual = rows["price_eur_mwh"].to_numpy()
        hours = rows["duration_minutes"].to_numpy() / 60
        window = prices_for_window(day, settings["development_end"], settings["comparison_end"])
        profits = {}
        for strategy, prices in forecasts.items():
            predicted = prices[rows.index]
            dispatch = solve_dispatch(predicted, hours, battery, all_costs, solver)
            net = dispatch.settle(actual, all_costs)
            profits[strategy] = float(net.sum())
            if strategy == BASELINE:
                limit = float(dispatch.exported_mwh.sum())
                matched = solve_dispatch(actual, hours, battery, all_costs, solver, max_discharge_mwh=limit)
                matched_profit = float(matched.settle(actual, all_costs).sum())
            intervals = rows[["date", "delivery_utc", "duration_minutes", "price_eur_mwh"]].copy()
            ledger.append(intervals.assign(
                window=window, strategy=strategy, forecast_eur_mwh=predicted, net_eur=net,
                imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh, soc_mwh=dispatch.soc_mwh,
                final_import_fee_eur=dispatch.imported_mwh * final_import_fee_eur_mwh,
                **metered_charges(dispatch.imported_mwh, dispatch.exported_mwh, costs),
            ))
        attribution.append({"date": day, "window": window, "current_eur": profits[BASELINE],
                            "perfect_eur": profits[REFERENCE], "same_volume_eur": matched_profit,
                            "timing_gap_eur": matched_profit - profits[BASELINE],
                            "extra_volume_gap_eur": profits[REFERENCE] - matched_profit})
    return pd.concat(ledger, ignore_index=True), pd.DataFrame(attribution)


def daily_metrics(data, battery):
    data = data.assign(import_eur=data["price_eur_mwh"] * data["imported_mwh"],
                       export_eur=data["price_eur_mwh"] * data["exported_mwh"],
                       price_error=(data["price_eur_mwh"] - data["forecast_eur_mwh"]).abs())
    grouped = data.groupby(["date", "window", "strategy"], sort=False)
    values = grouped[["net_eur", "imported_mwh", "exported_mwh", "import_eur", "export_eur"]].sum()
    values["price_error"] = grouped["price_error"].mean()
    values["buy_eur_mwh"] = values["import_eur"].div(values["imported_mwh"].where(values["imported_mwh"].gt(1e-8)))
    values["sell_eur_mwh"] = values["export_eur"].div(values["exported_mwh"].where(values["exported_mwh"].gt(1e-8)))
    values["cycles"] = values["exported_mwh"] / (battery.discharge_efficiency * battery.usable_mwh)
    return values.reset_index()


def summarize(daily):
    summaries = {}
    for window, block in daily.groupby("window", sort=False):
        policies = {}
        reference = block.loc[block["strategy"].eq(REFERENCE), "net_eur"].sum()
        base = block.loc[block["strategy"].eq(BASELINE), "net_eur"].sum()
        for strategy, rows in block.groupby("strategy", sort=False):
            income = rows["net_eur"].sort_values().to_numpy()
            mass = len(income) * 0.10
            full = int(mass)
            tail = (income[:full].sum() + income[full] * (mass - full)) / mass
            profit = float(income.sum())
            policies[strategy] = {"profit_eur": profit, "gain_eur": profit - float(base),
                                  "worst_10pct_eur": float(tail), "capture": profit / float(reference) if reference > 0 else None,
                                  "days": len(income)}
            if "price_error" in rows:
                policies[strategy]["price_error_eur_mwh"] = float(rows["price_error"].mean())
            if "imbalance_mwh" in rows:
                policies[strategy]["imbalance_mwh"] = float(rows["imbalance_mwh"].sum())
        summaries[window] = policies
    return summaries


def assess(summary):
    development = summary[WINDOWS[0]]
    base = development[BASELINE]
    eligible = [name for name in CANDIDATES if development[name]["gain_eur"] > 0
                and development[name]["worst_10pct_eur"] >= base["worst_10pct_eur"]]
    return max(eligible, key=lambda name: development[name]["profit_eur"]) if eligible else BASELINE


def check_ida1(inputs, dispatch, settings, chosen, battery, costs, assumptions, solver):
    auctions, esios, gas = inputs
    auctions = auctions.assign(delivery_utc=pd.to_datetime(auctions["delivery_utc"], utc=True, format="mixed"))
    esios = esios.assign(delivery_utc=pd.to_datetime(esios["delivery_utc"], utc=True, format="mixed"))
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    ida_settings = {key: settings[key] for key in ("train_end", "calibration_end")}
    ida_settings.update(test_start=settings["development_end"] + pd.Timedelta(days=1),
                        test_end=settings["comparison_end"], scenarios=32)
    stages, _ = fit_auction(auctions, esios, gas, Market.IDA1, archive, ida_settings)
    mask = dispatch["window"].eq(WINDOWS[1]) & dispatch["strategy"].isin({BASELINE, chosen})
    ledger = []
    for (strategy, day), original in dispatch.loc[mask].groupby(["strategy", "date"], sort=False):
        rows = original.join(archive, on="delivery_utc", validate="one_to_one")
        if not np.isfinite(rows[["imbalance_up", "imbalance_down"]].to_numpy()).all():
            raise ValueError("The IDA1 check needs complete imbalance prices for the comparison period")
        da = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
        fills, cash, _, _ = bid_at_gate(Market.IDA1, stages[day], pd.DatetimeIndex(rows["delivery_utc"]), da,
                                       battery, costs, assumptions, solver, 0.10, None, 2.0)
        result = settle(rows, da, da + fills, cash, battery, costs, assumptions, solver, 0)
        ledger.append(rows.assign(**result))
    return summarize(daily_metrics(pd.concat(ledger, ignore_index=True), battery))[WINDOWS[1]]


def run(args, *, asset=None):
    keys = ("train_end", "calibration_end", "test_start", "development_end", "comparison_end", "test_end")
    settings = {key: pd.Timestamp(getattr(args, key)) for key in keys}
    train_end, calibration_end, test_start, dev_end, comparison_end, end = settings.values()
    if not train_end < calibration_end < test_start <= dev_end < comparison_end < end:
        raise ValueError("Use ordered training, calibration, development, comparison and new-date windows")
    inputs = [pd.read_csv(path) for path in (args.auctions, args.esios, args.gas)]
    raw, features = shape_features(feature_frame(*inputs))
    train = raw.loc[raw["date"].le(train_end)].copy()
    calibration = raw.loc[raw["date"].gt(train_end) & raw["date"].le(calibration_end)]
    test = raw.loc[raw["date"].between(test_start, end)].reset_index(drop=True)
    if test["date"].nunique() != (end - test_start).days + 1:
        raise ValueError("The archive does not cover all test days")
    for partition in (train, calibration, test):
        if (partition.empty or not partition["duration_minutes"].eq(15).all()
                or not np.isfinite(partition[[*FUNDAMENTALS, "price_eur_mwh"]].to_numpy()).all()):
            raise ValueError("Complete quarter-hour prices and operator forecasts are required")
    baseline = fit_forecast(train, calibration, use_gas=False, rolling=False).predict(test, calibration)[:, 4]
    shape = predict_shapes(train, test, baseline, features)
    candidates = {BASELINE: baseline, BLEND: (baseline + shape) / 2, SHAPE: shape,
                  REFERENCE: test["price_eur_mwh"].to_numpy()}
    asset = {} if asset is None else asset
    battery = Battery(**asset.get("battery", {}))
    costs = TradingCosts(**asset.get("costs", {
        "wear_eur_mwh_discharged": asset.get("wear_eur_mwh", TradingCosts.wear_eur_mwh_discharged),
    }))
    assumptions = AuctionAssumptions(**asset.get("auction_assumptions", {
        "final_import_fee_eur_mwh": asset.get("import_fee_eur_mwh", AuctionAssumptions.final_import_fee_eur_mwh),
    }))
    solver = make_solver(args.solver)
    data, attribution = replay(test, candidates, settings, battery, costs, solver,
                               final_import_fee_eur_mwh=assumptions.final_import_fee_eur_mwh)
    daily = daily_metrics(data, battery)
    summary = summarize(daily)
    chosen = assess(summary)
    report = {**{key: value.date().isoformat() for key, value in settings.items()},
              "selection": chosen, "summary": summary, "import_fee_eur_mwh": assumptions.final_import_fee_eur_mwh,
              "battery": asdict(battery), "costs": asdict(costs), "auction_assumptions": asdict(assumptions),
              "wear_eur_mwh": costs.wear_eur_mwh_discharged, "solver": solver[0]}
    if args.check_ida1:
        print("Checking the selected day-ahead forecast with the existing IDA1 policy", flush=True)
        report["ida1_check"] = check_ida1(inputs, data, settings, chosen, battery, costs, assumptions, solver)
        print(pd.DataFrame.from_dict(report["ida1_check"], orient="index").round(3).to_string())
    for name, table in (("dispatch.csv", data), ("daily.csv", daily), ("attribution.csv", attribution)):
        atomic_write(args.output / name, table.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "study.json", json.dumps(report, indent=2).encode("utf-8"))
    for window, summary_rows in summary.items():
        print(window, pd.DataFrame.from_dict(summary_rows, orient="index").round(3).to_string(), sep="\n")
    print("Development choice:", report["selection"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, default in {"auctions": "data/fresh/day_ahead_study/omie_combined.csv",
                         "esios": "data/fresh/day_ahead_study/esios_combined.csv",
                         "gas": "data/fresh/day_ahead_study/mibgas_combined.csv",
                         "output": "runs/day_ahead_study"}.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(default))
    for key, default in {"train-end": "2026-05-31", "calibration-end": "2026-07-31", "test-start": "2026-08-01",
                         "development-end": "2026-10-31", "comparison-end": "2026-11-12", "test-end": "2026-11-15"}.items():
        parser.add_argument(f"--{key}", default=default)
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--asset-config", type=Path, help="JSON with battery, costs and auction_assumptions settings")
    parser.add_argument("--check-ida1", action="store_true", help="Compare both schedules using the unchanged IDA1 policy")
    args = parser.parse_args()
    asset = json.loads(args.asset_config.read_text(encoding="utf-8")) if args.asset_config else None
    if args.asset_config and (not isinstance(asset, dict) or set(asset) - {"battery", "costs", "auction_assumptions"}):
        parser.error("Asset config must be a JSON object with battery, costs or auction_assumptions fields")
    run(args, asset=asset)


if __name__ == "__main__":
    main()
