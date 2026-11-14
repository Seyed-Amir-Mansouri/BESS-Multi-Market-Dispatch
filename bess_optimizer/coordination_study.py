"""Test day-ahead schedules that reserve room for forecast intraday trades."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, STACK_LABELS, auction_oracle, fit_auction, replay_auction_day, solve_auction_plan
from .auction_curves import executable_volume_caps
from .day_ahead_study import BASELINE as BASELINE_LABEL, REFERENCE, summarize
from .dispatch import Battery, TradingCosts, make_solver
from .forecast import FUNDAMENTALS, feature_frame
from .gap_study import FIXED as FIXED_DAY_AHEAD_ORACLE
from .ida1 import AuctionAssumptions, BASELINE as DAY_AHEAD_STAGE, scheduled_dispatch
from .intraday_lookahead import (
    MIN_EXPECTED_GAIN_EUR, PLANNING_PATHS, TREE_PATHS, forecast_horizons, forecast_pairs, select_orders, tree_orders,
)
from .market import Market
from .omie import atomic_write

FORWARD_FEATURES = ("quarter", "weekday", "year_sin", "year_cos", *FUNDAMENTALS, "net_demand")
COORDINATED = "Plan for later auctions"
QUANTILE_QUOTES = "Limits from the forecast range"
RECOURSE = "Plan bids for the next auction"
AUCTION_TREE = "Joint auction bid sizing"


def forward_inputs(auctions, esios, gas, settings, battery, assumptions):
    """Predict later price spreads using features available before day-ahead clears."""
    frame = feature_frame(auctions, esios, gas)[["delivery_utc", "date", "price_eur_mwh", *FORWARD_FEATURES]]
    frame = frame.rename(columns={"price_eur_mwh": "da_price"})
    inputs = {}
    for market in AUCTIONS:
        observed = auctions.loc[auctions["market"].eq(market) & auctions["status"].eq("cleared"),
                                ["delivery_utc", "price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]]
        history = frame.merge(observed, on="delivery_utc", validate="one_to_one")
        training = history.loc[history["date"].le(settings["train_end"])]
        if training.empty:
            raise ValueError(f"Missing training data for pre-day-ahead {market} spreads")
        model = lgb.train({"objective": "quantile", "alpha": 0.5, "learning_rate": 0.045,
                           "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "verbosity": -1,
                           "seed": 2026, "deterministic": True, "force_col_wise": True},
                          lgb.Dataset(training[list(FORWARD_FEATURES)], label=training["price_eur_mwh"] - training["da_price"]),
                          num_boost_round=220)
        calibration = history.loc[history["date"].gt(settings["train_end"])
                                  & history["date"].le(settings["calibration_end"])]
        if calibration.empty:
            raise ValueError(f"Missing calibration liquidity for {market}")
        volume = calibration.groupby("quarter")[["cleared_sell_mw", "cleared_buy_mw"]].median()
        caps = volume.clip(lower=0) * assumptions.opposing_volume_share * 0.25
        caps["cleared_sell_mw"] = caps["cleared_sell_mw"].clip(upper=battery.import_mw * 0.25)
        caps["cleared_buy_mw"] = caps["cleared_buy_mw"].clip(upper=battery.export_mw * 0.25)
        test = frame.loc[frame["date"].between(settings["test_start"], settings["test_end"])]
        if market == Market.IDA3:
            test = test.loc[test["quarter"].ge(48)]
        forecasts = test[["delivery_utc"]].copy()
        forecasts["spread"] = model.predict(test[list(FORWARD_FEATURES)], num_threads=2)
        forecasts[["buy_cap", "sell_cap"]] = caps.reindex(test["quarter"]).fillna(0).to_numpy()
        inputs[market] = forecasts.set_index("delivery_utc")
    return inputs


def run(args):
    metadata = json.loads((args.stack / "stack_study.json").read_text(encoding="utf-8"))
    first = args.start or metadata["test_start"]
    last = args.end or metadata["test_end"]
    if not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Choose a test window inside the source auction comparison")
    settings = {key: metadata[key] for key in ("train_end", "calibration_end", "scenarios")}
    settings.update(test_start=first, test_end=last)
    inputs = [pd.read_csv(path) for path in (args.auctions, args.esios, args.gas)]
    auctions, esios, _ = inputs
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    data = pd.read_csv(args.stack / "dispatch.csv", parse_dates=["date"])
    chosen = metadata["selection"]
    data = data.loc[data["strategy"].eq(chosen) & data["date"].between(first, last)].copy()
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    baseline = data.loc[data["stage"].eq(DAY_AHEAD_STAGE)].sort_values("delivery_utc")
    originals = data.loc[data["stage"].eq(STACK_LABELS[-1])].groupby("date").agg(
        profit=("net_eur", "sum"), imbalance=("deviation_mwh", lambda x: x.abs().sum()),
    )
    benchmark = pd.read_csv(args.stack / "benchmark.csv", parse_dates=["date"]).set_index("date")

    battery = Battery(**metadata.get("battery", {}))
    costs = TradingCosts(**metadata.get("costs", {}))
    assumptions = AuctionAssumptions(**metadata.get("auction_assumptions", {}))
    stressed_liquidity = args.volume_share is not None and args.volume_share != assumptions.opposing_volume_share
    if stressed_liquidity:
        assumptions = replace(assumptions, opposing_volume_share=args.volume_share)
    solver = make_solver(args.solver)
    if args.test == "recourse":
        stages, pairs = forecast_pairs(*inputs, archive, settings)
    elif args.test == "tree":
        print("Fitting auction forecasts as of each decision gate", flush=True)
        stages, horizons = forecast_horizons(*inputs, archive, settings, length=3, paths=TREE_PATHS)
        print(f"Replaying joint auction bid sizing from {first} to {last}", flush=True)
    else:
        stages = {market: fit_auction(*inputs, market, archive, settings)[0] for market in AUCTIONS}
    if args.test == "curve":
        stages, price_band = executable_volume_caps(stages, args.curve_data, assumptions.opposing_volume_share)
    stress = stressed_liquidity or args.test == "curve"
    volume, margin = 2.0, 10.0
    base_tolerance = metadata["max_terminal_error_mwh"]
    tolerance = args.terminal_error if args.test in ("inventory", "curve") else base_tolerance
    quote_quantile = 0.75 if args.test == "quotes" else None
    forecasts = forward_inputs(*inputs, settings, battery, assumptions) if args.test == "lookahead" else None
    label = {"lookahead": COORDINATED, "quotes": QUANTILE_QUOTES, "recourse": RECOURSE, "tree": AUCTION_TREE,
             "curve": f"{tolerance:g} MWh charge tolerance",
             "inventory": f"{tolerance:g} MWh charge tolerance"}[args.test]

    daily = []
    for day_count, (day, group) in enumerate(baseline.groupby("date", sort=True), start=1):
        rows = group[["delivery_utc", "duration_minutes", "price_eur_mwh", "imbalance_up", "imbalance_down",
                      "imported_mwh", "exported_mwh"]].reset_index(drop=True)
        current_net = originals.at[day, "profit"]
        current_imbalance = originals.at[day, "imbalance"]
        if stress:
            *_, current = replay_auction_day(rows, stages, day, battery, costs, assumptions, solver,
                                             metadata["risk_weight"], base_tolerance)
            current_net, current_imbalance = current["net_eur"].sum(), current["deviation_mwh"].abs().sum()
        if forecasts is not None:
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            da_prices = group["forecast_eur_mwh"].to_numpy()
            estimates = []
            for market in AUCTIONS:
                prediction = forecasts[market].reindex(timeline).fillna(0)
                estimates.append((da_prices + prediction["spread"].to_numpy(), prediction["buy_cap"].to_numpy(),
                                  prediction["sell_cap"].to_numpy()))
            _, planned = solve_auction_plan(da_prices, estimates, battery, costs, assumptions, solver,
                                           inventory_tolerance=tolerance, prospective_volume_mwh=volume,
                                           price_margin_eur_mwh=margin)
            dispatch = scheduled_dispatch(planned, np.full(len(timeline), 0.25), battery, solver)
            if not np.isclose(dispatch.soc_mwh[-1], battery.initial_soc_mwh, rtol=0, atol=1e-6):
                raise ValueError(f"{day:%Y-%m-%d}: day-ahead plan does not restore starting charge")
            rows = rows.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
        order_policy = None
        if args.test == "recourse":
            order_policy = partial(select_orders, day=day, pairs=pairs, battery=battery, costs=costs,
                                   assumptions=assumptions, solver=solver, risk_weight=metadata["risk_weight"],
                                   terminal_tolerance=tolerance)
        elif args.test == "tree":
            order_policy = partial(tree_orders, day=day, horizons=horizons, battery=battery, costs=costs,
                                   assumptions=assumptions, solver=solver, risk_weight=metadata["risk_weight"],
                                   terminal_tolerance=tolerance)
        da, _, _, final = replay_auction_day(rows, stages, day, battery, costs, assumptions, solver,
                                            metadata["risk_weight"], tolerance, acceptance_quantile=quote_quantile,
                                            order_policy=order_policy)
        window = group["window"].iat[0]
        cases = [(BASELINE_LABEL, current_net, group["net_eur"].sum(), current_imbalance),
                 (label, final["net_eur"].sum(), da["net_eur"].sum(), final["deviation_mwh"].abs().sum())]
        if not stress:
            cases.append((REFERENCE, benchmark.at[day, "all_auctions_eur"], benchmark.at[day, "day_ahead_eur"], 0.0))
        if args.test == "tree":
            initial = rows["exported_mwh"].to_numpy() - rows["imported_mwh"].to_numpy()
            perfect = auction_oracle(rows["price_eur_mwh"].to_numpy(), pd.DatetimeIndex(rows["delivery_utc"]),
                                     stages, day, battery, costs, assumptions, solver,
                                     inventory_tolerance=tolerance, fixed_day_ahead=initial)
            cases.append((FIXED_DAY_AHEAD_ORACLE, perfect, group["net_eur"].sum(), 0.0))
        daily.extend({"date": day, "window": window, "strategy": name, "net_eur": net,
                      "day_ahead_eur": standalone, "imbalance_mwh": imbalance}
                     for name, net, standalone, imbalance in cases)
        if args.test == "tree" or day_count % 10 == 0 or day.strftime("%Y-%m-%d") == last:
            print(f"Tested through {day:%Y-%m-%d} ({day_count} days)", flush=True)
    results = pd.DataFrame(daily)
    if results.empty or results["date"].nunique() != len(pd.date_range(first, last)):
        raise ValueError("The source replay does not cover every requested date")
    summary = summarize(results)
    report = {**settings, "solver": solver[0], "summary": summary, "input_forecast": chosen, "test": args.test,
              "base_terminal_error_mwh": base_tolerance, "volume_share": assumptions.opposing_volume_share,
              "stressed_liquidity": stressed_liquidity}
    if args.test == "lookahead":
        report.update(planned_max_volume_mwh_per_auction=volume, planning_margin_eur_mwh=margin)
    elif args.test == "quotes":
        report["acceptance_quantile"] = quote_quantile
    elif args.test in ("inventory", "curve"):
        report["max_terminal_error_mwh"] = tolerance
        if args.test == "curve":
            report["price_band_eur_mwh"] = price_band
    elif args.test == "recourse":
        report.update(planning_paths=PLANNING_PATHS, minimum_expected_gain_eur=MIN_EXPECTED_GAIN_EUR)
    elif args.test == "tree":
        report.update(planning_paths=TREE_PATHS, planned_at=["IDA1", "IDA2"], risk_weight=metadata["risk_weight"])
        for window, entries in summary.items():
            reference = entries[FIXED_DAY_AHEAD_ORACLE]["profit_eur"]
            for key in (BASELINE_LABEL, AUCTION_TREE):
                profit = entries[key]["profit_eur"]
                entries[key]["fixed_schedule_oracle_gap_eur"] = reference - profit
                entries[key]["fixed_schedule_oracle_capture"] = profit / reference if reference > 0 else None
    atomic_write(args.output / "daily.csv", results.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "coordination.json", json.dumps(report, indent=2).encode("utf-8"))
    for window, entries in summary.items():
        print(window, pd.DataFrame.from_dict(entries, orient="index").round(3).to_string(), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"stack": "runs/day_ahead_stack_november", "output": "runs/auction_coordination_november",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv", "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, path in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--test", choices=("lookahead", "quotes", "inventory", "recourse", "tree", "curve"),
                        default="lookahead")
    parser.add_argument("--curve-data", type=Path, default=Path("data/fresh/auction_curves.csv"))
    parser.add_argument("--terminal-error", type=float, default=4.0, help="MWh from the target for the inventory test")
    parser.add_argument("--volume-share", type=float, help="Apply a different liquidity assumption to both policies")
    args = parser.parse_args()
    if args.stack.resolve() == args.output.resolve():
        parser.error("Use separate input and output folders")
    if not np.isfinite(args.terminal_error) or args.terminal_error < 0:
        parser.error("The charge tolerance must be finite and nonnegative")
    if args.volume_share is not None and not 0 <= args.volume_share <= 1:
        parser.error("The liquidity share must be between zero and one")
    run(args)


if __name__ == "__main__":
    main()
