"""Test day-ahead schedules that reserve room for forecast intraday trades."""

import argparse
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_calibration import MINIMUM_DAYS, MINIMUM_WIDTH_EUR_MWH, RECENT_WEIGHT, WINDOW_DAYS
from .auction_history import confirmed_issues, gate_times, intraday_fit_history
from .auction_stack import (
    AUCTIONS, auction_oracle, fit_auction, make_auction_stages, prepare_auction_forecast,
    recalibrate_auction, replay_auction_day, solve_auction_plan,
)
from .auction_curves import executable_volume_caps
from .auction_tree import solve_auction_tree
from .day_ahead_lookahead import forecast_horizon
from .day_ahead_study import BASELINE as BASELINE_LABEL, REFERENCE, summarize
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import FUNDAMENTALS, QUANTILES, feature_frame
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
JOINT_DAY_AHEAD = "Day-ahead with intraday planning"
DAY_AHEAD_CONTROL = "Day-ahead scenarios alone"
RECENT_CALIBRATION = "Recent price calibration"


def forecast_evidence(prepared, market, method):
    _, test, estimates, _, _ = prepared
    fields = ["date", "delivery_utc", "gate", "ida_issued_at", "ida_published_at", "ida_status", "da_known", "ida_price"]
    rows = test[fields].reset_index(drop=True)
    values = pd.DataFrame(estimates, columns=[f"q{q * 100:02.0f}_eur_mwh" for q in QUANTILES])
    return rows.join(values).assign(market=market, calibration=method)


def forward_inputs(auctions, esios, gas, settings, battery, assumptions):
    """Predict later price spreads using features available before day-ahead clears."""
    fields = ["delivery_utc", "date", "price_eur_mwh", "volume_report_issued_at", *FORWARD_FEATURES]
    frame = feature_frame(auctions, esios, gas, as_of=Market.DAY_AHEAD)[fields]
    frame = frame.rename(columns={"price_eur_mwh": "da_price"})
    inputs = {}
    for market in AUCTIONS:
        observed = auctions.loc[auctions["market"].eq(market) & auctions["status"].eq("cleared"),
                                ["delivery_utc", "price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw", "volume_report_issued_at"]]
        observed = observed.rename(columns={"volume_report_issued_at": "ida_issued_at"})
        history = frame.merge(observed, on="delivery_utc", validate="one_to_one")
        da_issued = confirmed_issues(history["volume_report_issued_at"], gate_times(history["date"], Market.DAY_AHEAD))
        ida_issued = confirmed_issues(history["ida_issued_at"], gate_times(history["date"], market))
        history = history.assign(da_known=da_issued.notna(), ida_status="cleared",
                                 ida_issued_at=pd.concat([ida_issued, da_issued], axis=1).max(axis=1).where(ida_issued.notna()))
        training, calibration, _ = intraday_fit_history(history, market, Market.DAY_AHEAD,
                                                        settings["train_end"], settings["calibration_end"])
        if training.empty:
            raise ValueError(f"Missing training data for pre-day-ahead {market} spreads")
        model = lgb.train({"objective": "quantile", "alpha": 0.5, "learning_rate": 0.045,
                           "num_leaves": 31, "min_data_in_leaf": 60, "num_threads": 2, "verbosity": -1,
                           "seed": 2026, "deterministic": True, "force_col_wise": True},
                          lgb.Dataset(training[list(FORWARD_FEATURES)], label=training["price_eur_mwh"] - training["da_price"]),
                          num_boost_round=220)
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
    elif args.test == "calibration":
        scores, stages, calibrated_stages = {}, {}, {}
        forecast_rows = []
        for market in AUCTIONS:
            fixed = prepare_auction_forecast(*inputs, market, archive, settings)
            recent = recalibrate_auction(fixed, market, settings["train_end"])
            scores[market] = {"Fixed calibration": fixed[-1], "Recent calibration": recent[-1]}
            stages[market] = make_auction_stages(fixed, settings["scenarios"])
            calibrated_stages[market] = make_auction_stages(recent, settings["scenarios"])
            forecast_rows.extend((forecast_evidence(fixed, market, "Fixed calibration"),
                                  forecast_evidence(recent, market, "Recent calibration")))
            print(f"Prepared calibration comparison for {market}", flush=True)
    else:
        stages = {market: fit_auction(*inputs, market, archive, settings)[0] for market in AUCTIONS}
    curve_data = getattr(args, "curve_data", None)
    if args.test == "curve" and curve_data is None:
        curve_data = Path("data/fresh/auction_curves.csv")
    if curve_data is not None:
        stages, price_band = executable_volume_caps(stages, curve_data, assumptions.opposing_volume_share)
        if args.test == "calibration":
            calibrated_stages, _ = executable_volume_caps(calibrated_stages, curve_data, assumptions.opposing_volume_share)
    stress = stressed_liquidity or curve_data is not None
    volume, margin = 2.0, 10.0
    base_tolerance = metadata["max_terminal_error_mwh"]
    tolerance = args.terminal_error if args.test in ("inventory", "curve") else base_tolerance
    quote_quantile = 0.75 if args.test == "quotes" else None
    forecasts = forward_inputs(*inputs, settings, battery, assumptions) if args.test == "lookahead" else None
    if args.test == "day-ahead-tree":
        forward, audit = forecast_horizon(inputs, archive, settings, battery, assumptions)
        planning_solver = make_solver(solver[0])
        planning_solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.planning_seconds
        auction_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + assumptions.final_import_fee_eur_mwh)
        schedules = []
    label = {"lookahead": COORDINATED, "quotes": QUANTILE_QUOTES, "recourse": RECOURSE, "tree": AUCTION_TREE,
             "calibration": RECENT_CALIBRATION, "day-ahead-tree": JOINT_DAY_AHEAD,
             "curve": f"{tolerance:g} MWh charge tolerance",
             "inventory": f"{tolerance:g} MWh charge tolerance"}[args.test]

    daily = []
    same_schedule_benchmark = args.test in ("tree", "calibration")
    for day_count, (day, group) in enumerate(baseline.groupby("date", sort=True), start=1):
        rows = group[["delivery_utc", "duration_minutes", "price_eur_mwh", "imbalance_up", "imbalance_down",
                      "imported_mwh", "exported_mwh"]].reset_index(drop=True)
        _, _, _, current = replay_auction_day(rows, stages, day, battery, costs, assumptions, solver,
                                              metadata["risk_weight"], base_tolerance)
        current_net, current_imbalance = current["net_eur"].sum(), current["deviation_mwh"].abs().sum()
        if args.test == "day-ahead-tree":
            horizon = forward[day]
            if not horizon.timeline.equals(pd.DatetimeIndex(rows["delivery_utc"])):
                raise ValueError(f"{day:%Y-%m-%d}: day-ahead paths and execution tape do not align")
            hours = np.full(len(rows), 0.25)
            risk = metadata["risk_weight"]
            control = solve_dispatch(horizon.prices, hours, battery, auction_costs, solver, risk_weight=risk)
            entry = rows.assign(imported_mwh=control.imported_mwh, exported_mwh=control.exported_mwh)
            control_da, _, _, control_final = replay_auction_day(entry, stages, day, battery, costs, assumptions, solver,
                                                                risk, tolerance)
            buy, sell = horizon.recovery_premiums
            plan = solve_auction_tree(
                control.exported_mwh - control.imported_mwh, horizon.auctions, battery, costs, assumptions, planning_solver,
                risk, tolerance, day_ahead_prices=horizon.prices,
                deficit_eur_soc=(horizon.late_price + buy + costs.marginal_import_eur_mwh) / battery.charge_efficiency,
                surplus_eur_soc=(horizon.late_price + sell + costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency,
            )
            dispatch = scheduled_dispatch(plan.schedule_mwh, hours, battery, solver)
            if not np.isclose(dispatch.soc_mwh[-1], battery.target_soc_mwh, rtol=0, atol=1e-6):
                raise ValueError(f"{day:%Y-%m-%d}: the day-ahead plan must restore starting charge")
            schedules.append(rows[["delivery_utc"]].assign(date=day, status=plan.status,
                             day_ahead_control_mwh=control.exported_mwh - control.imported_mwh,
                             planned_day_ahead_mwh=plan.schedule_mwh, planned_soc_mwh=dispatch.soc_mwh))
            rows = rows.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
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
            if not np.isclose(dispatch.soc_mwh[-1], battery.target_soc_mwh, rtol=0, atol=1e-6):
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
        candidate_stages = calibrated_stages if args.test == "calibration" else stages
        da, _, _, final = replay_auction_day(rows, candidate_stages, day, battery, costs, assumptions, solver,
                                            metadata["risk_weight"], tolerance, acceptance_quantile=quote_quantile,
                                            order_policy=order_policy)
        window = group["window"].iat[0]
        cases = [(BASELINE_LABEL, current_net, group["net_eur"].sum(), current_imbalance),
                 (label, final["net_eur"].sum(), da["net_eur"].sum(), final["deviation_mwh"].abs().sum())]
        if args.test == "day-ahead-tree":
            cases.append((DAY_AHEAD_CONTROL, control_final["net_eur"].sum(), control_da["net_eur"].sum(),
                          control_final["deviation_mwh"].abs().sum()))
        if not stress:
            hindsight = benchmark.at[day, "all_auctions_eur"]
            if args.test == "day-ahead-tree":
                hindsight = auction_oracle(rows["price_eur_mwh"].to_numpy(), horizon.timeline, stages, day, battery,
                                          costs, assumptions, solver, inventory_tolerance=tolerance)
            cases.append((REFERENCE, hindsight, benchmark.at[day, "day_ahead_eur"], 0.0))
        if same_schedule_benchmark:
            initial = rows["exported_mwh"].to_numpy() - rows["imported_mwh"].to_numpy()
            perfect = auction_oracle(rows["price_eur_mwh"].to_numpy(), pd.DatetimeIndex(rows["delivery_utc"]),
                                     stages, day, battery, costs, assumptions, solver,
                                     inventory_tolerance=tolerance, fixed_day_ahead=initial)
            cases.append((FIXED_DAY_AHEAD_ORACLE, perfect, group["net_eur"].sum(), 0.0))
        daily.extend({"date": day, "window": window, "strategy": name, "net_eur": net,
                      "day_ahead_eur": standalone, "imbalance_mwh": imbalance}
                     for name, net, standalone, imbalance in cases)
        if args.test in ("tree", "day-ahead-tree") or day_count % 10 == 0 or day.strftime("%Y-%m-%d") == last:
            progress = f" · {plan.status}" if args.test == "day-ahead-tree" else ""
            print(f"Tested through {day:%Y-%m-%d} ({day_count} days){progress}", flush=True)
    results = pd.DataFrame(daily)
    if results.empty or results["date"].nunique() != len(pd.date_range(first, last)):
        raise ValueError("The source replay does not cover every requested date")
    summary = summarize(results)
    report = {**settings, "solver": solver[0], "summary": summary, "input_forecast": chosen, "test": args.test,
              "base_terminal_error_mwh": base_tolerance, "volume_share": assumptions.opposing_volume_share,
              "stressed_liquidity": stressed_liquidity}
    if curve_data is not None:
        report["price_band_eur_mwh"] = price_band
    if args.test == "lookahead":
        report.update(planned_max_volume_mwh_per_auction=volume, planning_margin_eur_mwh=margin)
    elif args.test == "quotes":
        report["acceptance_quantile"] = quote_quantile
    elif args.test in ("inventory", "curve"):
        report["max_terminal_error_mwh"] = tolerance
    elif args.test == "recourse":
        report.update(planning_paths=PLANNING_PATHS, minimum_expected_gain_eur=MIN_EXPECTED_GAIN_EUR)
    elif args.test == "tree":
        report.update(planning_paths=TREE_PATHS, planned_at=["IDA1", "IDA2"], risk_weight=metadata["risk_weight"])
    elif args.test == "day-ahead-tree":
        ledger = pd.concat(schedules, ignore_index=True)
        counts = ledger.drop_duplicates("date")["status"].value_counts().to_dict()
        report.update(planning_paths=TREE_PATHS, planned_at=["DA"], risk_weight=metadata["risk_weight"],
                      planning_seconds=args.planning_seconds, solve_status=counts, forecast_history=audit)
        atomic_write(args.output / "day_ahead_schedules.csv", ledger.to_csv(index=False).encode("utf-8"))
    elif args.test == "calibration":
        report.update(forecast_scores=scores, calibration_window_days=WINDOW_DAYS, minimum_days=MINIMUM_DAYS,
                      recent_weight=RECENT_WEIGHT, minimum_width_eur_mwh=MINIMUM_WIDTH_EUR_MWH)
        atomic_write(args.output / "price_forecasts.csv", pd.concat(forecast_rows).to_csv(index=False).encode("utf-8"))
    if same_schedule_benchmark:
        for entries in summary.values():
            reference = entries[FIXED_DAY_AHEAD_ORACLE]["profit_eur"]
            for key in (BASELINE_LABEL, label):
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
    parser.add_argument("--test", choices=("lookahead", "quotes", "inventory", "recourse", "tree", "day-ahead-tree", "calibration", "curve"),
                        default="lookahead")
    parser.add_argument("--planning-seconds", type=float, default=12.0, help="Time limit for each day-ahead tree solve")
    parser.add_argument("--curve-data", type=Path, help="Apply the same observed order-curve volume caps to both policies")
    parser.add_argument("--terminal-error", type=float, default=4.0, help="MWh from the target for the inventory test")
    parser.add_argument("--volume-share", type=float, help="Apply a different liquidity assumption to both policies")
    args = parser.parse_args()
    if args.stack.resolve() == args.output.resolve():
        parser.error("Use separate input and output folders")
    if not np.isfinite(args.terminal_error) or args.terminal_error < 0:
        parser.error("The charge tolerance must be finite and nonnegative")
    if not np.isfinite(args.planning_seconds) or args.planning_seconds <= 0:
        parser.error("The planning time limit must be finite and positive")
    if args.volume_share is not None and not 0 <= args.volume_share <= 1:
        parser.error("The liquidity share must be between zero and one")
    run(args)


if __name__ == "__main__":
    main()
