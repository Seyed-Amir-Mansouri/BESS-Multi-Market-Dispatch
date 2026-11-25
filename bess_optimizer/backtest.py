"""Run and compare day-ahead strategies on a held-out Spanish delivery window."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import FEATURES, QUANTILES, feature_frame, fit_forecast
from .omie import atomic_write
from .settlement import metered_charges, wear_charges

STRATEGIES = ("Perfect foresight", "Previous week", "Median forecast", "Stochastic", "Stochastic + gas")


def evaluate(frame, forecasts, predicted, battery, costs, solver, risk_weight, scenario_count):
    output = []
    for day, rows in frame.groupby("date", sort=True):
        rows = rows.copy()
        actual = rows["price_eur_mwh"].to_numpy()
        if not np.isfinite(actual).all():
            raise ValueError(f"Missing day-ahead prices on {day:%Y-%m-%d}")
        hours = rows["duration_minutes"].to_numpy() / 60
        seed = int(day.strftime("%Y%m%d"))
        values, gas_values = (result[rows.index] for result in predicted)
        previous_week = rows["lag_7d"].fillna(rows["lag_1d"]).fillna(rows["previous_daily_mean"]).to_numpy()
        quarters = rows["quarter"].to_numpy()
        scenarios = (
            actual, previous_week, values[:, 4],
            forecasts[0].scenarios(values, quarters, scenario_count, seed),
            forecasts[1].scenarios(gas_values, quarters, scenario_count, seed),
        )
        for strategy, paths in zip(STRATEGIES, scenarios, strict=True):
            risk = risk_weight if paths.ndim == 2 else 0.0
            decision = solve_dispatch(paths, hours, battery, costs, solver, risk_weight=risk)
            net = decision.settle(actual, costs, hours=hours)
            output.append(pd.DataFrame({
                "date": rows["date"].to_numpy(), "delivery_utc": rows["delivery_utc"].to_numpy(),
                "duration_minutes": rows["duration_minutes"].to_numpy(), "strategy": strategy,
                "price_eur_mwh": actual, "q10": values[:, 2], "q50": values[:, 4], "q90": values[:, 6],
                "gas_q10": gas_values[:, 2], "gas_q50": gas_values[:, 4], "gas_q90": gas_values[:, 6],
                "imported_mwh": decision.imported_mwh, "exported_mwh": decision.exported_mwh,
                "soc_mwh": decision.soc_mwh, "net_eur": net,
                "wear_eur": wear_charges(decision.exported_mwh, hours, costs),
                **metered_charges(decision.imported_mwh, decision.exported_mwh, costs),
            }))
    return pd.concat(output, ignore_index=True)


def run(args):
    auctions = pd.read_csv(args.auctions)
    fundamentals = pd.read_csv(args.esios)
    gas = pd.read_csv(args.gas)
    frame = feature_frame(auctions, fundamentals, gas)
    train_end, calibration_end, test_start, test_end = map(
        pd.Timestamp, (args.train_end, args.calibration_end, args.test_start, args.test_end)
    )
    if not train_end < calibration_end < test_start <= test_end:
        raise ValueError("Training, calibration, and test periods must be in chronological order")
    train = frame.loc[frame["date"].le(train_end)]
    calibration = frame.loc[frame["date"].gt(train_end) & frame["date"].le(calibration_end)]
    test = frame.loc[frame["date"].between(test_start, test_end)].reset_index(drop=True)
    if min(len(train), len(calibration), len(test)) == 0:
        raise ValueError("Missing input data in training, calibration, or test period")
    if test["date"].nunique() != (test_end - test_start).days + 1:
        raise ValueError("Some held-out delivery days are absent from the archive")
    if not train["duration_minutes"].eq(15).all():
        raise ValueError("The day-ahead model requires quarter-hour training prices")
    for label, partition in (("training", train), ("calibration", calibration), ("test", test)):
        if partition[FEATURES[-4:]].isna().any().any():
            raise ValueError(f"Missing ESIOS forecast inputs in {label} data")
    battery = Battery(import_mw=args.import_mw, export_mw=args.export_mw, usable_mwh=args.usable_mwh,
                      initial_soc_mwh=args.usable_mwh / 2)
    costs = TradingCosts(args.import_cost, args.export_cost, args.wear_cost,
                         import_tax_eur_mwh=args.import_tax, export_tax_eur_mwh=args.export_tax)
    solver = make_solver(args.solver)
    forecasts = tuple(
        fit_forecast(train, calibration, use_gas=use_gas, rolling=args.forecast_mode == "rolling")
        for use_gas in (False, True)
    )
    predicted = tuple(model.predict(test, calibration) for model in forecasts)
    print(f"Forecasts fitted on {train['date'].nunique()} days. Running {test['date'].nunique()} days with {solver[0]}.", flush=True)
    results = evaluate(test, forecasts, predicted, battery, costs, solver, args.risk_weight, args.scenarios)
    metrics = {}
    for name, estimate in zip(("without_gas", "with_gas"), predicted, strict=True):
        error = test["price_eur_mwh"].to_numpy()[:, None] - estimate
        metrics[name] = {
            "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
            "median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
            "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()),
        }
    metadata = {
        "market": "Day-ahead", "solver": solver[0], "test_start": args.test_start,
        "test_end": args.test_end, "train_end": args.train_end, "calibration_end": args.calibration_end,
        "battery": asdict(battery), "costs": asdict(costs), "risk_weight": args.risk_weight,
        "scenarios": args.scenarios, "forecast_mode": args.forecast_mode, "forecast_scores": metrics,
    }
    atomic_write(args.output / "dispatch.csv", results.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(metadata, indent=2).encode("utf-8"))
    print(results.groupby("strategy")["net_eur"].sum().round(2).to_string())
    print(f"Results saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auctions", type=Path, default=Path("data/omie_2025-10-01_2026-10-31.csv"))
    parser.add_argument("--esios", type=Path, default=Path("data/esios_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--gas", type=Path, default=Path("data/mibgas_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--output", type=Path, default=Path("runs/day_ahead"))
    parser.add_argument("--train-end", default="2026-05-31")
    parser.add_argument("--calibration-end", default="2026-07-31")
    parser.add_argument("--test-start", default="2026-08-01")
    parser.add_argument("--test-end", default="2026-10-31")
    parser.add_argument("--import-mw", type=float, default=20)
    parser.add_argument("--export-mw", type=float, default=20)
    parser.add_argument("--usable-mwh", type=float, default=40)
    parser.add_argument("--import-cost", type=float, default=0)
    parser.add_argument("--export-cost", type=float, default=0)
    parser.add_argument("--import-tax", type=float, default=0, help="Applicable EUR per metered MWh imported")
    parser.add_argument("--export-tax", type=float, default=0, help="Applicable EUR per metered MWh exported")
    parser.add_argument("--wear-cost", type=float, default=5)
    parser.add_argument("--risk-weight", type=float, default=0.10)
    parser.add_argument("--scenarios", type=int, default=32)
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--forecast-mode", default="fixed", choices=("fixed", "rolling"))
    args = parser.parse_args()
    if args.scenarios < 2 or not 0 <= args.risk_weight <= 1:
        parser.error("Use at least two scenarios and a risk weight between zero and one")
    run(args)


if __name__ == "__main__":
    main()
