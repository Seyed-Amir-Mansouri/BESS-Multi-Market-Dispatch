"""Run and compare day-ahead strategies on a held-out Spanish delivery window."""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_history import confirmed_prices, published_history
from .continuous import ContinuousAssumptions
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .forecast import FEATURES, QUANTILES, ROLLING_WINDOW_DAYS, feature_frame, fit_forecast
from .fundamental_history import ARCHIVE_KEY, coverage, load_archive
from .ida1 import AuctionAssumptions
from .market import Market
from .market_inputs import read_market_inputs
from .omie import atomic_write
from .settlement import metered_charges, wear_charges

STRATEGIES = ("Perfect foresight", "Previous week", "Median forecast", "Stochastic", "Stochastic + gas")


def asset_settings(args):
    data = json.loads(args.asset_config.read_text(encoding="utf-8-sig")) if args.asset_config else {}
    sections = ("battery", "costs", "auction_assumptions", "continuous_assumptions")
    if not isinstance(data, dict) or set(data).difference(sections) or any(not isinstance(section, dict) for section in data.values()):
        raise ValueError("Use a JSON asset configuration with battery, costs, auction_assumptions or continuous_assumptions objects")
    battery = {**data.get("battery", {}), **{name: getattr(args, name) for name in ("import_mw", "export_mw", "usable_mwh")
                                          if getattr(args, name) is not None}}
    battery.setdefault("initial_soc_mwh", battery.get("usable_mwh", Battery.usable_mwh) / 2)
    cli_costs = {"import_cost": "import_eur_mwh", "export_cost": "export_eur_mwh", "import_tax": "import_tax_eur_mwh",
                 "export_tax": "export_tax_eur_mwh", "wear_cost": "wear_eur_mwh_discharged"}
    costs = {**data.get("costs", {}), **{field: getattr(args, option) for option, field in cli_costs.items()
                                        if getattr(args, option) is not None}}
    assumptions = AuctionAssumptions(**data["auction_assumptions"]) if "auction_assumptions" in data else None
    continuous = ContinuousAssumptions(**data["continuous_assumptions"]) if "continuous_assumptions" in data else None
    return Battery(**battery), TradingCosts(**costs), assumptions, continuous


def evaluate(frame, forecasts, predicted, battery, costs, solver, risk_weight, scenario_count, *,
             minimum_day_ahead_fill=1., day_ahead_recovery_periods=None, final_import_fee_eur_mwh=0.,
             lookahead_days=2, forward=None, evaluation_end=None, progress=False):
    """Plan two delivery days, commit the first, and preserve its closing charge."""
    if lookahead_days not in (1, 2):
        raise ValueError("Lookahead must be one or two delivery days")
    if lookahead_days == 2 and forward is None:
        raise ValueError("Two-day planning requires forecasts made before the first day's auction")
    objective_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + final_import_fee_eur_mwh)
    dates = pd.DatetimeIndex(frame["date"].unique()).sort_values()
    end = pd.Timestamp(evaluation_end) if evaluation_end is not None else dates[-1]
    evaluated = dates[dates <= end]
    if not len(evaluated) or not dates.equals(pd.date_range(dates[0], dates[-1])):
        raise ValueError("Planning requires contiguous delivery days")
    if lookahead_days == 2 and end + pd.Timedelta(days=1) not in dates:
        raise ValueError("Include the following delivery day to complete the final two-day planning window")
    opening = dict.fromkeys(STRATEGIES, battery.initial_soc_mwh)
    observed = frame.loc[frame.date.le(end)]
    # This reference knows the entire evaluation window and shares only the
    # physical starting and final charge, never the strategy's midnight targets.
    if progress and lookahead_days == 2:
        print("Solving the full-window day-ahead reference.", flush=True)
    oracle = solve_dispatch(observed.price_eur_mwh.to_numpy(), observed.duration_minutes.to_numpy() / 60,
                            battery, objective_costs, solver,
                            minimum_day_ahead_fill=minimum_day_ahead_fill,
                            day_ahead_recovery_periods=day_ahead_recovery_periods) if lookahead_days == 2 else None
    oracle_offset = 0
    output = []
    groups = dict(tuple(frame.groupby("date", sort=True)))
    for day in evaluated:
        if progress and (day == evaluated[0] or day.day == 1):
            print(f"Planning delivery from {day:%Y-%m-%d}.", flush=True)
        rows = groups[day]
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
        following = groups.get(day + pd.Timedelta(days=1)) if lookahead_days == 2 else None
        future_hours = np.concatenate([hours, following.duration_minutes.to_numpy() / 60]) if following is not None else hours
        for strategy, paths in zip(STRATEGIES, scenarios, strict=True):
            risk = risk_weight if paths.ndim == 2 else 0.0
            start = opening[strategy] if lookahead_days == 2 else battery.initial_soc_mwh
            asset = replace(battery, initial_soc_mwh=start, terminal_soc_mwh=battery.target_soc_mwh)
            if oracle is not None and strategy == STRATEGIES[0]:
                portion = slice(oracle_offset, oracle_offset + len(rows))
                decision = replace(oracle, imported_mwh=oracle.imported_mwh[portion],
                                   exported_mwh=oracle.exported_mwh[portion], soc_mwh=oracle.soc_mwh[portion])
            else:
                if following is not None:
                    future = np.asarray(forward)[following.index]
                    if not np.isfinite(future).all():
                        raise ValueError("Every second-day interval needs a finite gate-safe forecast")
                    paths = np.concatenate([paths, np.broadcast_to(future, (*paths.shape[:-1], len(future)))], axis=-1)
                boundary = (len(rows) - 1, battery.target_soc_mwh, battery.target_soc_mwh) if following is not None and day == end else None
                decision = solve_dispatch(paths, future_hours, asset, objective_costs, solver, risk_weight=risk,
                                          interim_soc_bounds=boundary, minimum_day_ahead_fill=minimum_day_ahead_fill,
                                          day_ahead_recovery_periods=day_ahead_recovery_periods)
                decision = replace(decision, imported_mwh=decision.imported_mwh[:len(rows)],
                                   exported_mwh=decision.exported_mwh[:len(rows)], soc_mwh=decision.soc_mwh[:len(rows)])
            closing = float(np.clip(decision.soc_mwh[-1], 0., battery.usable_mwh))
            opening[strategy] = closing
            net = decision.settle(actual, objective_costs, hours=hours)
            output.append(pd.DataFrame({
                "date": rows["date"].to_numpy(), "delivery_utc": rows["delivery_utc"].to_numpy(),
                "duration_minutes": rows["duration_minutes"].to_numpy(), "strategy": strategy,
                "price_eur_mwh": actual, "q10": values[:, 2], "q50": values[:, 4], "q90": values[:, 6],
                "gas_q10": gas_values[:, 2], "gas_q50": gas_values[:, 4], "gas_q90": gas_values[:, 6],
                "imported_mwh": decision.imported_mwh, "exported_mwh": decision.exported_mwh,
                "soc_mwh": decision.soc_mwh, "net_eur": net,
                "opening_soc_mwh": start, "target_soc_mwh": closing,
                "lookahead_days": lookahead_days,
                "decision_utc": pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())),
                "planning_last_delivery_date": str((day + pd.Timedelta(days=lookahead_days - 1)).date()),
                "wear_eur": wear_charges(decision.exported_mwh, hours, costs),
                "final_import_fee_eur": decision.imported_mwh * final_import_fee_eur_mwh,
                "da_revenue_tax_eur": decision.exported_mwh * costs.sale_tax(actual, "DA"),
                **metered_charges(decision.imported_mwh, decision.exported_mwh, costs),
            }))
        oracle_offset += len(rows)
    return pd.concat(output, ignore_index=True)


def run(args):
    battery, costs, assumptions, continuous = asset_settings(args)
    (auctions, fundamentals, gas), fingerprints = read_market_inputs(args.auctions, args.esios, args.gas)
    archive, archive_metadata = load_archive(args.fundamental_vintages) if args.fundamental_vintages else (None, None)
    frame = feature_frame(auctions, fundamentals, gas, as_of=Market.DAY_AHEAD, fundamental_archive=archive)
    train_end, calibration_end, test_start, test_end = map(
        pd.Timestamp, (args.train_end, args.calibration_end, args.test_start, args.test_end)
    )
    if not train_end < calibration_end < test_start <= test_end:
        raise ValueError("Training, calibration, and test periods must be in chronological order")
    frame["known_at"] = confirmed_prices(frame)
    one_day = pd.Timedelta(days=1)
    train, calibration, audit = published_history(frame, train_end + one_day, calibration_end + one_day)
    planning_end = test_end + pd.Timedelta(days=args.lookahead_days - 1)
    planning = frame.loc[frame["date"].between(test_start, planning_end)].reset_index(drop=True)
    test = planning.loc[planning.date.le(test_end)].copy()
    if min(len(train), len(calibration), len(test)) == 0:
        raise ValueError("Missing input data in training, calibration, or test period")
    expected = pd.DatetimeIndex([period for day in pd.date_range(test_start, test_end)
                                 for period in Market.DAY_AHEAD.periods(day.date())])
    if not pd.DatetimeIndex(test["delivery_utc"]).equals(expected) or not test["duration_minutes"].eq(15).all():
        raise ValueError("The holdout must contain every quarter-hour delivery interval in the requested window")
    planning_timeline = pd.DatetimeIndex([period for day in pd.date_range(test_start, planning_end)
                                         for period in Market.DAY_AHEAD.periods(day.date())])
    if not pd.DatetimeIndex(planning.delivery_utc).equals(planning_timeline):
        raise ValueError("Two-day planning needs complete input coverage through the day after the evaluation ends")
    if not train["duration_minutes"].eq(15).all():
        if not args.allow_hourly_training or not train["duration_minutes"].isin((15, 60)).all():
            raise ValueError("The day-ahead model requires quarter-hour training prices unless hourly training is enabled")
        if not calibration["duration_minutes"].eq(15).all():
            raise ValueError("With hourly training, keep calibration on actual quarter-hour market results")
    partitions = {"training": train, "calibration": calibration, "test": test}
    for label, partition in partitions.items():
        if archive is None and partition[FEATURES[-4:]].isna().any().any():
            raise ValueError(f"Missing ESIOS forecast inputs in {label} data")
    solver = make_solver(args.solver)
    anchored = args.forecast_mode in ("rolling", "anchored-fixed")
    update_offsets = args.forecast_mode in ("rolling", "rolling-offsets")
    forecasts = tuple(
        fit_forecast(train, calibration, use_gas=use_gas, rolling=anchored)
        for use_gas in (False, True)
    )
    # Preserve the frozen fit, then allow the rolling policy to use newly published results before the holdout starts.
    residual_history = frame.loc[frame["date"].gt(train_end) & frame["date"].lt(test_start)]
    predicted = tuple(model.predict(planning, residual_history, update_offsets=update_offsets) for model in forecasts)
    forward, forward_audit = None, None
    if args.lookahead_days == 2:
        from .day_ahead_horizon import forward_forecast
        forward, _, forward_audit = forward_forecast((auctions, fundamentals, gas),
            {"train_end": args.train_end, "calibration_end": args.calibration_end}, planning_timeline)
    print(f"Forecasts fitted on {train['date'].nunique()} days. Running {test['date'].nunique()} days with {solver[0]}.", flush=True)
    results = evaluate(planning, forecasts, predicted, battery, costs, solver, args.risk_weight, args.scenarios,
                       minimum_day_ahead_fill=args.minimum_day_ahead_fill,
                       day_ahead_recovery_periods=args.day_ahead_recovery_periods,
                       final_import_fee_eur_mwh=assumptions.final_import_fee_eur_mwh if assumptions else 0.,
                       lookahead_days=args.lookahead_days, forward=forward, evaluation_end=test_end, progress=True)
    metrics = {}
    for name, estimate in zip(("without_gas", "with_gas"), predicted, strict=True):
        error = test["price_eur_mwh"].to_numpy()[:, None] - estimate[:len(test)]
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
        "price_anchor_model": anchored,
        "day_ahead_market_inputs_sha256": fingerprints,
        "published_history": audit,
        "planning": {"lookahead_days": args.lookahead_days, "commit_days": 1,
                     "carry_soc": args.lookahead_days == 2, "planning_end": str(planning_end.date()),
                     "final_evaluation_soc_mwh": battery.target_soc_mwh,
                     "second_day_forecast_history": forward_audit,
                     "reference": "Full-window perfect foresight" if args.lookahead_days == 2 else "Daily reset perfect foresight"},
    }
    if update_offsets:
        metadata["rolling_calibration"] = {"window_days": ROLLING_WINDOW_DAYS, "history_starts_after": args.train_end,
                                           "requires_clearing_report_before_gate": True}
    if args.allow_hourly_training:
        metadata["training_resolution_rows"] = {
            str(duration): int(count) for duration, count in train["duration_minutes"].value_counts().items()
        }
    if assumptions is not None:
        metadata["auction_assumptions"] = asdict(assumptions)
        metadata["day_ahead_final_import_fee_eur_mwh"] = assumptions.final_import_fee_eur_mwh
    if continuous is not None:
        metadata["continuous_assumptions"] = asdict(continuous)
    if args.minimum_day_ahead_fill < 1:
        metadata["day_ahead_fill_guard"] = {"minimum_fraction": args.minimum_day_ahead_fill,
                                            "settlement_assumed_fraction": 1.,
                                            "recovery_periods": args.day_ahead_recovery_periods}
    if archive_metadata is not None:
        metadata[ARCHIVE_KEY] = archive_metadata
        metadata["fundamental_availability"] = {label: {"intervals": len(partition), **coverage(partition)}
                                                for label, partition in partitions.items()}
    atomic_write(args.output / "dispatch.csv", results.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(metadata, indent=2).encode("utf-8"))
    print(results.groupby("strategy")["net_eur"].sum().round(2).to_string())
    print(f"Results saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auctions", type=Path, default=Path("data/omie_2025-10-01_2026-10-31.csv"))
    parser.add_argument("--esios", type=Path, default=Path("data/esios_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--gas", type=Path, default=Path("data/mibgas_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--fundamental-vintages", type=Path, help="CSV of forecast values with their recorded receipt times")
    parser.add_argument("--output", type=Path, default=Path("runs/day_ahead"))
    parser.add_argument("--train-end", default="2026-05-31")
    parser.add_argument("--calibration-end", default="2026-07-31")
    parser.add_argument("--test-start", default="2026-08-01")
    parser.add_argument("--test-end", default="2026-10-30",
                        help="Last evaluated delivery date; retain the following day in the input files")
    parser.add_argument("--lookahead-days", type=int, choices=(1, 2), default=2,
                        help="Delivery-day planning horizon; commit one day and carry charge (default: 2)")
    parser.add_argument("--allow-hourly-training", action="store_true",
                        help="Include native hourly results in training, with actual quarter-hour calibration and evaluation")
    parser.add_argument("--asset-config", type=Path, help="JSON battery, costs, and optional auction or continuous trading assumptions")
    parser.add_argument("--import-mw", type=float)
    parser.add_argument("--export-mw", type=float)
    parser.add_argument("--usable-mwh", type=float)
    parser.add_argument("--import-cost", type=float)
    parser.add_argument("--export-cost", type=float)
    parser.add_argument("--import-tax", type=float, help="Applicable EUR per metered MWh imported")
    parser.add_argument("--export-tax", type=float, help="Applicable EUR per metered MWh exported")
    parser.add_argument("--wear-cost", type=float)
    parser.add_argument("--risk-weight", type=float, default=0.10)
    parser.add_argument("--scenarios", type=int, default=32)
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--forecast-mode", default="fixed", choices=("fixed", "rolling", "rolling-offsets", "anchored-fixed"))
    parser.add_argument("--minimum-day-ahead-fill", type=float, default=1.,
                        help="Protect battery charge for independent interval fills between this fraction and 100%%")
    parser.add_argument("--day-ahead-recovery-periods", type=int,
                        help="With the partial-fill guard, keep the target charge reachable in these final quarters")
    args = parser.parse_args()
    if args.scenarios < 2 or not 0 <= args.risk_weight <= 1:
        parser.error("Use at least two scenarios and a risk weight between zero and one")
    if not 0 <= args.minimum_day_ahead_fill <= 1:
        parser.error("Minimum day-ahead fill must be between zero and one")
    run(args)


if __name__ == "__main__":
    main()
