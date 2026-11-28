"""Compare the day-ahead and intraday auction policy with matched hindsight."""

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import available_batches, solve_benchmark
from .five_market_revenue_tax import verify_cash
from .fundamental_history import ARCHIVE_KEY
from .ida1 import AuctionAssumptions
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import replay_day


def run(args):
    if args.output.resolve() in (args.baseline.resolve(), args.auction_replay.resolve()):
        raise ValueError("Choose a separate folder for the benchmark results")
    baseline = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    pilot = json.loads((args.auction_replay / "run.json").read_text(encoding="utf-8"))
    shared = ("train_end", "calibration_end", "battery", "costs", "day_ahead_fill_guard", ARCHIVE_KEY)
    if baseline["market"] != "Day-ahead" or any(baseline.get(key) != pilot.get(key) for key in shared):
        raise ValueError("Use a day-ahead baseline and auction replay with matching cutoffs, inputs and asset")
    first, last = args.start or baseline["test_start"], args.end or baseline["test_end"]
    if not baseline["test_start"] <= first <= last <= baseline["test_end"]:
        raise ValueError("Choose dates inside the saved day-ahead run")
    spec = pilot["auction_stack"]
    paths = market_input_paths(args, pilot.get("auction_market_input_paths"))
    inputs, fingerprints = read_market_inputs(**paths, expected=pilot["auction_market_inputs_sha256"],
                                              reference="auction replay")
    if baseline.get("day_ahead_market_inputs_sha256") != fingerprints:
        raise ValueError("The day-ahead baseline and auction replay used different market inputs")
    auctions, esios, gas = inputs
    for frame in auctions, esios:
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    settings = {**pilot, "test_start": first, "test_end": last}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    decisions = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    decisions = decisions.loc[decisions["strategy"].eq("Median forecast") & decisions["date"].between(first, last)].copy()
    decisions["delivery_utc"] = pd.to_datetime(decisions["delivery_utc"], utc=True, format="mixed")
    decisions = decisions.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    if not pd.DatetimeIndex(decisions["date"].unique()).equals(pd.date_range(first, last)):
        raise ValueError("The day-ahead run must contain a schedule for each requested day")

    solver, oracle = make_solver(args.strategy_solver), make_solver(args.solver)
    oracle[1].options["TimeLimit" if oracle[0] == "gurobi" else "time_limit"] = args.time_limit
    battery = Battery(**baseline["battery"])
    costs = TradingCosts(**baseline["costs"])
    auction = AuctionAssumptions(**spec["assumptions"])
    quote_quantiles = tuple(spec.get("quote_quantiles", ()))
    guard = baseline.get("day_ahead_fill_guard", {})
    ledger = []
    for day, rows in decisions.groupby("date"):
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))) or not rows["duration_minutes"].eq(15).all():
            raise ValueError(f"{day:%Y-%m-%d}: expected all quarter-hour periods in Madrid delivery order")
        asset = battery_for_delivery(battery, rows)
        rows = rows.reset_index(drop=True)
        prices, up, down = rows[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
        if not np.isfinite([prices, up, down]).all():
            raise ValueError(f"{day:%Y-%m-%d}: missing energy or imbalance prices")
        actual, _ = replay_day(rows, day, stages, {}, np.zeros(2), asset, costs, auction, auction,
                               solver, spec["risk_weight"], spec["max_terminal_error_mwh"], None, 0.,
                               quote_quantiles=quote_quantiles, quote_seconds=spec.get("quote_seconds", 5.))
        verify_cash(actual)
        assert_limits(actual, asset)
        profit = float(actual["net_eur"].sum())
        batches = tuple(available_batches(day, timeline, stages, {}, prices, asset, auction, auction, 0.,
                                          quote_quantiles=quote_quantiles))
        recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
        bound = solve_benchmark(prices, up, down, batches, recovery, spec["max_terminal_error_mwh"], asset,
                                costs, auction.final_import_fee_eur_mwh, oracle, fallback_solver=solver,
                                minimum_day_ahead_fill=guard.get("minimum_fraction", 1.),
                                day_ahead_recovery_periods=guard.get("recovery_periods"))
        floor = profit if bound.feasible_eur is None else max(profit, bound.feasible_eur)
        if floor > bound.upper_eur + .02:
            raise RuntimeError(f"{day:%Y-%m-%d}: the hindsight bound excludes a feasible strategy")
        ledger.append({"date": day.date().isoformat(), "strategy_eur": profit, "foresight_feasible_eur": floor,
                       "foresight_upper_eur": max(floor, bound.upper_eur)})
        print(f"Compared strategy and hindsight on {day:%Y-%m-%d}", flush=True)

    daily = pd.DataFrame(ledger)
    profit, floor, ceiling = daily[["strategy_eur", "foresight_feasible_eur", "foresight_upper_eur"]].sum()
    weights = np.clip(len(daily) * .10 - np.arange(len(daily)), 0., 1.)
    report = {"first": first, "last": last, "days": len(daily), "markets": [Market.DAY_AHEAD, *AUCTIONS],
              "strategy_eur": profit, "foresight_feasible_eur": floor, "foresight_upper_eur": ceiling,
              "gap_fraction": [1 - profit / value for value in (floor, ceiling)] if floor > 0 else None,
              "worst_10pct_daily_eur": float(weights @ np.sort(daily["strategy_eur"]) / weights.sum()),
              "strategy_solver": solver[0], "benchmark_solver": oracle[0], "benchmark_seconds_per_day": args.time_limit,
              "market_inputs_sha256": fingerprints, "train_end": baseline["train_end"],
              "calibration_end": baseline["calibration_end"], "training_resolution_rows": baseline.get("training_resolution_rows"),
              "day_ahead_inputs": baseline["published_history"], "battery": baseline["battery"], "costs": baseline["costs"],
              "auction_assumptions": spec["assumptions"], "risk_weight": spec["risk_weight"],
              "max_terminal_error_mwh": spec["max_terminal_error_mwh"]}
    atomic_write(args.output / "four_auction_daily.csv", daily.to_csv(index=False).encode("utf-8"))
    result = json.dumps(report, indent=2, allow_nan=False)
    atomic_write(args.output / "four_auction_benchmark.json", result.encode("utf-8"))
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "auction-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    parser.add_argument("--strategy-solver", choices=("gurobi", "highs"), default="highs")
    parser.add_argument("--time-limit", type=float, default=5.)
    args = parser.parse_args()
    if not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("Choose a positive benchmark time limit")
    run(args)


if __name__ == "__main__":
    main()
