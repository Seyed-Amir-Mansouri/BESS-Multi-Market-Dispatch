"""Measure how much of the auction profit gap comes from forecasts and coordination."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, auction_oracle, fit_auction, replay_auction_day
from .dispatch import Battery, TradingCosts, make_solver
from .ida1 import AuctionAssumptions, BASELINE as DAY_AHEAD_STAGE
from .omie import atomic_write

CURRENT = "Current trading policy"
PRICE_CASES = {f"Know {market} prices": (market,) for market in AUCTIONS}
PRICE_CASES["Know all intraday prices"] = AUCTIONS
FIXED = "Plan intraday together, same day-ahead schedule"
COORDINATED = "Plan all auctions together, with battery limits"
IDEAL = "Original perfect foresight"


def known_price_stage(stage):
    rows, estimates, economics = stage
    if economics is None:
        return stage
    volume, premium, paths = economics
    cleared = rows["ida_status"].eq("cleared").to_numpy()
    truth = rows["ida_price"].to_numpy()
    return (rows, np.where(cleared[:, None], truth[:, None], estimates),
            (volume, premium, np.where(cleared, truth, paths)))


def sum_replay(rows, stages, day, battery, costs, assumptions, solver, metadata):
    *_, result = replay_auction_day(rows, stages, day, battery, costs, assumptions, solver,
                                    metadata["risk_weight"], metadata["max_terminal_error_mwh"])
    return float(result["net_eur"].sum())


def run(args):
    metadata = json.loads((args.stack / "stack_study.json").read_text(encoding="utf-8"))
    first = args.start or metadata["test_start"]
    last = args.end or metadata["test_end"]
    if not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Choose a date window inside the source auction comparison")
    settings = {key: metadata[key] for key in ("train_end", "calibration_end", "scenarios")}
    settings.update(test_start=first, test_end=last)
    auction_data, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auction_data, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    data = pd.read_csv(args.stack / "dispatch.csv", parse_dates=["date"])
    mask = data["strategy"].eq(metadata["selection"]) & data["stage"].eq(DAY_AHEAD_STAGE)
    rows = data.loc[mask & data["date"].between(first, last)].copy()
    rows["delivery_utc"] = pd.to_datetime(rows["delivery_utc"], utc=True, format="mixed")
    # Use the source replay's settlement inputs, including any corrections it archived.
    rows = rows.sort_values("delivery_utc")
    original = pd.read_csv(args.stack / "benchmark.csv", parse_dates=["date"]).set_index("date")
    battery = Battery(**metadata.get("battery", {}))
    costs = TradingCosts(**metadata.get("costs", {}))
    assumptions = AuctionAssumptions(**metadata.get("auction_assumptions", {}))
    solver = make_solver(args.solver)
    stages = {market: fit_auction(auction_data, esios, gas, market, archive, settings)[0] for market in AUCTIONS}

    diagnostics = []
    dates = pd.date_range(first, last)
    if not pd.DatetimeIndex(rows["date"].drop_duplicates()).equals(dates):
        raise ValueError("The source replay does not cover every requested date")
    for day, group in rows.groupby("date", sort=True):
        group = group.reset_index(drop=True)
        # Previous replay outputs include settlement columns that would collide with replay outputs.
        available = group[["delivery_utc", "duration_minutes", "price_eur_mwh", "imported_mwh", "exported_mwh",
                           "imbalance_up", "imbalance_down"]]
        one_day = {market: {day: stages[market][day]} for market in AUCTIONS}
        prices = available["price_eur_mwh"].to_numpy()
        timeline = pd.DatetimeIndex(available["delivery_utc"])
        initial = (available["exported_mwh"] - available["imported_mwh"]).to_numpy()
        values = {CURRENT: sum_replay(available, one_day, day, battery, costs, assumptions, solver, metadata)}
        for label, known in PRICE_CASES.items():
            adapted = {market: {day: known_price_stage(one_day[market][day])} if market in known else one_day[market]
                       for market in AUCTIONS}
            values[label] = sum_replay(available, adapted, day, battery, costs, assumptions, solver, metadata)
        shared = (prices, timeline, one_day, day, battery, costs, assumptions, solver)
        tolerance = metadata["max_terminal_error_mwh"]
        values[FIXED] = auction_oracle(*shared, inventory_tolerance=tolerance, fixed_day_ahead=initial)
        values[COORDINATED] = auction_oracle(*shared, inventory_tolerance=tolerance)
        values[IDEAL] = float(original.at[day, "all_auctions_eur"])
        if not values[FIXED] - 1e-4 <= values[COORDINATED] <= values[IDEAL] + 1e-4:
            raise ValueError(f"Hindsight benchmarks are out of order for {day:%Y-%m-%d}")
        diagnostics.append({"date": day, **values})
        print(f"Scored {day:%Y-%m-%d} ({len(diagnostics)}/{len(dates)})", flush=True)

    ledger = pd.DataFrame(diagnostics).set_index("date")
    amounts = ledger.sum()
    summary = pd.DataFrame({"profit_eur": amounts, "change_eur": amounts - amounts[CURRENT]})
    report = {**settings, "days": len(dates), "solver": solver[0], "day_ahead_strategy": metadata["selection"],
              "inventory_tolerance_mwh": metadata["max_terminal_error_mwh"], "summary": summary.to_dict(orient="index")}
    atomic_write(args.output / "daily.csv", ledger.to_csv().encode("utf-8"))
    atomic_write(args.output / "gap.json", json.dumps(report, indent=2).encode("utf-8"))
    print(summary.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"stack": "runs/day_ahead_stack_november", "output": "runs/auction_gap_november",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv",
             "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, value in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(value))
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    if args.stack.resolve() == args.output.resolve():
        parser.error("Use separate input and output folders")
    run(args)


if __name__ == "__main__":
    main()
