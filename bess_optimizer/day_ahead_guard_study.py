"""Replay a guarded day-ahead schedule through the same five energy markets as its control."""

import argparse
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .auction_tree import DayAheadGuard, solve_auction_tree
from .day_ahead_lookahead import forecast_horizon
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_revenue_tax import verify_cash
from .ida1 import BASELINE, AuctionAssumptions, scheduled_dispatch
from .market import Market
from .market_inputs import read_market_inputs
from .omie import atomic_write
from .rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    if not metadata["calibration_end"] < args.start <= args.end <= metadata["test_end"] or args.start < metadata["test_start"]:
        raise ValueError("Choose dates in the archived evaluation window after calibration")
    tape_config, stack = metadata["rolling_continuous"], metadata["auction_stack"]
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != tape_config["archive_sha256"]:
            raise ValueError("Use the trade archive from the reference replay")
    settings = {**metadata, "test_start": args.start, "test_end": args.end}
    asset, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auctions = AuctionAssumptions(**stack["assumptions"])
    continuous = replace(auctions, fee_eur_mwh=tape_config["fee_eur_mwh"], opposing_volume_share=tape_config["volume_share"],
                         quote_buffer_eur_mwh=tape_config["quote_buffer_eur_mwh"])
    inputs, _ = read_market_inputs(args.auctions, args.esios, args.gas, expected=tape_config.get("market_inputs_sha256"))
    for frame in inputs[:2]:
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = inputs[1].set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    horizons, audit = forecast_horizon(inputs, imbalance, settings, asset, auctions)
    stages = {market: fit_auction(*inputs, market, imbalance, settings)[0] for market in AUCTIONS}
    history = recovery_history(imbalance, inputs[0])
    saved = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"], low_memory=False)
    saved = saved.loc[saved["date"].between(args.start, args.end)]
    original = saved.loc[saved["strategy"].eq(RECENT)].groupby("date")["net_eur"].sum()
    source = saved.loc[saved["strategy"].eq(BASELINE)].copy()
    source["delivery_utc"] = pd.to_datetime(source["delivery_utc"], utc=True, format="mixed")
    source = source.sort_values("delivery_utc")
    if not pd.DatetimeIndex(source["date"].unique()).equals(pd.date_range(args.start, args.end)):
        raise ValueError("The comparison requires all selected dates in the saved replay")
    solver = make_solver(args.solver)
    planner = make_solver(solver[0])
    planner[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.planning_seconds
    guard = DayAheadGuard(args.change_mwh, args.loss_eur, args.gain_eur)
    standalone_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + auctions.final_import_fee_eur_mwh)
    risk, tolerance = stack["risk_weight"], stack["max_terminal_error_mwh"]
    fields = ["delivery_utc", "duration_minutes", "price_eur_mwh", "imported_mwh", "exported_mwh"]
    daily = []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        for day, frame in source.groupby("date", sort=True):
            battery = battery_for_delivery(asset, frame)
            rows = frame[fields].join(imbalance, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            horizon = horizons[day]
            if (not timeline.equals(horizon.timeline) or not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
                    or not rows["duration_minutes"].eq(15).all()):
                raise ValueError(f"Market intervals do not agree on {day:%Y-%m-%d}")
            preceding = names.get(day - pd.Timedelta(days=1)) if tape_config.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=preceding)
            base = rows["exported_mwh"].to_numpy() - rows["imported_mwh"].to_numpy()
            hours = np.full(len(rows), .25)
            buy, sell = horizon.recovery_premiums
            plan = solve_auction_tree(base, horizon.auctions, battery, costs, auctions, planner, risk, tolerance,
                day_ahead_prices=horizon.prices, day_ahead_guard=guard,
                deficit_eur_soc=(horizon.late_price + buy + costs.marginal_import_eur_mwh) / battery.charge_efficiency,
                surplus_eur_soc=(horizon.late_price + sell + costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency)
            base_dispatch = scheduled_dispatch(base, hours, battery, solver)
            candidate = scheduled_dispatch(plan.schedule_mwh, hours, battery, solver)
            movement = float(np.abs(plan.schedule_mwh - base).sum())
            relative = (candidate.settle(horizon.prices, standalone_costs, hours=hours)
                        - base_dispatch.settle(horizon.prices, standalone_costs, hours=hours)).sum(axis=1)
            if (movement > guard.max_change_mwh + 1e-6 or relative.min() < -guard.max_standalone_loss_eur - 1e-5
                    or abs(candidate.soc_mwh[-1] - battery.target_soc_mwh) > 1e-6):
                raise RuntimeError(f"The schedule failed its independent guard check on {day:%Y-%m-%d}")
            premiums = recovery_premiums(history, day)
            profits = []
            for dispatch in (base_dispatch, candidate):
                positions = rows.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
                traded, _ = replay_day(positions, day, stages, tape, premiums, battery, costs, auctions, continuous,
                                       solver, risk, tolerance, RECENT, tape_config["slippage_eur_mwh"],
                                       quote_quantiles=tuple(stack.get("quote_quantiles", ())),
                                       quote_seconds=stack.get("quote_seconds", 5.))
                verify_cash(traded)
                assert_limits(traded, battery)
                profits.append(float(traded["net_eur"].sum()))
            if abs(profits[0] - original.at[day]) > .01:
                raise RuntimeError(f"The archived control profit could not be reproduced on {day:%Y-%m-%d}")
            daily.append({"date": day.date().isoformat(), "baseline_eur": profits[0], "candidate_eur": profits[1],
                          "difference_eur": profits[1] - profits[0], "changed_mwh": movement,
                          "worst_modeled_day_ahead_change_eur": float(relative.min()), "planning_status": plan.status})
            print(f"{day:%Y-%m-%d} {plan.status} / realized change EUR {profits[1] - profits[0]:.2f}", flush=True)
    ledger = pd.DataFrame(daily)
    profit = ledger[["baseline_eur", "candidate_eur"]]
    tail_mass = .10 * len(ledger)
    weights = np.clip(tail_mass - np.arange(len(ledger)), 0., 1.)
    report = {"first": args.start, "last": args.end, "days": len(ledger), "guard": asdict(guard),
              "planning_seconds_per_solve": args.planning_seconds, "forecast_history": audit,
              "strategy_eur": profit.sum().to_dict(), "worst_10pct_daily_eur": dict(zip(profit, weights @ np.sort(profit, axis=0) / tail_mass)),
              "changed_days": int(ledger["changed_mwh"].gt(1e-6).sum()), "solver": solver[0]}
    atomic_write(args.output / "daily.csv", ledger.to_csv(index=False).encode())
    atomic_write(args.output / "guard_study.json", json.dumps(report, indent=2, allow_nan=False).encode())
    print(json.dumps(report, indent=2))


def assert_limits(traded, battery):
    columns = {"imported_mwh": battery.import_mw / 4, "exported_mwh": battery.export_mw / 4, "soc_mwh": battery.usable_mwh}
    if (any(not traded[column].between(-1e-6, limit + 1e-6).all() for column, limit in columns.items())
            or abs(traded["soc_mwh"].iat[-1] - battery.target_soc_mwh) > 1e-6):
        raise RuntimeError("Replayed delivery broke the modeled battery limits or closing target")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name, default in {"replay": "runs/rolling_continuous_summer_frozen", "output": "runs/guarded_day_ahead_august_week",
                          "archive": "runs/_verification/five_market_summer_inputs/trades_2026_summer.zip",
                          "auctions": "data/fresh/day_ahead_study/omie_combined.csv", "esios": "data/fresh/day_ahead_study/esios_combined.csv",
                          "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(default))
    parser.add_argument("--start", default="2026-08-20")
    parser.add_argument("--end", default="2026-08-26")
    parser.add_argument("--change-mwh", type=float, default=4.)
    parser.add_argument("--loss-eur", type=float, default=25.)
    parser.add_argument("--gain-eur", type=float, default=10.)
    parser.add_argument("--planning-seconds", type=float, default=12.)
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    args = parser.parse_args()
    if args.output.resolve() == args.replay.resolve() or not 0 < args.planning_seconds < np.inf:
        parser.error("Use a distinct output folder and a finite positive planning budget")
    run(args)


if __name__ == "__main__":
    main()
