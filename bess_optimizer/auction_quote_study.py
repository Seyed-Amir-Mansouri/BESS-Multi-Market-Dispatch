"""Compare fixed and optimized auction quotes on a common day-ahead position."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_curves import executable_volume_caps
from .auction_stack import AUCTIONS, fit_auction
from .dispatch import Battery, TradingCosts, make_solver
from .five_market_benchmark import TradingBatch, auction_opportunities, solve_benchmark
from .ida1 import ADAPTIVE_QUOTE_QUANTILES, BASELINE, AuctionAssumptions
from .market import continuous_gate
from .omie import atomic_write
from .rolling_continuous import replay_day


def auction_batches(day, timeline, stages, battery, assumptions):
    for market in AUCTIONS:
        stage = stages[market][day]
        orders = auction_opportunities(stage, timeline, battery, assumptions, quote_quantiles=ADAPTIVE_QUOTE_QUANTILES)
        if orders:
            rows = stage[0]
            known = rows["ida_published_at"]
            yield TradingBatch(rows["gate"].iat[0], orders, market.value, known.max() if known.notna().all() else pd.NaT)


def report_results(daily):
    names = ["fixed_eur", "adaptive_eur", "hindsight_feasible_eur", "hindsight_upper_eur"]
    totals = {key: float(total) for key, total in daily[names].sum().items()}
    weights = np.clip(len(daily) * .10 - np.arange(len(daily)), 0., 1.)
    downside = {key: float(weights @ np.sort(daily[key]) / weights.sum()) for key in names}
    return {"days": len(daily), "first": daily["date"].min(), "last": daily["date"].max(), "totals": totals,
            "worst_10pct_daily_eur": downside,
            "adaptive_gain_eur": totals["adaptive_eur"] - totals["fixed_eur"],
            "adaptive_wins": int(daily["adaptive_eur"].gt(daily["fixed_eur"] + .005).sum()),
            "fixed_gap_upper_fraction": 1 - totals["fixed_eur"] / totals["hindsight_upper_eur"]
            if totals["hindsight_upper_eur"] > 0 else None,
            "adaptive_gap_upper_fraction": 1 - totals["adaptive_eur"] / totals["hindsight_upper_eur"]
            if totals["hindsight_upper_eur"] > 0 else None}


def run(args):
    run_file = args.baseline / "run.json"
    if run_file.exists():
        source = json.loads(run_file.read_text(encoding="utf-8"))
        spec = source["auction_stack"]
    else:
        source = json.loads((args.baseline / "stack_study.json").read_text(encoding="utf-8"))
        spec = {**source, "assumptions": source["auction_assumptions"]}
    tolerance = spec["max_terminal_error_mwh"]
    if tolerance is None:
        raise ValueError("Use a baseline with an explicit terminal charge tolerance")
    first, last = args.start or source["test_start"], args.end or source["test_end"]
    if not source["test_start"] <= first <= last <= source["test_end"]:
        raise ValueError("Select dates within the recorded day-ahead baseline")
    cfg = {**source, "test_start": first, "test_end": last}
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(auctions, esios, gas, market, archive, cfg)[0] for market in AUCTIONS}
    battery, costs = Battery(**source["battery"]), TradingCosts(**source["costs"])
    assumptions = AuctionAssumptions(**spec["assumptions"])
    band = None
    if args.curve_data is not None:
        stages, band = executable_volume_caps(stages, args.curve_data, assumptions.opposing_volume_share)
    solver = make_solver(args.solver)
    oracle = make_solver(solver[0])
    oracle[1].options["TimeLimit" if oracle[0] == "gurobi" else "time_limit"] = args.hindsight_seconds
    baseline = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    baseline["delivery_utc"] = pd.to_datetime(baseline["delivery_utc"], utc=True, format="mixed")
    fields = ["date", "delivery_utc", "duration_minutes", "price_eur_mwh", "imported_mwh", "exported_mwh"]
    selected = (baseline["strategy"].eq(BASELINE) if run_file.exists()
                else baseline["strategy"].eq(source["selection"]) & baseline["stage"].eq(BASELINE))
    baseline = baseline.loc[selected & baseline["date"].between(first, last), fields]
    if not baseline["duration_minutes"].eq(15).all() or not pd.DatetimeIndex(sorted(baseline["date"].unique())).equals(pd.date_range(first, last)):
        raise ValueError("The baseline must have quarter-hour results throughout the comparison window")

    records, bids = [], []
    states = Counter()
    for day, group in baseline.sort_values("delivery_utc").groupby("date", sort=True):
        rows = group.join(archive, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        recovery_start = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
        day_args = (rows, day, stages, {}, np.zeros(2), battery, costs, assumptions, assumptions, solver,
                    spec["risk_weight"], tolerance, None, 0.)
        fixed, _ = replay_day(*day_args)
        adaptive, _ = replay_day(*day_args, quote_quantiles=ADAPTIVE_QUOTE_QUANTILES, quote_seconds=args.quote_seconds)
        batches = tuple(auction_batches(day, timeline, stages, battery, assumptions))
        original = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
        up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
        if not np.isfinite([up[recovery_start:], down[recovery_start:]]).all():
            raise ValueError(f"Missing imbalance prices in the charge recovery window on {day:%Y-%m-%d}")
        bound = solve_benchmark(rows["price_eur_mwh"].to_numpy(), up, down, batches, recovery_start, tolerance, battery, costs,
                                assumptions.final_import_fee_eur_mwh, oracle, fixed_day_ahead=original, fractional_lots=True)
        base_profit, new_profit = float(fixed["net_eur"].sum()), float(adaptive["net_eur"].sum())
        floor = max(profit for profit in (base_profit, new_profit, bound.feasible_eur) if profit is not None)
        if floor > bound.upper_eur + .02:
            raise RuntimeError(f"The auction hindsight benchmark excludes a replayed strategy on {day:%Y-%m-%d}")
        record = {"date": day.date().isoformat(), "fixed_eur": base_profit, "adaptive_eur": new_profit,
                  "hindsight_upper_eur": max(floor, bound.upper_eur), "hindsight_feasible_eur": floor}
        for market in AUCTIONS:
            prefix = market.value.lower()
            status = adaptive[f"{prefix}_quote_solver_status"].iat[0]
            record[f"{prefix}_quote_solver_status"] = status
            states[status] += 1
            for name, policy in (("fixed", fixed), ("adaptive", adaptive)):
                record[f"{name}_{prefix}_filled_mwh"] = float(policy[f"{prefix}_filled_mwh"].abs().sum())
                cols = ["delivery_utc", f"{prefix}_bid_mw", f"{prefix}_limit_eur_mwh", f"{prefix}_filled_mwh"]
                offered = policy.loc[policy[f"{prefix}_bid_mw"].ne(0), cols]
                bids.append(offered.set_axis(["delivery_utc", "offered_mw", "limit_eur_mwh", "filled_mwh"], axis=1)
                            .assign(market=market.value, gate_utc=stages[market][day][0]["gate"].iat[0], policy=name))
        records.append(record)
        print(f"{day:%Y-%m-%d} fixed €{base_profit:.2f} adaptive €{new_profit:.2f} ceiling €{bound.upper_eur:.2f}", flush=True)
    daily = pd.DataFrame(records)
    report = {**report_results(daily), "quote_quantiles": ADAPTIVE_QUOTE_QUANTILES,
              "solver": solver[0], "quote_solver_status": dict(states), "quote_seconds": args.quote_seconds,
              "hindsight_seconds": args.hindsight_seconds,
              "curve_band_eur_mwh": band, "terminal_tolerance_mwh": tolerance}
    atomic_write(args.output / "auction_quote_daily.csv", daily.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "auction_quote_orders.csv", pd.concat(bids).to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "auction_quote_study.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in {"baseline": "runs/auction_stack_development_inventory_cap", "output": "runs/auction_quote_study_august",
                      "auctions": "data/fresh/day_ahead_study/omie_combined.csv", "esios": "data/fresh/day_ahead_study/esios_combined.csv",
                      "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--curve-data", type=Path)
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--hindsight-seconds", type=int, default=8)
    parser.add_argument("--quote-seconds", type=float, default=5.)
    args = parser.parse_args()
    if (args.hindsight_seconds <= 0 or not np.isfinite(args.quote_seconds) or args.quote_seconds <= 0
            or args.output.resolve() == args.baseline.resolve()):
        parser.error("Provide positive time limits and a separate output folder")
    run(args)


if __name__ == "__main__":
    main()
