"""Validate newly available delivery days and rerun the frozen auction comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import auction_quote_study, coordination_study, day_ahead_study, stack_study
from .forecast import FUNDAMENTALS
from .market import Market
from .omie import atomic_write

DATE_SETTINGS = ("train_end", "calibration_end", "test_start", "development_end", "comparison_end")


def readiness(auctions, fundamentals, first, last):
    auctions = auctions.assign(delivery_utc=pd.to_datetime(auctions["delivery_utc"], utc=True, format="mixed"))
    auctions = auctions.set_index(["market", "delivery_utc"])
    fundamentals = fundamentals.assign(delivery_utc=pd.to_datetime(fundamentals["delivery_utc"], utc=True, format="mixed"))
    fundamentals = fundamentals.set_index("delivery_utc")
    if not auctions.index.is_unique or not fundamentals.index.is_unique:
        raise ValueError("Replay input archives contain duplicate delivery intervals")
    records = []
    for date in pd.date_range(first, last):
        day = date.date()
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        missing = []
        prices = fundamentals.reindex(timeline)[["imbalance_up", "imbalance_down"]]
        if not np.isfinite(prices.to_numpy()).all():
            missing.append("Imbalance prices")
        weather = fundamentals.reindex(timeline.floor("h").unique())[FUNDAMENTALS]
        if not np.isfinite(weather.to_numpy()).all():
            missing.append("Operator forecasts")
        for market in Market:
            periods = Market.eligible_periods(market, day).values()
            keys = pd.MultiIndex.from_product(([market], pd.DatetimeIndex(periods)))
            rows = auctions.reindex(keys)
            statuses = ("cleared",) if market == Market.DAY_AHEAD else ("cleared", "cancelled")
            cleared = rows["status"].eq("cleared")
            fields = ["price_eur_mwh"] if market == Market.DAY_AHEAD else ["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]
            if not rows["status"].isin(statuses).all() or not np.isfinite(rows.loc[cleared, fields].to_numpy()).all():
                missing.append(f"{market} outcomes")
        records.append({"date": day.isoformat(), "intervals": len(timeline), "ready": not missing, "missing": missing})
    return records


def run(args):
    previous = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    if not previous["comparison_end"] < args.start <= args.end:
        raise ValueError("Start after the prior comparison window and provide an ordered date range")
    coverage = readiness(pd.read_csv(args.auctions), pd.read_csv(args.esios), args.start, args.end)
    days = []
    for entry in coverage:
        if not entry["ready"]:
            break
        days.append(entry["date"])
    status = {"start": args.start, "end": args.end, "coverage": coverage, "replay_ready_through": days[-1] if days else None,
              "test_executed": False}
    status_file = args.output / "readiness.json"
    atomic_write(status_file, json.dumps(status, indent=2).encode("utf-8"))
    for entry in coverage:
        print(entry["date"], "Ready" if entry["ready"] else ", ".join(entry["missing"]), flush=True)
    if args.check_only or not days:
        return

    output = args.output / f"{args.start}_{days[-1]}"
    paths = {key: getattr(args, key) for key in ("auctions", "esios", "gas", "solver")}
    day_ahead_study.run(argparse.Namespace(**paths, **{key: previous[key] for key in DATE_SETTINGS},
                                          test_end=days[-1], output=output / "day_ahead", check_ida1=False), asset=previous)
    updated = json.loads((output / "day_ahead" / "study.json").read_text(encoding="utf-8"))
    if updated["selection"] != previous["selection"]:
        raise ValueError("Refreshed older data changed the selected forecast. Review the archive before comparing new days.")
    stack_study.run(argparse.Namespace(**paths, study=output / "day_ahead", output=output / "stack",
                                      test_start=args.start, test_end=days[-1]))
    auction_quote_study.run(argparse.Namespace(**paths, baseline=output / "stack", output=output / "auction_quotes",
                                                start=None, end=None, curve_data=None, quote_seconds=5.,
                                                hindsight_seconds=8))
    coordination_study.run(argparse.Namespace(**paths, stack=output / "stack", output=output / "inventory",
                                             start=None, end=None, test="inventory", terminal_error=4.0,
                                             volume_share=None))
    coordination_study.run(argparse.Namespace(**paths, stack=output / "stack", output=output / "tree",
                                             start=None, end=None, test="tree", terminal_error=2.0,
                                             volume_share=None))
    coordination_study.run(argparse.Namespace(**paths, stack=output / "stack", output=output / "day_ahead_tree",
                                             start=None, end=None, test="day-ahead-tree", planning_seconds=12.0,
                                             terminal_error=2.0, volume_share=None))
    coordination_study.run(argparse.Namespace(**paths, stack=output / "stack", output=output / "calibration",
                                             start=None, end=None, test="calibration", terminal_error=2.0,
                                             volume_share=None))
    status.update(test_executed=True, comparison=str(output / "inventory" / "coordination.json"),
                  joint_auction_bid_sizing=str(output / "tree" / "coordination.json"),
                  day_ahead_with_intraday_planning=str(output / "day_ahead_tree" / "coordination.json"),
                  auction_quotes=str(output / "auction_quotes" / "auction_quote_study.json"),
                  auction_calibration=str(output / "calibration" / "coordination.json"))
    atomic_write(status_file, json.dumps(status, indent=2).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"study": "runs/day_ahead_study", "output": "runs/fresh_validation",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv",
             "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, path in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--end", required=True, metavar="YYYY-MM-DD")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    for key in ("start", "end"):
        value = getattr(args, key)
        if pd.Timestamp(value).date().isoformat() != value:
            parser.error(f"Use YYYY-MM-DD for {key}")
    run(args)


if __name__ == "__main__":
    main()
