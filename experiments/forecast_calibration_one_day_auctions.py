"""Recover daily cash and runtime for the audited annual one-day auction baseline."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_prepare import PLAN, ROOT, require_local_execution
from experiments.forecast_calibration_study import load_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.lookahead_comparison import matched_sources
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay
from experiments.two_day_results import BLOCKS, ROOT as HISTORICAL


def run(start, end):
    settings, stages, _ = load_prepared()
    _, saved_da, joint, sources = matched_sources()
    published = {}
    for block in BLOCKS:
        root = HISTORICAL / "one_day" / block
        if json.loads(root.with_suffix(".json").read_text(encoding="utf-8")) != sources:
            raise ValueError("The published one-day result uses a different comparison contract")
        path = root.with_suffix(".csv")
        published[str(path)] = fingerprint(path)
    known = pd.concat([pd.read_csv(path) for path in published]).set_index("date").one_day_auctions_eur
    afrr = joint.loc[~joint.export_first].set_index("date").afrr_available
    plan = pd.read_csv(ROOT / "prepared" / "da_current_annual.csv", usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    for frame in (plan, saved_da):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    ledger = saved_da.merge(plan, on="delivery_utc", validate="one_to_one")
    ledger = ledger.loc[ledger.date.between(start, end)].sort_values("delivery_utc")
    days = pd.date_range(start, end)
    if not pd.DatetimeIndex(pd.to_datetime(ledger.date.unique())).equals(days):
        raise ValueError("The one-day auction baseline is missing dates")
    output = ROOT / "one_day_annual" / f"{start}_to_{end}"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"dates": [start, end], "sources": sources, "published": published,
                "code_sha256": fingerprint(Path(__file__)), "prepared_audit_sha256": fingerprint(ROOT / "prepared" / "audit.json")}
    path = output / "daily.csv"
    if path.exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != manifest:
            raise ValueError("The one-day auction checkpoint requires the original inputs and policy")
        records = pd.read_csv(path).to_dict("records")
    else:
        records = []
    completed = {row["date"] for row in records}
    write_json(output / "manifest.json", manifest)
    battery = Battery(**settings["battery"])
    costs = TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    study = BudgetStudy(stages["current"], costs, auction, make_solver("gurobi"), settings, 2.)
    for date, rows in ledger.groupby("date", sort=True):
        if date in completed:
            continue
        tick = perf_counter()
        rows = rows.reset_index(drop=True)
        timeline = pd.DatetimeIndex(rows.delivery_utc)
        recovery = len(timeline) - RECOVERY_QUARTERS if afrr[date] else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
        day = pd.Timestamp(date)
        actual = study.replay(day, rows, battery, recovery_start=recovery)
        verify_auction_replay(study, day, rows, actual, battery, recovery)
        if abs(actual.net_eur.sum() - known[date]) > .02:
            raise RuntimeError(f"{date} did not reproduce the annual one-day auction baseline")
        records.append(metrics(day, 2., "auctions", actual, battery, perf_counter() - tick, variant="one_day",
                               export_first=False, published_control_eur=float(known[date])))
        completed.add(date)
        atomic_write(path, pd.DataFrame(records).to_csv(index=False).encode())
        if len(completed) == 1 or len(completed) % 25 == 0 or len(completed) == len(days):
            print(f"Verified {len(completed)}/{len(days)} one-day auction dates through {date}", flush=True)
    write_json(output / "report.json", {"dates": [start, end], "days": len(days), "variant": "one_day"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    first, last = json.loads(PLAN.read_text(encoding="utf-8"))["annual_dates"]
    parser.add_argument("--start", default=first)
    parser.add_argument("--end", default=last)
    args = parser.parse_args()
    if not first <= args.start <= args.end <= last:
        parser.error("Choose ordered dates inside the registered annual window")
    require_local_execution()
    run(args.start, args.end)


if __name__ == "__main__":
    main()
