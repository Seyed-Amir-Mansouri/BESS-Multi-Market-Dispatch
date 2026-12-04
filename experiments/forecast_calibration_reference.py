"""Rebuild a linked foresight reference across the registered quote choices."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import TradingBatch, auction_opportunities, available_batches
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.overnight_hindsight import DeliveryDay, compare
from bess_optimizer.rolling_continuous import archive_days, read_tape
from experiments.annual_market_availability import ROOT as HISTORICAL, reserve_inputs
from experiments.forecast_calibration_prepare import PLAN, ROOT, require_local_execution
from experiments.forecast_calibration_report import collect
from experiments.forecast_calibration_study import load_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.two_day_results import BLOCKS, ROOT as CONTROL_ROOT


def common_batches(day, timeline, stages, tape, anchor, asset, auction, continuous):
    current = stages["current"]
    baseline = tuple(available_batches(day, timeline, current, tape, anchor, asset, auction, continuous, 2. if tape else 0.))
    batches = [batch for batch in baseline if batch.market not in (Market.IDA2.value, Market.IDA3.value)]
    for market in (Market.IDA2, Market.IDA3):
        stage = stages["recent"][market][day]
        rows = stage[0]
        old = next((batch for batch in baseline if batch.market == market.value), None)
        opportunities = {order.period: order for order in old.orders} if old else {}
        if not rows[["gate", "ida_published_at"]].equals(current[market][day][0][["gate", "ida_published_at"]]):
            raise ValueError(f"{day.date()} {market.value} changed publication timing")
        for order in auction_opportunities(stage, timeline, asset, auction):
            fixed = opportunities.get(order.period)
            if fixed is not None:
                if (order.buy_cost, order.sell_credit, order.fee_eur_mwh) != (fixed.buy_cost, fixed.sell_credit, fixed.fee_eur_mwh):
                    raise ValueError("Matched auction opportunities must settle at the same clearing price and fee")
                order = replace(order, buy_mwh=max(fixed.buy_mwh, order.buy_mwh), sell_mwh=max(fixed.sell_mwh, order.sell_mwh))
            opportunities[order.period] = order
        if opportunities:
            issued = rows.ida_published_at
            published = issued.max() if issued.notna().all() else pd.NaT
            batches.append(TradingBatch(rows.gate.iat[0], tuple(opportunities[index] for index in sorted(opportunities)),
                                        market.value, published))
    return tuple(sorted(batches, key=lambda batch: batch.time))


def reference_days(mode, export_first, control, settings, stages):
    joint = mode == "all_markets"
    period = "summer" if joint else "annual"
    source = ROOT / "prepared" / f"da_current_{period}.csv"
    ledger = pd.read_csv(source, parse_dates=["date"])
    ledger["delivery_utc"] = pd.to_datetime(ledger.delivery_utc, utc=True, format="mixed")
    ledger = ledger.loc[ledger.date.isin(pd.to_datetime(control.index))]
    battery = Battery(**settings["battery"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    pilot = clearings = None
    afrr_dates = pd.to_datetime(control.loc[control.afrr_available].index) if joint else []
    if len(afrr_dates):
        quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
        quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
        pilot, _, clearings = reserve_inputs(afrr_dates, quotes.set_index("delivery_utc"))
    if not joint:
        # Annual auction days retain the control's shorter physical recovery window when reserve data were eligible.
        saved = pd.concat([pd.read_csv(CONTROL_ROOT / block / "daily.csv") for block in BLOCKS])
        afrr_dates = pd.to_datetime(saved.loc[saved["mode"].eq("auctions") & saved.afrr_available, "date"])
    reserve_calendar = set(afrr_dates)
    days = []
    with ZipFile(HISTORICAL / "continuous.zip") if joint else nullcontext() as book:
        sessions = archive_days(book) if joint else {}
        for day, plan in ledger.groupby("date", sort=True):
            plan = plan.reset_index(drop=True)
            observed = control.loc[day.date().isoformat()]
            asset = battery_for_delivery(battery, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            tape, reserve = {}, None
            if joint and observed.continuous_available:
                tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
            recovery = (len(timeline) - RECOVERY_QUARTERS if day in reserve_calendar else
                        timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            if joint and day in reserve_calendar:
                books = dict(tuple(pilot.curves[day].groupby(["delivery_utc", "direction"])))
                menu = capacity_menus(timeline, books, clearings[day].set_index(["delivery_utc", "direction"]),
                                      np.zeros((len(plan), 2)), (asset.export_mw, asset.import_mw), recovery)
                reserve = JointReserve(pd.Timestamp(afrr_capacity_times(day.date())[0]), menu,
                                       *pilot.profiles[day.date().isoformat()], pilot.energy_limits, export_first, False, 2.)
            prices = plan.price_eur_mwh.to_numpy()
            batches = common_batches(day, timeline, stages, tape, prices, asset, auction, continuous)
            days.append(DeliveryDay(day, prices, plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(), batches,
                                    recovery, asset.initial_soc_mwh, asset.target_soc_mwh, observed.net_eur, joint_reserve=reserve))
    if [day.date.date().isoformat() for day in days] != control.index.tolist():
        raise ValueError("The prepared dispatch and replay must span the same ordered dates")
    return days, battery, auction.final_import_fee_eur_mwh


def run(args):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    dates = plan["joint_validation_dates" if args.mode == "all_markets" else "annual_dates"]
    settings, stages, _ = load_prepared()
    references = [CONTROL_ROOT / block / "daily.csv" for block in BLOCKS]
    published = pd.concat([pd.read_csv(path) for path in references], ignore_index=True)
    control = published.loc[published["mode"].eq(args.mode) & published.export_first.eq(args.export_first)
                            & published.date.between(*dates)].rename(columns={"strategy_eur": "net_eur"}).set_index("date").sort_index()
    if not pd.DatetimeIndex(pd.to_datetime(control.index)).equals(pd.date_range(*dates)):
        raise ValueError("The published control is missing matched dates")
    if not args.prepare:
        replay = collect(args.mode, *dates)
        paired = replay.loc[replay.export_first.eq(args.export_first)]
        reproduced = paired.loc[paired.variant.eq("current")].set_index("date").sort_index()
        if not np.allclose(reproduced.net_eur, control.net_eur, atol=.02, rtol=0):
            raise ValueError("The replay does not reproduce the reference's published control")
    output = ROOT / "reference" / f"{args.mode}_{args.export_first}"
    output.mkdir(parents=True, exist_ok=True)
    contract = {"mode": args.mode, "export_first": args.export_first, "dates": dates, "seconds": args.seconds,
                "block_days": args.block_days, "published_control": {str(path): fingerprint(path) for path in references},
                "code_sha256": fingerprint(Path(__file__)),
                "prepared_manifest_sha256": fingerprint(ROOT / "prepared" / "manifest.json"),
                "prepared_audit_sha256": fingerprint(ROOT / "prepared" / "audit.json")}
    manifest = output / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text(encoding="utf-8")) != contract:
        raise ValueError("Use the original inputs and solver settings to resume linked reference blocks")
    write_json(manifest, contract)
    days, battery, fee = reference_days(args.mode, args.export_first, control, settings, stages)
    solver = make_solver("gurobi")
    solver[1].options["TimeLimit"] = args.seconds
    costs = TradingCosts(**settings["costs"])
    report = compare(days, args.block_days, (0., battery.usable_mwh), battery, costs, fee, 2., solver,
                     checkpoint=output / "blocks.csv")
    if args.prepare:
        print(f"Prepared {len(report)} verified hindsight blocks through {dates[1]}", flush=True)
        return
    nets = paired.groupby("variant").net_eur.sum()
    lower = max(report.hindsight_feasible_eur.sum(), nets.max())
    upper = report.priced_upper_eur.sum()
    if upper < lower - .02:
        raise RuntimeError("The rebuilt linked reference excludes a verified strategy")
    write_json(output / "report.json", {"dates": dates, "opening_mwh": days[0].opening_mwh,
               "closing_mwh": days[-1].closing_mwh, "days": len(days), "hindsight_feasible_eur": float(lower),
               "hindsight_upper_eur": float(max(lower, upper)), "quote_scope": "Union of the registered calibration variants",
               "replays": {str(path): fingerprint(path) for path in sorted((ROOT / args.mode).glob("*/daily.csv"))}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), required=True)
    parser.add_argument("--export-first", action="store_true")
    parser.add_argument("--prepare", action="store_true", help="Solve reference blocks while the strategy replay runs")
    parser.add_argument("--block-days", type=int, default=7)
    parser.add_argument("--seconds", type=float, default=8.)
    args = parser.parse_args()
    if (args.mode == "auctions" and args.export_first) or args.block_days < 1 or not np.isfinite(args.seconds) or args.seconds <= 0.:
        parser.error("Choose a positive solve budget and use activation order only with combined markets")
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
