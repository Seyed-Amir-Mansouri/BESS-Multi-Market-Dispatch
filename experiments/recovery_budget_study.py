"""Replay larger late-stage recovery budgets against the fixed two-day control."""

import argparse
import json
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import AUCTIONS, auction_order, clear_auction_at_gate
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import battery_for_delivery
from bess_optimizer.five_market_benchmark import available_batches, check_continuous_fills, replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market import Market, continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import charge_change
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from experiments.annual_market_availability import ROOT as HISTORICAL, AnnualStudy
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.two_day_results import BASELINE, BLOCKS, ROOT, input_manifest, study_inputs


BUDGETS = (2., 4., 6.)
PLAN = Path("docs/recovery-budget-plan.json")


def verify_independent_fills(position, offered, battery, recovery, tolerance):
    """Monotone envelopes cover every subset of independently filled orders."""
    lower = position + np.minimum(offered, 0) / 4
    upper = position + np.maximum(offered, 0) / 4
    low_soc = battery.initial_soc_mwh + np.cumsum(charge_change(upper, battery))
    high_soc = battery.initial_soc_mwh + np.cumsum(charge_change(lower, battery))
    eps = 1e-6
    if (lower.min() < -battery.import_mw / 4 - eps or upper.max() > battery.export_mw / 4 + eps
            or low_soc.min() < -eps or high_soc.max() > battery.usable_mwh + eps
            or low_soc[-1] < battery.target_soc_mwh - tolerance - eps
            or high_soc[-1] > battery.target_soc_mwh + tolerance + eps):
        raise RuntimeError("An independently filled order exceeds its power, SOC or recovery budget")
    hours = (len(position) - recovery) / 4
    if recovery and (low_soc[recovery - 1] < battery.target_soc_mwh - hours * battery.import_mw * battery.charge_efficiency - eps
                     or high_soc[recovery - 1] > battery.target_soc_mwh + hours * battery.export_mw / battery.discharge_efficiency + eps):
        raise RuntimeError("Independent fills cannot reach the closing charge within the recovery window")


def verify_auction_replay(study, day, plan, actual, battery, recovery):
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    if not timeline.equals(pd.DatetimeIndex(actual.delivery_utc)):
        raise RuntimeError("The replay changed delivery intervals")
    position = (plan.exported_mwh - plan.imported_mwh).to_numpy(copy=True)
    issue = None
    for market in AUCTIONS:
        rows, estimates, inputs = study.stages[market][day]
        locations = timeline.get_indexer(rows.index)
        if (locations < 0).any():
            raise RuntimeError("Auction delivery periods do not align")
        offered = actual[f"{market.lower()}_bid_mw"].to_numpy()
        limits = actual[f"{market.lower()}_limit_eur_mwh"].to_numpy()
        active = np.abs(offered) > 1e-8
        if (not np.isfinite(offered).all() or not np.array_equal(active, np.isfinite(limits))
                or not np.allclose(offered * 10, np.round(offered * 10), atol=1e-6, rtol=0)
                or not set(np.flatnonzero(active)).issubset(locations)):
            raise RuntimeError("Invalid auction price, lot size or delivery eligibility")
        if active.any():
            if inputs is None or (issue is not None and (pd.isna(issue) or issue >= rows.gate.iat[0])):
                raise RuntimeError("The order used an unconfirmed earlier market position")
            depth = np.where(offered[locations] < 0, inputs[0][:, 0], inputs[0][:, 1])
            caps = np.floor(depth * study.auction.opposing_volume_share * 10 + 1e-7) / 10
            if (np.abs(offered[locations]) > caps + 1e-6).any():
                raise RuntimeError("The order exceeds forecast liquidity")
            buy_limit, sell_limit = auction_quote_limits(estimates, study.auction)
            expected = np.where(offered[locations] < 0, buy_limit, sell_limit)
            if not np.allclose(limits[locations][active[locations]], expected[active[locations]], atol=1e-6, rtol=0):
                raise RuntimeError("The recovery budget changed an auction quote")
            tolerance = 2. if market == Market.IDA1 else study.budget
            window = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))) if market == Market.IDA1 else recovery
            verify_independent_fills(position, offered, battery, window, tolerance)
        fills, _, cash, fees, tax, issue = clear_auction_at_gate(rows, locations, offered, limits, market,
                                                               study.costs, study.auction, issue)
        for field, values in (("filled_mwh", fills), ("trade_eur", cash), ("fee_eur", fees), ("revenue_tax_eur", tax)):
            if not np.allclose(actual[f"{market.lower()}_{field}"], values, atol=1e-6, rtol=0):
                raise RuntimeError("Recorded auction execution does not reconcile")
        position += fills
    if not np.allclose(position, actual.scheduled_mwh, atol=1e-6, rtol=0):
        raise RuntimeError("Auction positions do not reconcile")
    verify_cash(actual)
    verify_physical(actual, battery, recovery)


def verify_physical(actual, battery, recovery):
    net = (actual.exported_mwh - actual.imported_mwh).to_numpy()
    soc = battery.initial_soc_mwh + np.cumsum(charge_change(net, battery))
    if (not np.allclose(soc, actual.soc_mwh, atol=1e-6, rtol=0)
            or abs(soc[-1] - battery.target_soc_mwh) > 1e-6
            or min(actual.imported_mwh.min(), actual.exported_mwh.min(), soc.min()) < -1e-6
            or actual.imported_mwh.max() > battery.import_mw / 4 + 1e-6
            or actual.exported_mwh.max() > battery.export_mw / 4 + 1e-6
            or soc.max() > battery.usable_mwh + 1e-6
            or np.minimum(actual.imported_mwh, actual.exported_mwh).max() > 1e-6
            or not np.allclose(net - actual.scheduled_mwh, actual.deviation_mwh, atol=1e-6, rtol=0)
            or actual.deviation_mwh.iloc[:recovery].abs().gt(1e-6).any()):
        raise RuntimeError("Physical delivery or closing charge failed verification")


def verify_continuous_orders(day, plan, actual, orders, battery, recovery, budget):
    """Rebuild each energy position before checking independent continuous fills."""
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    position = (plan.exported_mwh - plan.imported_mwh).to_numpy(copy=True)
    events = [(pd.Timestamp(market.intraday_gate(day.date())), "auction", market) for market in AUCTIONS]
    if orders:
        frame = pd.DataFrame(orders)
        events += [(pd.Timestamp(decision), "continuous", rows) for decision, rows in frame.groupby("decision_utc", sort=True)]
    for _, kind, payload in sorted(events, key=lambda event: event[0]):
        if kind == "auction":
            position += actual[f"{payload.lower()}_filled_mwh"].to_numpy()
            continue
        locations = timeline.get_indexer(pd.to_datetime(payload.delivery_utc, utc=True))
        if (locations < 0).any() or len(set(locations)) != len(locations):
            raise RuntimeError("Continuous orders must align uniquely at each decision")
        offered = np.zeros(len(plan))
        offered[locations] = payload.bid_mw
        verify_independent_fills(position, offered, battery, recovery, budget)
        position[locations] += payload.filled_mwh
    if not np.allclose(position, actual.scheduled_mwh, atol=1e-6, rtol=0):
        raise RuntimeError("Continuous orders and auction fills do not reproduce the final position")


@dataclass
class BudgetStudy(AnnualStudy):
    budget: float = 2.

    def ida1_order(self, day, battery, market, timeline, schedule, offered, limits):
        # IDA1 remains compatible with the original capacity-auction envelope.
        return auction_order(self.stages[market][day], timeline, schedule, battery, self.costs, self.auction,
                             self.solver, self.settings["risk_weight"], 2.,
                             recovery_start=timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))), market=market)

    def order_policies(self, day, battery):
        return None if self.budget == 2. else {Market.IDA1: partial(self.ida1_order, day, battery)}

    def replay(self, day, plan, battery, **options):
        tolerance = 2. if options.get("reserve") is not None else self.budget
        result, _ = replay_day(plan, day, self.stages, {}, np.zeros(2), battery, self.costs, self.auction,
                               self.auction, self.solver, self.settings["risk_weight"], tolerance, None, 0.,
                               auction_order_policies=self.order_policies(day, battery), **options)
        return result


def metrics(day, budget, mode, actual, battery, elapsed, **extras):
    cash = replay_market_cash(actual)
    prefix = "energy_only_cash" if mode == "all_markets" else "cash"
    return {"date": str(day.date()), "budget_mwh": budget, "mode": mode, "net_eur": float(actual.net_eur.sum()),
            "corrective_mwh": float(actual.deviation_mwh.abs().sum()),
            "discharged_mwh": float(actual.exported_mwh.sum()),
            "auction_turnover_mwh": float(sum(actual[f"{market.lower()}_filled_mwh"].abs().sum() for market in AUCTIONS)),
            "seconds": elapsed, "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
            **{f"{prefix}_{market}": value for market, value in cash.items()}, "verified": True, **extras}


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    settings, _, auctions, imbalance, ledger, asset, auction, original, _, pilot, availability, _ = study_inputs(
        args, with_reserve=args.mode == "all_markets")
    sources = [ROOT / block / "daily.csv" for block in BLOCKS]
    reference = pd.concat([pd.read_csv(path) for path in sources], ignore_index=True)
    target_mode = "auctions" if args.mode == "auctions" else "all_markets"
    reference = reference.loc[reference["mode"].eq(target_mode)]
    reference = reference.set_index(["date", "export_first"])
    if not reference.index.is_unique:
        raise ValueError("The reference contains duplicate cases")
    manifest = {"start": args.start, "end": args.end, "mode": args.mode, "budgets": BUDGETS,
                "baseline_sha256": fingerprint(args.baseline / "dispatch.csv"), "inputs": input_manifest(),
                "plan_sha256": fingerprint(PLAN), "references": {str(path): fingerprint(path) for path in sources},
                "code": {str(path): fingerprint(path) for path in [Path(__file__), Path("experiments/two_day_results.py"),
                    Path("experiments/annual_market_availability.py"), Path("experiments/linked_afrr_pilot.py"),
                    *sorted(Path("bess_optimizer").glob("*.py"))] if path.name != "reconcile_settlement.py"}}
    # Normalize tuples exactly as JSON before comparing a resumed checkpoint.
    manifest = json.loads(json.dumps(manifest))
    if manifest["inputs"] != json.loads((ROOT / "input_manifest.json").read_text()):
        raise ValueError("The original market archives have changed")
    records = []
    if args.resume and (args.output / "daily.csv").is_file():
        if json.loads((args.output / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume requires identical policy, data, dates and code")
        prior = pd.read_csv(args.output / "daily.csv")
        expected_cases = len(BUDGETS) * (2 if args.mode == "all_markets" else 1)
        if (prior.duplicated(["date", "budget_mwh", "export_first"]).any() or not prior.verified.eq(True).all()
                or not prior.groupby("date").size().eq(expected_cases).all()):
            raise ValueError("Resume only from complete verified delivery dates")
        records = prior.to_dict("records")
    write_json(args.output / "manifest.json", manifest)
    complete = {row["date"] for row in records}
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    history = recovery_history(imbalance, auctions) if args.mode == "all_markets" else None
    book = ZipFile(HISTORICAL / "continuous.zip") if args.mode == "all_markets" else None
    sessions = archive_days(book) if book else {}
    total = ledger.date.nunique()
    print(f"Prepared {total} {args.mode} dates; {len(complete)} complete", flush=True)
    try:
        for day, plan in ledger.groupby("date", sort=True):
            date = str(day.date())
            if date in complete:
                continue
            plan = plan.reset_index(drop=True)
            battery = battery_for_delivery(asset, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            known = reference.loc[(date, False)]
            if (abs(known.opening_soc_mwh - battery.initial_soc_mwh) > 1e-6
                    or abs(known.closing_soc_mwh - battery.target_soc_mwh) > 1e-6):
                raise ValueError("Daily charge targets differ from the control")
            recovery = (len(plan) - RECOVERY_QUARTERS if known.afrr_available
                        else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            has_tape = book is not None and known.continuous_available
            tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)]) if has_tape else ({}, 0)
            day_rows = []
            for budget in BUDGETS:
                study = BudgetStudy(original.stages, original.costs, original.auction, original.solver, settings, budget)
                start = perf_counter()
                actual = study.replay(day, plan, battery, recovery_start=recovery)
                verify_auction_replay(study, day, plan, actual, battery, recovery)
                if args.mode == "auctions":
                    if budget == 2. and abs(actual.net_eur.sum() - known.strategy_eur) > .02:
                        raise RuntimeError(f"{date}: the 2 MWh replay failed to reproduce the saved control")
                    day_rows.append(metrics(day, budget, args.mode, actual, battery, perf_counter() - start, export_first=False))
                    continue
                common = (plan, day, study.stages, tape, recovery_premiums(history, day), battery, study.costs, auction,
                          continuous, study.solver, settings["risk_weight"], budget)
                energy, orders = replay_day(*common, RECENT if has_tape else None, 2. if has_tape else 0.,
                                           recovery_start=recovery, auction_order_policies=study.order_policies(day, battery))
                verify_cash(energy)
                verify_physical(energy, battery, recovery)
                verify_continuous_orders(day, plan, energy, orders, battery, recovery, budget)
                if has_tape:
                    batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(),
                        battery, auction, continuous, 2.))
                    order_frame = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                    check_continuous_fills(day, timeline, plan, energy, batches, order_frame, continuous.fee_eur_mwh)
                cases = None
                if known.afrr_available:
                    raw, _, _, _ = reserve_day(pilot, study, day, plan, battery, actual, history,
                        continuous=energy if has_tape else None, common=common, slippage=2. if has_tape else 0., auction_scenario_policy=None)
                    label = "auctions_continuous_afrr" if has_tape else "auctions_afrr"
                    cases = {case["export_first"]: case for case in raw if case["case"] == label}
                for order in (False, True):
                    case = cases[order] if cases else {"net_eur": float(energy.net_eur.sum()), "fully_delivered": True,
                                                      "capacity_eur": 0., "activation_eur": 0., "status": "aFRR unavailable"}
                    if not case["fully_delivered"] or case["status"] == "unverified clearing":
                        raise RuntimeError("The candidate failed verified reserve delivery")
                    if budget == 2. and abs(case["net_eur"] - reference.loc[(date, order)].strategy_eur) > .02:
                        raise RuntimeError(f"{date}: all-market control failed to reproduce")
                    day_rows.append(metrics(day, budget, args.mode, energy, battery, perf_counter() - start,
                        export_first=order, net_eur=case["net_eur"], capacity_eur=case["capacity_eur"],
                        activation_eur=case["activation_eur"], fully_delivered=True,
                        energy_only_net_eur=float(energy.net_eur.sum()),
                        continuous_available=bool(has_tape), afrr_available=bool(known.afrr_available),
                        metric_scope="Energy-only path; reserve net/capacity/activation are separate verified fields"))
            records.extend(day_rows)
            complete.add(date)
            atomic_write(args.output / "daily.csv", pd.DataFrame(records).to_csv(index=False).encode())
            if len(complete) % 10 == 0 or len(complete) == total:
                print(f"Verified {len(complete)}/{total} dates through {date}", flush=True)
    finally:
        if book:
            book.close()
    write_json(args.output / "report.json", {"dates": [args.start, args.end], "mode": args.mode, "days": total,
                                             "default_changed": False, "status": "Complete historical candidate replay"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=Path("runs/recovery_budget_study/annual"))
    parser.add_argument("--mode", choices=("auctions", "all_markets"), default="auctions")
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.seconds = 2.
    if args.start > args.end:
        parser.error("Use ordered delivery dates")
    run(args)


if __name__ == "__main__":
    main()
