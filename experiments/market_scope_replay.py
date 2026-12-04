"""Replay the frozen cash-screen challenger with separate market permissions."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS, replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import archive_days, read_tape, recovery_history
from experiments.annual_market_availability import ROOT as HISTORICAL
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution
from experiments.forecast_calibration_study import load_prepared
from experiments.forecast_coordination_study import combined_day, reserve_context
from experiments.forward_cash_screen_prepare import verify_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.market_scope_tape import MainlandArchive
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay
from experiments.two_day_results import BLOCKS, INPUTS, ROOT as HISTORICAL_CONTROL


PLAN = Path("docs/market-scope-plan.json")
ROOT = Path("runs/market_scope_study")
PORTFOLIO = CALIBRATION / "portfolio_daily.csv"
CASH = [f"cash_{market}" for market in MARKET_CASH_FIELDS]


def historical_availability():
    controls = pd.concat([pd.read_csv(HISTORICAL_CONTROL / block / "daily.csv") for block in BLOCKS])
    return controls.loc[controls["mode"].eq("all_markets") & ~controls.export_first].set_index("date").sort_index()


def scope_inputs(period):
    spec = json.loads(PLAN.read_bytes())["periods"][period]
    dates = pd.date_range(*spec["dates"]).strftime("%Y-%m-%d")
    dispatch = verify_prepared() / f"dispatch_{spec['dispatch']}.csv"
    ledger = pd.read_csv(dispatch)
    ledger = ledger.loc[ledger.date.isin(dates)].copy()
    ledger["delivery_utc"] = pd.to_datetime(ledger.delivery_utc, utc=True, format="mixed")
    plans = dict(tuple(ledger.groupby("date", sort=True)))
    if list(plans) != dates.tolist() or not np.allclose(
        [rows.target_soc_mwh.iat[-1] for rows in list(plans.values())[:-1]],
        [rows.opening_soc_mwh.iat[0] for rows in list(plans.values())[1:]], atol=1e-6, rtol=0
    ):
        raise ValueError("The replay calendar or the frozen overnight charge handoffs changed")
    available = historical_availability().loc[dates]
    return spec, plans, available, dispatch


def recovery_start(timeline, eligible):
    if eligible:
        return len(timeline) - RECOVERY_QUARTERS
    return timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))


def result_row(label, case, order, day_plan, day_cash, seconds, *, tape=False, reserve=False, status=""):
    if not np.isfinite(list(day_cash.values())).all():
        raise ValueError(f"{label}: cash ledger contains an invalid component")
    return {"date": label, "case": case, "export_first": order, "net_eur": sum(day_cash.values()),
            "opening_mwh": day_plan.opening_soc_mwh.iat[0], "closing_mwh": day_plan.target_soc_mwh.iat[-1],
            "continuous_available": tape, "afrr_available": reserve, "reserve_status": status, "seconds": seconds,
            **{f"cash_{market}": day_cash[market] for market in MARKET_CASH_FIELDS}}


def carried_records(folder, signature, plans, dates, cases):
    original = json.loads((folder / "manifest.json").read_bytes())
    decision_sources = [key for key in original["sources"] if not key.endswith("market_scope_replay.py")]
    if (original["period"] != signature["period"]
            or not original["dates"][0] <= signature["dates"][0] <= signature["dates"][1] <= original["dates"][1]
            or any(signature["sources"].get(key) != original["sources"][key] for key in decision_sources)):
        raise ValueError("The earlier checkpoint uses different dates or decision inputs")
    data = pd.read_csv(folder / "daily.csv")
    data = data.loc[data.date.isin(dates)]
    expected = {(case, order) for case in cases if case != "D"
                for order in ((False, True) if case == "C" else (False,))}
    for label, rows in data.groupby("date"):
        plan = plans[label]
        if (label not in dates or len(rows) != len(expected) or set(zip(rows.case, rows.export_first)) != expected
                or not np.allclose(rows.opening_mwh, plan.opening_soc_mwh.iat[0], atol=1e-6, rtol=0)
                or not np.allclose(rows.closing_mwh, plan.target_soc_mwh.iat[-1], atol=1e-6, rtol=0)
                or not np.allclose(rows[CASH].sum(axis=1), rows.net_eur, atol=.02, rtol=0)):
            raise ValueError(f"{label}: expected a complete verified replay checkpoint")
    return data.to_dict("records")


def run(args):
    spec, plans, available, dispatch = scope_inputs(args.period)
    if not spec["dates"][0] <= args.start <= args.end <= spec["dates"][1]:
        raise ValueError("Select dates inside the registered historical window")
    dates = list(pd.date_range(args.start, args.end).strftime("%Y-%m-%d"))
    settings, stages, _ = load_prepared()
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    study = BudgetStudy(stages["current"], costs, auction, make_solver("gurobi"), settings, 2.)
    needs_tape, needs_reserve = (case in spec["cases"] for case in ("B", "C"))
    eligible = [label for label in dates if available.at[label, "afrr_available"]]
    if needs_reserve and eligible:
        history, pilot = reserve_context(pd.DatetimeIndex(pd.to_datetime(eligible)))
    else:
        auctions, esios = (pd.read_csv(INPUTS / f"{name}.csv") for name in ("omie", "esios"))
        for frame in (auctions, esios):
            frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
        history = recovery_history(esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]], auctions)
        pilot = None
    portfolio = pd.read_csv(PORTFOLIO, low_memory=False)
    donor = portfolio.loc[portfolio.variant.eq("forward_cash_screen") & ~portfolio.export_first]
    annual = donor.loc[donor["mode"].eq("auctions")].set_index("date")
    summer = donor.loc[donor["mode"].eq("all_markets")].set_index("date")
    summer_dispatch = dispatch.with_name("dispatch_summer.csv")
    summer_plan = pd.read_csv(summer_dispatch)
    summer_plan = summer_plan.loc[summer_plan.date.isin(dates)].copy()
    summer_plan["delivery_utc"] = pd.to_datetime(summer_plan.delivery_utc, utc=True, format="mixed")
    summer_plans = dict(tuple(summer_plan.groupby("date", sort=True)))
    audited_tape = [f"energy_only_{name}" for name in CASH]
    matching = ["price_eur_mwh", "duration_minutes", "q10", "q50", "q90", "imported_mwh", "exported_mwh", "soc_mwh",
                "opening_soc_mwh", "target_soc_mwh", "imbalance_up", "imbalance_down"]
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, checkpoint = args.output / "manifest.json", args.output / "daily.csv"
    sources = (Path(__file__), Path("experiments/market_scope_tape.py"), PLAN, dispatch, summer_dispatch, PORTFOLIO,
               CALIBRATION / "prepared/audit.json", HISTORICAL / "inputs.json")
    signature = {"period": args.period, "dates": [args.start, args.end],
                 "sources": {str(path): fingerprint(path) for path in sources}}
    if args.carry_from:
        signature["carried_sha256"] = fingerprint(args.carry_from / "daily.csv")
    if manifest.exists() and json.loads(manifest.read_bytes()) != signature:
        raise ValueError("Use the original signed dispatch and replay sources to resume")
    write_json(manifest, signature)
    if checkpoint.exists():
        records = pd.read_csv(checkpoint).to_dict("records")
    elif args.carry_from:
        records = carried_records(args.carry_from, signature, plans, dates, spec["cases"])
    else:
        records = []
    completed = {row["date"] for row in records}
    with ZipFile(HISTORICAL / "continuous.zip") if needs_tape else nullcontext() as book:
        sessions = archive_days(book) if book is not None else {}
        mainland = MainlandArchive(book) if book is not None else None
        for label in dates:
            if label in completed:
                continue
            start = perf_counter()
            coverage = available.loc[label]
            plan = plans[label].reset_index(drop=True)
            asset = battery_for_delivery(battery, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            day = pd.Timestamp(label)
            recovery = recovery_start(timeline, coverage.afrr_available)
            if needs_reserve:
                actual = study.replay(day, plan, asset, recovery_start=recovery)
                verify_auction_replay(study, day, plan, actual, asset, recovery)
                base_cash = replay_market_cash(actual)
                if spec["dispatch"] == "annual" and not np.allclose(list(base_cash.values()), annual.loc[label, CASH].astype(float), atol=.02, rtol=0):
                    raise ValueError(f"{label}: four-auction case did not reproduce the archived cash-screen challenger")
            else:
                actual = None
                archived = annual.loc[label]
                base_cash = dict(zip(MARKET_CASH_FIELDS, archived[CASH].astype(float), strict=True))
                if (not archived.verified or abs(archived.net_eur - sum(base_cash.values())) > .02
                        or abs(archived.opening_soc_mwh - asset.initial_soc_mwh) > 1e-6
                        or abs(archived.closing_soc_mwh - asset.target_soc_mwh) > 1e-6):
                    raise ValueError(f"{label}: the archived auctions match a different decision path")
            records.append(result_row(label, "A", False, plan, base_cash, perf_counter() - start))
            if needs_tape:
                start = perf_counter()
                if not coverage.continuous_available or day not in sessions or day - pd.Timedelta(days=1) not in sessions:
                    raise ValueError(f"{label}: the continuous window needs a verified current and preceding session")
                saved_plan = summer_plans.get(label)
                reused = (saved_plan is not None and label in summer.index and summer.at[label, "verified"]
                          and summer.at[label, "continuous_available"] and timeline.equals(pd.DatetimeIndex(saved_plan.delivery_utc))
                          and np.allclose(plan[matching], saved_plan[matching], atol=1e-8, rtol=0)
                          and np.isfinite(summer.loc[label, audited_tape].astype(float)).all())
                if reused:
                    tape_cash = dict(zip(MARKET_CASH_FIELDS, summer.loc[label, audited_tape].astype(float), strict=True))
                else:
                    tape, _ = read_tape(mainland, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
                    energy, _ = combined_day(day, plan, asset, study, actual, continuous, None, history, tape, recovery, False)
                    tape_cash = replay_market_cash(energy)
                records.append(result_row(label, "B", False, plan, tape_cash, perf_counter() - start, tape=True,
                                          status="verified energy-only donor" if reused else ""))
            if needs_reserve:
                start = perf_counter()
                cases = {order: {"fully_delivered": True, "status": "aFRR unavailable"} for order in (False, True)}
                if coverage.afrr_available:
                    if day not in pilot.curves:
                        raise ValueError(f"{label}: the original archive marked reserve as eligible without a verified curve")
                    raw, _, _, _ = reserve_day(pilot, study, day, plan, asset, actual, history,
                        auction_scenario_policy=None, include_settled_metrics=True)
                    cases = {row["export_first"]: row for row in raw if row["case"] == "auctions_afrr"}
                if set(cases) != {False, True}:
                    raise ValueError(f"{label}: expected both activation orders")
                for order, case in cases.items():
                    cash = case.get("settled_market_cash", base_cash)
                    if not case["fully_delivered"] or case["status"] == "unverified clearing" or abs(
                        case.get("net_eur", sum(base_cash.values())) - sum(cash.values())
                    ) > .02:
                        raise ValueError(f"{label}: reserve cash or physical delivery failed verification")
                    records.append(result_row(label, "C", order, plan, cash, perf_counter() - start,
                                              reserve=bool(coverage.afrr_available), status=case["status"]))
            completed.add(label)
            atomic_write(checkpoint, pd.DataFrame(records).to_csv(index=False).encode())
            if len(completed) % 10 == 0 or len(completed) == len(dates):
                print(f"{args.period}: verified {len(completed)}/{len(dates)} dates through {label}", flush=True)
    write_json(args.output / "report.json", {"dates": len(completed), "daily_sha256": fingerprint(checkpoint)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--period", choices=("continuous_long", "reserve_long", "summer"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--carry-from", type=Path)
    args = parser.parse_args()
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
