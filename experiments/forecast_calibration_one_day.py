"""Replay the one-day summer baseline with the calibration window's boundary charge."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from bess_optimizer.five_market_benchmark import available_batches, check_continuous_fills, replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.annual_market_availability import ROOT as HISTORICAL, reserve_inputs
from experiments.forecast_calibration_prepare import ROOT, require_local_execution
from experiments.forecast_calibration_study import load_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, reserve_day
from experiments.lookahead_comparison import matched_sources
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay, verify_continuous_orders, verify_physical
from experiments.two_day_results import INPUTS


FIRST, LAST = "2026-07-01", "2026-08-31"


def boundary_plan(template, battery, costs, fee, solver):
    hours = template.duration_minutes.to_numpy() / 60.
    objective = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    dispatch = solve_dispatch(template.q50.to_numpy(), hours, battery, objective, solver)
    prices = template.price_eur_mwh.to_numpy()
    return template.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh, soc_mwh=dispatch.soc_mwh,
                           net_eur=dispatch.settle(prices, objective, hours=hours), opening_soc_mwh=battery.initial_soc_mwh,
                           target_soc_mwh=battery.target_soc_mwh, wear_eur=wear_charges(dispatch.exported_mwh, hours, costs),
                           final_import_fee_eur=fee * dispatch.imported_mwh,
                           da_revenue_tax_eur=dispatch.exported_mwh * costs.sale_tax(prices, "DA"),
                           **metered_charges(dispatch.imported_mwh, dispatch.exported_mwh, costs))


def replay(args):
    settings, stages, _ = load_prepared()
    _, saved_da, saved_joint, sources = matched_sources()
    output = ROOT / "one_day_summer" / f"{args.start}_to_{args.end}"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"dates": [args.start, args.end], "sources": sources, "code_sha256": fingerprint(Path(__file__)),
                "settlement_code_sha256": fingerprint(Path("experiments/linked_afrr_pilot.py")),
                "prepared_audit_sha256": fingerprint(ROOT / "prepared" / "audit.json")}
    results = output / "daily.csv"
    if results.exists():
        if manifest != json.loads((output / "manifest.json").read_text(encoding="utf-8")):
            raise ValueError("The matched one-day checkpoint requires the same inputs and policy")
        records = pd.read_csv(results).to_dict("records")
    else:
        records = []
    done = {row["date"] for row in records}
    write_json(output / "manifest.json", manifest)
    template = pd.read_csv(ROOT / "prepared" / "da_current_summer.csv")
    template["delivery_utc"] = pd.to_datetime(template.delivery_utc, utc=True, format="mixed")
    template = template.set_index("delivery_utc")
    boundary = {FIRST: float(template.opening_soc_mwh.iat[0]), LAST: float(template.target_soc_mwh.iat[-1])}
    saved_da["delivery_utc"] = pd.to_datetime(saved_da.delivery_utc, utc=True, format="mixed")
    da = saved_da.merge(template[["imbalance_up", "imbalance_down"]], left_on="delivery_utc", right_index=True,
                        how="inner", validate="one_to_one")
    days = pd.date_range(args.start, args.end)
    reference = saved_joint.set_index(["date", "export_first"])
    asset = Battery(**settings["battery"])
    costs = TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    solver = make_solver("gurobi")
    study = BudgetStudy(stages["current"], costs, auction, solver, settings, 2.)
    auctions = pd.read_csv(INPUTS / "omie.csv")
    auctions["delivery_utc"] = pd.to_datetime(auctions.delivery_utc, utc=True, format="mixed")
    esios = pd.read_csv(INPUTS / "esios.csv")
    esios["delivery_utc"] = pd.to_datetime(esios.delivery_utc, utc=True, format="mixed")
    history = recovery_history(esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]], auctions)
    quotes = pd.read_csv(HISTORICAL / "capacity_forecast/intervals.csv")
    quotes["delivery_utc"] = pd.to_datetime(quotes.delivery_utc, utc=True, format="mixed")
    pilot, _, _ = reserve_inputs(days, quotes.set_index("delivery_utc"))
    print(f"Prepared one-day reference {args.start} to {args.end}, {len(done)} dates complete", flush=True)
    with ZipFile(HISTORICAL / "continuous.zip") as book:
        sessions = archive_days(book)
        for day in days:
            date = day.date().isoformat()
            if date in done:
                continue
            start = perf_counter()
            plan = da.loc[da.date.eq(date)].reset_index(drop=True)
            if date in boundary:
                battery = replace(asset, initial_soc_mwh=boundary[FIRST] if date == FIRST else asset.initial_soc_mwh,
                                  terminal_soc_mwh=boundary[LAST] if date == LAST else asset.target_soc_mwh)
                plan = boundary_plan(plan, battery, costs, auction.final_import_fee_eur_mwh, solver)
            else:
                battery = battery_for_delivery(asset, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            known = reference.loc[(date, False)]
            if not known.continuous_available or not len(timeline):
                raise ValueError(f"{date} lacks matched delivery intervals or continuous tape")
            recovery = (len(timeline) - RECOVERY_QUARTERS if known.afrr_available else
                        timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            actual = study.replay(day, plan, battery, recovery_start=recovery)
            verify_auction_replay(study, day, plan, actual, battery, recovery)
            tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
            common = (plan, day, study.stages, tape, recovery_premiums(history, day), battery, costs, auction,
                      continuous, solver, settings["risk_weight"], 2.)
            energy, orders = replay_day(*common, RECENT, 2., recovery_start=recovery)
            verify_cash(energy)
            verify_physical(energy, battery, recovery)
            verify_continuous_orders(day, plan, energy, orders, battery, recovery, 2.)
            batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(),
                                              battery, auction, continuous, 2.))
            orders_frame = pd.DataFrame(orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
            check_continuous_fills(day, timeline, plan, energy, batches, orders_frame, continuous.fee_eur_mwh)
            cases = {}
            if known.afrr_available:
                raw, _, _, _ = reserve_day(pilot, study, day, plan, battery, actual, history, continuous=energy, common=common,
                                          slippage=2., auction_scenario_policy=None, include_settled_metrics=True)
                cases = {case["export_first"]: case for case in raw if case["case"] == "auctions_continuous_afrr"}
            for order in (False, True):
                case = cases.get(order, {})
                net = case.get("net_eur", float(energy.net_eur.sum()))
                if not case.get("fully_delivered", True) or case.get("status") == "unverified clearing":
                    raise RuntimeError(f"{date} failed reserve verification")
                if date not in boundary and abs(net - reference.loc[(date, order)].strategy_eur) > .02:
                    raise RuntimeError(f"{date} did not reproduce the saved one-day control")
                cash = case.get("settled_market_cash") or replay_market_cash(energy)
                physical = {name: case[name] for name in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh")
                            if name in case}
                records.append(metrics(day, 2., "all_markets", energy, battery, perf_counter() - start, variant="one_day",
                                       export_first=order, net_eur=net, continuous_available=True,
                                       afrr_available=bool(known.afrr_available), comparable_boundary_day=date in boundary,
                                       **{f"cash_{market}": value for market, value in cash.items()}, **physical))
            done.add(date)
            atomic_write(results, pd.DataFrame(records).to_csv(index=False).encode())
            if len(done) == 1 or len(done) % 10 == 0 or len(done) == len(days):
                print(f"Verified {len(done)}/{len(days)} one-day dates through {date}", flush=True)
    write_json(output / "report.json", {"dates": [args.start, args.end], "days": len(days), "variant": "one_day"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    if not FIRST <= args.start <= args.end <= LAST:
        parser.error("Choose ordered dates inside the registered summer window")
    require_local_execution()
    replay(args)


if __name__ == "__main__":
    main()
