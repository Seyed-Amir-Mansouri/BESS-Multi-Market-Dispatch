"""Separate auction hindsight value from early commitments and fill protection."""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import battery_for_delivery
from bess_optimizer.five_market_benchmark import (
    LOT_MWH, Opportunity, TradingBatch, auction_opportunities, build_benchmark, solve_benchmark_model,
)
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import charge_change
from bess_optimizer.settlement import energy_settlement, wear_charges
from experiments.ida2_locked_foresight import pin_orders
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.two_day_results import BASELINE, BLOCKS, ROOT, input_manifest, study_inputs


CASES = {
    "recovery_only": (3, False),
    "free_ida3": (2, False),
    "free_ida2_ida3": (1, False),
    "free_all_auctions": (0, False),
    "partial_fill_ceiling": (0, True),
}
TOLERANCE = 2.


def partial_fill_limits(model, batches, da, battery, recovery, tolerance):
    """Necessary, deliberately generous bounds for independently accepted fills.

    A fill is no larger than its submitted order. Every incremental inventory
    slope is at least min(eta_charge, 1 / eta_discharge), including positions
    crossing zero. Thus these limits contain every independently protected bid,
    without pretending to model an implementable policy with known future fills.
    """
    initial = battery.initial_soc_mwh + np.cumsum(charge_change(da, battery))
    start = list(initial)
    slope = min(battery.charge_efficiency, 1. / battery.discharge_efficiency)
    model.partial_fill_limits = pyo.ConstraintList()
    for index, batch in enumerate(batches):
        block = model.batch[index]
        buys = sells = 0.
        for t in range(len(da)):
            if t in block.contract:
                buys += LOT_MWH * block.buy[t]
                sells += LOT_MWH * block.sell[t]
            if isinstance(buys, float):
                continue
            low, high = 0., battery.usable_mwh
            if t == recovery - 1:
                hours = (len(da) - recovery) / 4.
                low = max(low, battery.target_soc_mwh - hours * battery.import_mw * battery.charge_efficiency)
                high = min(high, battery.target_soc_mwh + hours * battery.export_mw / battery.discharge_efficiency)
            if t == len(da) - 1:
                low = max(low, battery.target_soc_mwh - tolerance)
                high = min(high, battery.target_soc_mwh + tolerance)
            model.partial_fill_limits.add(start[t] + slope * buys <= high + 1e-7)
            model.partial_fill_limits.add(start[t] - slope * sells >= low - 1e-7)
        start = [block.soc[t] if t in block.soc else start[t] for t in range(len(da))]


def auction_batches(stages, day, timeline, battery, assumptions):
    """Retain publication constraints even when an auction has no fill capacity."""
    result = []
    for market in AUCTIONS:
        rows = stages[market][day][0]
        issued = rows.ida_published_at
        published = issued.max() if issued.notna().all() else pd.NaT
        orders = auction_opportunities(stages[market][day], timeline, battery, assumptions)
        result.append(TradingBatch(rows.gate.iat[0], orders or (Opportunity(timeline.get_loc(rows.index[0]), 0., 0., 0., 0.),),
                                  market.value, published))
    return tuple(result)


def verify_solution(model, batches, da, prices, up, down, battery, costs, import_fee):
    """Rebuild the final position, meter balance and cash without model expressions."""
    schedule = da.copy()
    cash = float((da * prices - np.maximum(da, 0) * costs.sale_tax(prices, "DA")).sum())
    for index, batch in enumerate(batches):
        block = model.batch[index]
        for order in batch.orders:
            buy, sell = (LOT_MWH * pyo.value(side[order.period]) for side in (block.buy, block.sell))
            if buy < -1e-7 or sell < -1e-7 or buy > order.buy_mwh + 1e-7 or sell > order.sell_mwh + 1e-7:
                raise RuntimeError("Hindsight fills exceed the matched liquidity caps")
            schedule[order.period] += sell - buy
            cash += sell * (order.sell_credit - costs.sale_tax(order.sell_credit + order.fee_eur_mwh, batch.market))
            cash -= buy * order.buy_cost
    imported, exported, soc = (np.array([pyo.value(v[t]) for t in model.period])
                               for v in (model.charge, model.discharge, model.soc))
    expected = battery.initial_soc_mwh + np.cumsum(charge_change(exported - imported, battery))
    if (not np.allclose(expected, soc, atol=1e-6, rtol=0)
            or abs(soc[-1] - battery.target_soc_mwh) > 1e-6
            or min(imported.min(), exported.min(), soc.min()) < -1e-6
            or soc.max() > battery.usable_mwh + 1e-6
            or imported.max() > battery.import_mw / 4 + 1e-6
            or exported.max() > battery.export_mw / 4 + 1e-6
            or np.minimum(imported, exported).max() > 1e-6):
        raise RuntimeError("Hindsight failed the independent physical audit")
    settlement = energy_settlement(imported, exported, schedule, up, down, costs, import_fee)
    cash += settlement["imbalance_eur"].sum()
    cash -= sum(settlement[key].sum() for key in ("final_import_fee_eur", "grid_charge_eur", "energy_tax_eur"))
    cash -= wear_charges(exported, np.full(len(da), .25), costs).sum()
    if abs(cash - pyo.value(model.net_eur)) > .02:
        raise RuntimeError("Hindsight failed the independent cash audit")
    if not np.allclose(exported - imported, schedule + settlement["deviation_mwh"], atol=1e-7, rtol=0):
        raise RuntimeError("Hindsight meter and schedule do not reconcile")


def solve_case(plan, actual, batches, battery, study, solver, recovery, locked, protected):
    prices, up, down = plan[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    da = (plan.exported_mwh - plan.imported_mwh).to_numpy()
    model = build_benchmark(prices, up, down, batches, recovery, TOLERANCE, battery, study.costs,
                            study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=da)
    for index in range(locked):
        pin_orders(model, index, AUCTIONS[index], actual)
    if protected:
        partial_fill_limits(model, batches, da, battery, recovery, TOLERANCE)
    model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
    result = solve_benchmark_model(model, solver)
    if result.feasible_eur is not None:
        verify_solution(model, batches, da, prices, up, down, battery, study.costs, study.auction.final_import_fee_eur_mwh)
    control = float(actual.net_eur.sum())
    feasible = max(control, result.feasible_eur) if result.feasible_eur is not None else control
    if result.upper_eur < feasible - .02:
        raise RuntimeError("The conditional hindsight excludes the reproduced control")
    return feasible, max(feasible, result.upper_eur)


def summarize(daily, output):
    rows = []
    for label, frame in [("All dates", daily), *list(daily.groupby(daily.date.str[:7], sort=True))]:
        control = float(frame.strategy_eur.sum())
        totals = {case: [float(frame[f"{case}_{bound}_eur"].sum()) for bound in ("feasible", "upper")]
                  for case in (*CASES, "free_day_ahead")}
        rows.append({"period": label, "days": len(frame), "strategy_eur": control,
                     **{f"{case}_{bound}_eur": values[i] for case, values in totals.items()
                        for i, bound in enumerate(("feasible", "upper"))}})
    summary = pd.DataFrame(rows)
    atomic_write(output / "summary.csv", summary.to_csv(index=False).encode())
    # These effects telescope in the specified unlocking order, with bound uncertainty.
    effects = []
    previous = "strategy"
    for case in ("recovery_only", "free_ida3", "free_ida2_ida3", "free_all_auctions", "free_day_ahead"):
        lo = daily.strategy_eur if previous == "strategy" else daily[f"{previous}_feasible_eur"]
        hi = daily.strategy_eur if previous == "strategy" else daily[f"{previous}_upper_eur"]
        effects.append({"unlocked": case, "relative_to": previous,
                        "gain_lower_eur": max(0., float((daily[f"{case}_feasible_eur"] - hi).sum())),
                        "gain_upper_eur": max(0., float((daily[f"{case}_upper_eur"] - lo).sum()))})
        previous = case
    atomic_write(output / "effects.csv", pd.DataFrame(effects).to_csv(index=False).encode())
    return summary, effects


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    settings, _, _, _, ledger, asset, _, study, solver, _, _, _ = study_inputs(args, with_reserve=False)
    paths = [ROOT / block / "daily.csv" for block in BLOCKS]
    reference = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    reference = reference.loc[reference["mode"].eq("auctions")].set_index("date")
    if not reference.index.is_unique:
        raise ValueError("The annual reference contains duplicate auction dates")
    manifest = {"start": args.start, "end": args.end, "seconds": args.seconds,
                "baseline_sha256": fingerprint(args.baseline / "dispatch.csv"),
                "inputs": input_manifest(), "references": {str(path): fingerprint(path) for path in paths},
                "code": {str(path): fingerprint(path) for path in [Path(__file__), Path("experiments/two_day_results.py"),
                         Path("experiments/ida2_locked_foresight.py"),
                         *sorted(Path("bess_optimizer").glob("*.py"))] if path.name != "reconcile_settlement.py"}}
    if manifest["inputs"] != json.loads((ROOT / "input_manifest.json").read_text()):
        raise ValueError("The annual replay input archives have changed")
    for block in BLOCKS:
        if json.loads((ROOT / block / "replay.json").read_text())["baseline_sha256"] != manifest["baseline_sha256"]:
            raise ValueError("The annual replay used a different day-ahead baseline")
    records = []
    if args.resume and (args.output / "daily.csv").is_file():
        if json.loads((args.output / "manifest.json").read_text()) != manifest:
            raise ValueError("Resume requires identical inputs, code, dates and solve limits")
        prior = pd.read_csv(args.output / "daily.csv")
        if prior.date.duplicated().any() or not prior.verified.all():
            raise ValueError("Resume requires unique verified daily checkpoints")
        records = prior.to_dict("records")
    write_json(args.output / "manifest.json", manifest)
    completed = {record["date"] for record in records}
    total = ledger.date.nunique()
    logging.getLogger("pyomo.core").addFilter(
        lambda record: not record.getMessage().startswith("Loading a SolverResults object with an 'aborted' status"))
    print(f"Prepared {total} matched delivery days; {len(completed)} already complete", flush=True)
    for day, plan in ledger.groupby("date", sort=True):
        date = str(day.date())
        if date in completed:
            continue
        plan = plan.reset_index(drop=True)
        battery = battery_for_delivery(asset, plan)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        known = reference.loc[date]
        if (abs(known.opening_soc_mwh - battery.initial_soc_mwh) > 1e-6
                or abs(known.closing_soc_mwh - battery.target_soc_mwh) > 1e-6):
            raise ValueError("Daily charge targets differ from the annual control")
        recovery = (len(plan) - RECOVERY_QUARTERS if known.afrr_available
                    else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
        actual = study.replay(day, plan, battery, recovery_start=recovery)
        verify_cash(actual)
        control = float(actual.net_eur.sum())
        if abs(control - known.strategy_eur) > .02:
            raise ValueError(f"{date}: auction replay differs from saved control by {control - known.strategy_eur:.6f} EUR")
        batches = auction_batches(study.stages, day, timeline, battery, study.auction)
        row = {"date": date, "strategy_eur": control, "opening_soc_mwh": battery.initial_soc_mwh,
               "closing_soc_mwh": battery.target_soc_mwh, "recovery_start": recovery,
               "free_day_ahead_feasible_eur": known.conditional_foresight_feasible_eur,
               "free_day_ahead_upper_eur": known.conditional_foresight_upper_eur}
        for case, (locked, protected) in CASES.items():
            feasible, upper = solve_case(plan, actual, batches, battery, study, solver, recovery, locked, protected)
            row.update({f"{case}_feasible_eur": feasible, f"{case}_upper_eur": upper})
        floor = control
        for case in ("recovery_only", "free_ida3", "free_ida2_ida3", "free_all_auctions", "free_day_ahead"):
            floor = max(floor, row[f"{case}_feasible_eur"])
            if row[f"{case}_upper_eur"] < floor - .02:
                raise RuntimeError(f"{date}: {case} excludes a feasible restricted policy")
            row[f"{case}_feasible_eur"] = floor
            row[f"{case}_upper_eur"] = max(floor, row[f"{case}_upper_eur"])
        row["verified"] = True
        records.append(row)
        atomic_write(args.output / "daily.csv", pd.DataFrame(records).sort_values("date").to_csv(index=False).encode())
        if len(records) % 10 == 0 or len(records) == total:
            print(f"Verified {len(records)}/{total} days through {date}", flush=True)
    daily = pd.DataFrame(records).sort_values("date")
    if not pd.DatetimeIndex(pd.to_datetime(daily.date)).equals(pd.date_range(args.start, args.end)):
        raise ValueError("The diagnostic must cover the complete requested delivery calendar")
    if not np.allclose(daily.closing_soc_mwh.to_numpy()[:-1], daily.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0):
        raise ValueError("The diagnostic broke the overnight charge handoff")
    summary, effects = summarize(daily, args.output)
    write_json(args.output / "report.json", {"dates": [args.start, args.end], "days": len(daily),
        "strategy_eur": float(daily.strategy_eur.sum()), "effects": effects,
        "partial_fill_ceiling": "Necessary limits only; not an implementable policy or a robust-policy incumbent",
        "future_information": "All conditional oracles know future auction prices, fills and imbalance prices",
        "overnight_targets": "Fixed to the strategy; variable overnight allocation is excluded",
        "status": "Historical development diagnostic; no default policy changed"})
    print(summary.head(1).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=Path("runs/auction_gap_diagnostic"))
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end", default="2026-10-31")
    parser.add_argument("--seconds", type=float, default=2.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.seconds <= 0 or not np.isfinite(args.seconds) or args.start > args.end:
        parser.error("Use ordered dates and a finite positive solve time")
    run(args)


if __name__ == "__main__":
    main()
