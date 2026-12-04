"""Rebuild conditional realized-fill hindsight for the registered recovery budgets."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import build_benchmark, solve_benchmark_model
from bess_optimizer.market import Market, continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import verify_linked_delivery
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution
from experiments.forecast_calibration_reference import reference_days
from experiments.forecast_calibration_study import load_prepared
from experiments.recovery_budget_study import BUDGETS, PLAN


ROOT = Path("runs/recovery_budget_study")
RESERVE_MARGIN = 2.
REPLAY_TOLERANCE_EUR = .02


def registered_replay(mode, dates):
    report = json.loads((ROOT / "report.json").read_bytes())
    evidence = report["joint_manifest" if mode == "all_markets" else "annual_manifest"]
    if fingerprint(PLAN) != evidence["plan_sha256"]:
        raise ValueError("The registered replay plan changed")
    for path, digest in evidence["inputs"].items():
        if fingerprint(Path(path)) != digest:
            raise ValueError(f"A registered replay input changed: {path}")
    frames = []
    for label, saved in evidence["blocks"].items():
        folder = ROOT / mode / label
        for name in ("manifest", "daily"):
            path = folder / ("manifest.json" if name == "manifest" else "daily.csv")
            if fingerprint(path) != saved[f"{name}_sha256"]:
                raise ValueError(f"A verified replay checkpoint changed: {path}")
        frames.append(pd.read_csv(folder / "daily.csv"))
    replay = pd.concat(frames, ignore_index=True).set_index(["date", "budget_mwh", "export_first"]).sort_index()
    orders = (False, True) if mode == "all_markets" else (False,)
    expected = pd.MultiIndex.from_product([pd.date_range(*dates).strftime("%Y-%m-%d"), BUDGETS, orders],
                                          names=replay.index.names)
    if (not replay.index.equals(expected) or not replay.verified.eq(True).all()
            or not replay["mode"].eq(mode).all() or not np.isfinite(replay.net_eur).all()):
        raise ValueError("Expected complete, independently verified policy cash")
    return replay.reset_index(), evidence


def fixed_da_model(day, da, battery, costs, fee, solver):
    """Keep the saved DA schedule, with separate late-stage and IDA1 buffers."""
    asset = replace(battery, initial_soc_mwh=day.opening_mwh, terminal_soc_mwh=day.closing_mwh)
    reserve = day.joint_reserve
    block = build_benchmark(day.prices, day.imbalance_up, day.imbalance_down, day.batches, day.recovery_start,
                            RESERVE_MARGIN, asset, costs, fee, solver,
                            fixed_day_ahead=da if reserve is None else None, joint_reserve=reserve)
    if reserve is not None:
        for index, position in enumerate(da):
            block.da.charge[index].fix(max(-float(position), 0.))
            block.da.discharge[index].fix(max(float(position), 0.))

    block.late_budget_delta = pyo.Param(initialize=0., mutable=True)
    timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date.date()))
    ida1_recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
    for index, batch in enumerate(day.batches):
        stage = block.batch[index]
        margin = stage.end_margin
        if batch.market == Market.IDA1:
            if ida1_recovery != day.recovery_start and len(margin) == 4:
                # The wider candidates keep the published IDA1 window. On
                # reserve dates later stages use a shorter repair window.
                for constraint in (margin[3], margin[4]):
                    constraint.deactivate()
                if ida1_recovery - 1 in stage.soc:
                    hours = (len(timeline) - ida1_recovery) / 4
                    margin.add(stage.soc[ida1_recovery - 1] >= day.closing_mwh - hours * asset.import_mw * asset.charge_efficiency)
                    margin.add(stage.soc[ida1_recovery - 1] <= day.closing_mwh + hours * asset.export_mw / asset.discharge_efficiency)
            continue
        if reserve is not None and index == len(day.batches) - 1:
            continue
        # The lower/upper inventory margins are the first two constraints in the
        # benchmark batch. Keep its separate physical recovery constraints intact.
        lower, upper = margin[1], margin[2]
        lower.set_value(lower.body >= pyo.value(lower.lower) - block.late_budget_delta)
        upper.set_value(upper.body <= pyo.value(upper.upper) + block.late_budget_delta)
    model = pyo.ConcreteModel()
    model.day = pyo.Block([0])
    model.day[0].transfer_attributes_from(block)
    model.objective = pyo.Objective(expr=model.day[0].net_eur, sense=pyo.maximize)
    return model


def solve_delivery(model, day, budget, battery, costs, fee, solver):
    block = model.day[0]
    block.late_budget_delta.set_value(budget - RESERVE_MARGIN)
    solution = solve_benchmark_model(model, solver)
    if solution.feasible_eur is not None:
        verify_linked_delivery(model, [day], battery, costs, fee)
        if abs(pyo.value(block.soc[len(day.prices) - 1]) - day.closing_mwh) > 1e-6:
            raise RuntimeError(f"{day.date:%Y-%m-%d}: the benchmark missed the fixed closing charge")
    return solution


def delivery_records(args, controls, settings, stages, battery_history):
    days, battery, fee = reference_days(args.mode, args.export_first, controls, settings,
                                        {"current": stages["current"], "recent": stages["current"]})
    planned = pd.read_csv(battery_history).loc[lambda data: data.date.isin(controls.index)]
    schedules = {}
    history = read_activation_history(Path("data/balancing.csv")) if any(day.joint_reserve is not None for day in days) else None
    for day, (label, rows) in zip(days, planned.groupby("date", sort=True), strict=True):
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date.date()))
        if (day.date.date().isoformat() != label
                or not pd.DatetimeIndex(pd.to_datetime(rows.delivery_utc, utc=True, format="mixed")).equals(timeline)
                or not np.allclose(rows.price_eur_mwh, day.prices, atol=1e-8, rtol=0)):
            raise ValueError(f"{label}: the fixed DA schedule differs from the matched benchmark products")
        if any(abs(actual - expected) > 1e-6 for actual, expected in
               ((rows.opening_soc_mwh.iat[0], day.opening_mwh), (rows.target_soc_mwh.iat[-1], day.closing_mwh))):
            raise ValueError(f"{label}: the fixed DA plan uses different charge targets")
        if day.joint_reserve is not None:
            duty = repeat_call_fractions(history, timeline)
            if duty is None:
                raise ValueError(f"{label}: missing causal history for repeat reserve calls")
            day = replace(day, joint_reserve=replace(day.joint_reserve, repeat_fractions=duty,
                                                     combine_full_call=True, mode_specific_efficiency=True))
        schedules[label] = day, (rows.exported_mwh - rows.imported_mwh).to_numpy()
    return schedules, battery, fee


def run(args):
    spec = json.loads(PLAN.read_bytes())
    registered = spec["joint_validation_dates" if args.mode == "all_markets" else "annual_dates"]
    dates = [args.start or registered[0], args.end or registered[1]]
    if not registered[0] <= dates[0] <= dates[1] <= registered[1]:
        raise ValueError("Choose dates inside the registered recovery-budget study")
    data, replay = registered_replay(args.mode, registered)
    data = data.loc[data.date.between(*dates) & data.export_first.eq(args.export_first)].set_index(["date", "budget_mwh"])
    controls = data.xs(2., level="budget_mwh")
    settings, stages, _ = load_prepared()
    period = "summer" if args.mode == "all_markets" else "annual"
    plan = CALIBRATION / "prepared" / f"da_current_{period}.csv"
    source_paths = [Path(__file__), plan, CALIBRATION / "prepared" / "audit.json", ROOT / "report.json",
                    Path("experiments/forecast_calibration_reference.py"), *(
                        Path("bess_optimizer") / name for name in
                        ("afrr_capacity_hindsight.py", "five_market_benchmark.py", "overnight_hindsight.py")
                    )]
    signature = {"kind": "fixed_day_ahead_recovery_hindsight", "dates": dates, "mode": args.mode,
                 "export_first": args.export_first, "solver": "gurobi", "threads": 1, "seconds": args.seconds,
                 "budgets_mwh": list(BUDGETS), "replay": replay["blocks"], "market_inputs": replay["inputs"],
                 "source_sha256": {path.name: fingerprint(path) for path in source_paths}}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest, checkpoint = args.output / "manifest.json", args.output / "daily.csv"
    records = []
    if manifest.exists():
        if json.loads(manifest.read_bytes()) != signature:
            raise ValueError("Use the original inputs, code, dates and solve limits to resume")
        if checkpoint.exists():
            saved = pd.read_csv(checkpoint)
            if saved.duplicated(["date", "budget_mwh"]).any() or any(
                set(group.budget_mwh) != set(BUDGETS) or label not in controls.index or not np.allclose(
                    group.sort_values("budget_mwh").strategy_eur, data.loc[label].sort_index().net_eur, atol=.02, rtol=0)
                for label, group in saved.groupby("date")
            ):
                raise ValueError("Resume from verified complete days with the same policy cash")
            records = saved.to_dict("records")
    else:
        write_json(manifest, signature)
    complete = {row["date"] for row in records}
    if len(complete) < len(controls):
        # Build only the remaining dates. The original source loader preserves
        # the availability and recovery window, including on reserve dates.
        remaining = controls.loc[~controls.index.isin(complete)]
        schedules, battery, fee = delivery_records(args, remaining, settings, stages, plan)
        costs = TradingCosts(**settings["costs"])
        solver = make_solver("gurobi")
        solver[1].options["TimeLimit"] = args.seconds
        for label, (day, da) in schedules.items():
            day_rows = []
            started = perf_counter()
            energy_day = replace(day, joint_reserve=None)
            # Taken together, these branches allow an eligible day to trade
            # unreserved or use the separate protected awarded reserve path.
            branches = [energy_day, day] if day.joint_reserve is not None else [energy_day]
            models = [fixed_da_model(branch, da, battery, costs, fee, solver) for branch in branches]
            build_seconds = perf_counter() - started
            previous_floor = -np.inf
            for budget in BUDGETS:
                started = perf_counter()
                solutions = [solve_delivery(model, branch, budget, battery, costs, fee, solver)
                             for model, branch in zip(models, branches, strict=True)]
                net = float(data.loc[(label, budget), "net_eur"])
                incumbents = [solution.feasible_eur for solution in solutions if solution.feasible_eur is not None]
                lower = max(net, previous_floor, *incumbents)
                upper = max(solution.upper_eur for solution in solutions)
                if upper < lower - REPLAY_TOLERANCE_EUR:
                    raise RuntimeError(f"{label} {budget:g} MWh: the conditional reference excludes verified policy cash "
                                       f"({upper:.2f} upper versus {lower:.2f} feasible)")
                previous_floor = lower
                day_rows.append({"date": label, "budget_mwh": budget, "strategy_eur": net,
                                 "hindsight_feasible_eur": lower, "hindsight_upper_eur": max(lower, upper),
                                 "opening_soc_mwh": day.opening_mwh, "closing_soc_mwh": day.closing_mwh,
                                 "afrr_available": day.joint_reserve is not None,
                                 "solve_seconds": perf_counter() - started, "shared_daily_build_seconds": build_seconds})
            records.extend(day_rows)
            complete.add(label)
            atomic_write(checkpoint, pd.DataFrame(records).to_csv(index=False).encode())
            if len(complete) % 10 == 0 or len(complete) == len(controls):
                print(f"{args.mode} export-first={args.export_first} verified {len(complete)}/{len(controls)} dates", flush=True)
    results = pd.DataFrame(records)
    outcomes = results.groupby("budget_mwh")[["strategy_eur", "hindsight_feasible_eur", "hindsight_upper_eur", "solve_seconds"]].sum()
    if not (outcomes.hindsight_upper_eur.diff().dropna() >= -REPLAY_TOLERANCE_EUR).all():
        # A looser problem can receive a tighter solver bound. Ensure the
        # reported bounds still cover every verified incumbent in smaller sets.
        outcomes["hindsight_upper_eur"] = outcomes.hindsight_upper_eur.iloc[::-1].cummin().iloc[::-1]
    if (outcomes.hindsight_upper_eur < outcomes.hindsight_feasible_eur - REPLAY_TOLERANCE_EUR).any():
        raise ValueError("Conditional hindsight bounds exclude a smaller feasible action set")
    scope = {"mode": args.mode, "export_first": args.export_first, "dates": dates, "days": len(controls),
             "daily_sha256": fingerprint(checkpoint), "manifest_sha256": fingerprint(manifest),
             "budgets": outcomes.reset_index().to_dict("records")}
    write_json(args.output / "report.json", scope)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), required=True)
    parser.add_argument("--export-first", action="store_true")
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--seconds", type=float, default=3.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if not np.isfinite(args.seconds) or args.seconds <= 0. or (args.mode == "auctions" and args.export_first):
        parser.error("Use a positive solve limit and select activation order only for combined markets")
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
