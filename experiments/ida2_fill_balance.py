"""Screen IDA2 trims and nearby replacements using correlated fill outcomes."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio, settled_position_value
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases
from experiments.ida2_execution_calibration import calibration_history, price_and_depth


ROOT = Market.IDA2
POLICIES = ("trim_for_joint_fills", "move_or_trim_for_joint_fills")
PATH_COUNT = 32
NEARBY_QUARTERS = 8
MIN_GAIN_EUR = 1.50


def code_fingerprint():
    paths = (Path(__file__), Path(__file__).with_name("ida2_execution_calibration.py"))
    code = b"".join(path.read_text(encoding="utf-8").encode() for path in paths)
    return sha256(code + replay_fingerprint().encode()).hexdigest()


def reference_fill_diagnostics(examples, battery):
    results = []
    for day, rows in examples.groupby("date", sort=True):
        position = rows["pre_gate_position_mwh"].to_numpy()
        offered = rows["current_bid_mw"].to_numpy() / 4.
        filled = rows["actual_fill_mwh"].to_numpy()
        start = (rows["pre_gate_closing_soc_mwh"] - rows["overnight_target_mwh"]).iat[0]
        base = charge_change(position, battery).sum()
        planned = start + charge_change(position + offered, battery).sum() - base
        actual = start + charge_change(position + filled, battery).sum() - base
        both_offered = offered.max() > 0. and offered.min() < 0.
        sides_filled = int(filled.max() > 0.) + int(filled.min() < 0.)
        results.append({"date": day, "start_error_mwh": start, "full_fill_error_mwh": planned,
                        "actual_error_mwh": actual, "both_offered": both_offered, "sides_filled": sides_filled})
    return pd.DataFrame(results)


def order_menu(offered, limits, timeline, position, cap_mw, quotes, battery, allow_move):
    yield "current", offered, limits
    active = np.flatnonzero(offered)
    if not len(active):
        return
    recovery = recovery_index(timeline)
    seen = {tuple(offered)}

    def candidate(action, volumes):
        key = tuple(volumes)
        if key in seen or not robust_portfolio(position, volumes, battery, recovery):
            return None
        seen.add(key)
        return action, volumes, np.where(volumes > 0., quotes[:, 1], np.where(volumes < 0., quotes[:, 0], np.nan))

    for subset in (active, active[offered[active] > 0.], active[offered[active] < 0.], *([t] for t in active)):
        for keep in (0., .5):
            revised = offered.copy()
            revised[subset] = np.sign(offered[subset]) * np.floor(np.abs(offered[subset]) * keep * 10. + 1e-7) / 10.
            order = candidate("skip" if not np.any(revised) else "trim", revised)
            if order is not None:
                yield order
    if allow_move and offered.max() > 0. and offered.min() < 0.:
        for t in active:
            side = int(offered[t] > 0.)
            lo, hi = max(0, t - NEARBY_QUARTERS), min(len(timeline), t + NEARBY_QUARTERS + 1)
            for other in range(lo, hi):
                if offered[other] != 0. or cap_mw[other, side] < .1:
                    continue
                revised = offered.copy()
                revised[t] = 0.
                revised[other] = np.sign(offered[t]) * min(abs(offered[t]), cap_mw[other, side])
                order = candidate("move", revised)
                if order is not None:
                    yield order


def select_order(study, timeline, position, battery, stage, scenarios, offered, limits, allow_move):
    rows, estimates, (depth, premium, _) = stage
    idx = timeline.get_indexer(rows.index)
    cap_mw = np.zeros((len(timeline), 2))
    cap_mw[idx] = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.full((len(timeline), 2), np.nan)
    quotes[idx] = np.column_stack(auction_quote_limits(estimates, study.auction))
    quotes[offered < 0., 0] = limits[offered < 0.]
    quotes[offered > 0., 1] = limits[offered > 0.]
    anchor = rows["da_price"].reindex(timeline).to_numpy()
    recovery = recovery_index(timeline)
    target_change = battery.target_soc_mwh - battery.initial_soc_mwh
    values = {}

    def evaluate(volumes, prices):
        fills, cash = project_joint_fills(ROOT, idx, volumes, prices, scenarios, study.costs, study.auction)
        outcomes = np.empty(len(fills))
        errors = np.empty(len(fills))
        for i, filled in enumerate(fills):
            key = tuple(filled)
            if key not in values:
                net = position + filled
                values[key] = (settled_position_value(net, study, battery, recovery, anchor, premium),
                               abs(charge_change(net, battery).sum() - target_change))
            mark, errors[i] = values[key]
            outcomes[i] = cash[i] + mark
        return outcomes, float(errors.mean())

    baseline, base_error = evaluate(offered, limits)
    choice, best = (offered, limits), MIN_GAIN_EUR
    audit = {"action": "current", "expected_gain_eur": 0., "original_expected_error_mwh": base_error,
             "expected_error_mwh": base_error, "alternatives": 0}
    for action, volumes, prices in order_menu(offered, limits, timeline, position, cap_mw, quotes, battery, allow_move):
        if action == "current":
            continue
        audit["alternatives"] += 1
        outcomes, expected_error = evaluate(volumes, prices)
        differences = outcomes - baseline
        tail_count = int(np.ceil(len(differences) / 10.))
        gain = float(.8 * differences.mean() + .2 * np.sort(differences)[:tail_count].mean())
        if gain > best and expected_error <= base_error + 1e-7:
            best, choice = gain, (volumes, prices)
            audit.update(action=action, expected_gain_eur=gain, expected_error_mwh=expected_error)
    return choice, audit


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies,
                "code_sha256": code_fingerprint(), "forecast_paths": PATH_COUNT, "nearby_quarters": NEARBY_QUARTERS,
                "minimum_gain_eur": MIN_GAIN_EUR}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("Frozen settings must match the development version")
    elif not args.examples:
        raise ValueError("Development requires the audited reference bid and forecast ledger")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, history_audit = calibration_history(study)
    decisions = []
    paths = {}
    if development:
        examples = pd.read_csv(args.examples, parse_dates=["date"])
        if not examples["market"].eq(ROOT).all() or not examples["date"].between(START, DESIGN_END).all():
            raise ValueError("Expected the March–April IDA2 ledger")
        diagnostics = reference_fill_diagnostics(examples, study.battery)
        atomic_write(args.output / "reference_inventory.csv", diagnostics.to_csv(index=False).encode())

    def options_for_day(policy, day, _index, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        rows, estimates, (depth, _, _) = stage
        if day not in paths:
            paths[day] = price_and_depth(day, rows["gate"].iat[0], rows["da_price"].to_numpy(), estimates,
                                         depth, rows["quarter"].to_numpy(), history, PATH_COUNT)
        scenarios, release = paths[day]
        if scenarios is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, delivery, position, offered, limits):
            choice, audit = select_order(study, delivery, position, battery, stage, scenarios, offered, limits, policy == POLICIES[1])
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **release, **audit})
            return choice

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "fill_history": history_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "examples", "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
