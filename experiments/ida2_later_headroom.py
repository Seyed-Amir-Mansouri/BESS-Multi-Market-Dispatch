"""Reserve feasible charge and power for forecast IDA3 orders at the IDA2 gate."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_stack import auction_order, make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases


POLICIES = ("reserve_later", "reserve_and_reroute")
RESERVE_FRACTION = .65
FORWARD_PATHS = 12


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + replay_fingerprint().encode()).hexdigest()


def fits_both_offers(position, now, later, battery, recovery):
    """Protect independently filled directions even when offers offset each other."""
    import_power, export_power = battery.import_mw / 4., battery.export_mw / 4.
    low = position + (np.minimum(now, 0.) + np.minimum(later, 0.)) / 4.
    high = position + (np.maximum(now, 0.) + np.maximum(later, 0.)) / 4.
    if low.min() < -import_power - 1e-7 or high.max() > export_power + 1e-7:
        return False
    # Net export is decreasing in SOC so these paths bound any partial fills.
    upper = battery.initial_soc_mwh + np.cumsum(charge_change(low, battery))
    lower = battery.initial_soc_mwh + np.cumsum(charge_change(high, battery))
    target = battery.target_soc_mwh
    if (lower.min() < -1e-7 or upper.max() > battery.usable_mwh + 1e-7
            or lower[-1] < target - TOLERANCE_MWH - 1e-7 or upper[-1] > target + TOLERANCE_MWH + 1e-7):
        return False
    duration = (len(position) - recovery) / 4.
    return recovery == 0 or (
        lower[recovery - 1] >= target - duration * battery.import_mw * battery.charge_efficiency - 1e-7
        and upper[recovery - 1] <= target + duration * battery.export_mw / battery.discharge_efficiency + 1e-7)


def preserve_headroom(position, offered, reserved, battery, recovery):
    if fits_both_offers(position, offered, reserved, battery, recovery):
        return offered
    if not fits_both_offers(position, np.zeros_like(offered), reserved, battery, recovery):
        raise ValueError("The reserved portfolio must be independently feasible")
    low, high = 0., 1.
    for _ in range(16):
        step = (low + high) / 2.
        rounded = np.sign(offered) * np.floor(np.abs(offered) * step * 10. + 1e-7) / 10.
        if fits_both_offers(position, rounded, reserved, battery, recovery):
            low = step
        else:
            high = step
    return np.sign(offered) * np.floor(np.abs(offered) * low * 10. + 1e-7) / 10.


def forward_stages(study):
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    settings = {**study.settings, "test_start": first, "test_end": last}
    prepared = prepare_auction_forecast(*study.market_inputs, Market.IDA3, study.imbalance, settings, as_of=Market.IDA2)
    stages = make_auction_stages(prepared, FORWARD_PATHS)
    for day, (rows, _, _) in stages.items():
        root_gate = study.stages[Market.IDA2][day][0]["gate"].iat[0]
        if not rows["gate"].eq(root_gate).all() or "ida2_known_spread" in rows:
            raise ValueError("The projected IDA3 bids must only use information available at IDA2")
    return stages, prepared[-1]["published_history"]


def headroom_options(study, day, policy, root, future, cache, audit):
    if root[2] is None or future[2] is None:
        return {"auction_scenario_policy": auction_paths}
    control = study.control.loc[day]
    battery = replace(study.battery, initial_soc_mwh=float(control["opening_soc_mwh"]),
                      terminal_soc_mwh=float(control["closing_soc_mwh"]))

    def select(market, timeline, position, offered, limits):
        recovery = recovery_index(timeline)
        settings = (battery, study.costs, study.auction, study.solver, study.settings["risk_weight"], TOLERANCE_MWH)
        if day not in cache:
            later, _ = auction_order(future, timeline, position, *settings, market=Market.IDA3, recovery_start=recovery)
            shrink = np.sign(later) * np.floor(RESERVE_FRACTION * np.abs(later) * 10. + 1e-7) / 10.
            cache[day] = position.copy(), shrink
        base, reserved = cache[day]
        np.testing.assert_array_equal(base, position)
        conflict = not fits_both_offers(position, offered, reserved, battery, recovery)
        picked, chosen_limits = offered, limits
        if conflict:
            if policy == "reserve_and_reroute":
                # The virtual position is used just to propose where else to bid.
                virtual = position + reserved / 4.
                scheduled_dispatch(virtual, np.full(len(virtual), .25), battery, study.solver)
                rows, quantiles, (volume, premiums, _) = root
                virtual_stage = rows, quantiles, (volume, premiums, quantiles[:, 4][None, :])
                reroute, new_limits = auction_order(virtual_stage, timeline, virtual, *settings, market=Market.IDA2, recovery_start=recovery)
                if np.any(reroute):
                    picked, chosen_limits = reroute, new_limits
            picked = preserve_headroom(position, picked, reserved, battery, recovery)
        audit.update(conflict=bool(conflict), reserved_mwh=float(np.abs(reserved).sum() / 4.),
                     original_mwh=float(np.abs(offered).sum() / 4.), revised_mwh=float(np.abs(picked).sum() / 4.),
                     changed=bool(not np.array_equal(offered, picked)))
        return picked, np.where(picked != 0., chosen_limits, np.nan)

    return {"auction_scenario_policy": auction_paths, "auction_order_policies": {Market.IDA2: select}}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    frozen = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
              "reserve_fraction": RESERVE_FRACTION, "forward_paths": FORWARD_PATHS}
    if not development:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or args.selection is None or args.benchmark is None:
            raise ValueError("Later replays require a frozen development selection and matched benchmark")
        if read_json(args.selection) != frozen:
            raise ValueError("The settings must match the frozen development candidate")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    future, forecasts = forward_stages(study)
    cache, decisions = {}, []

    def options_for_day(policy, day, index, stage):
        audit = {"date": day.strftime("%Y-%m-%d"), "policy": policy}
        decisions.append(audit)
        return headroom_options(study, day, policy, stage, future[day], cache, audit)

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": frozen,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {"day_ahead": audit, "ida3_as_of_ida2": forecasts})
    if development:
        write_json(args.output / "development_settings.json", frozen)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
