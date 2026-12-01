"""Refine IDA2 orders using their predicted ordinary charge recovery."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_activation import recovery_soc_bounds
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_execution_calibration import calibration_history, price_and_depth
from experiments.ida2_paired_cycles import code_fingerprint as pair_fingerprint, net_for_charge, physical_cost, safe_leg_caps, select_pair


ROOT = Market.IDA2
POLICY = "recovery_aware_quantity_search"
PATH_COUNT = 32
SWEEPS = 2
MIN_GAIN_EUR = 1.50
RECOVERY_MARGIN_MWH = .05
SIZE_LEVELS = (.25, .50, .75, 1.)
TAIL = .10


def code_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode() + pair_fingerprint().encode()).hexdigest()


def ordinary_delivery(net, battery, recovery):
    """Replay the ordinary latest-feasible correction for a batch of positions."""
    state = battery.initial_soc_mwh + np.cumsum(charge_change(net, battery), axis=-1)
    last = net.shape[-1] - 1
    bounds = np.asarray([recovery_soc_bounds(battery, (last - t) / 4.) for t in range(recovery, last + 1)])
    if not len(bounds):
        return net.copy()
    before = state[..., recovery - 1:recovery] if recovery else np.full((*net.shape[:-1], 1), battery.initial_soc_mwh)
    corrected = np.clip(state[..., recovery:], bounds[:, 0], bounds[:, 1])
    physical = net.copy()
    physical[..., recovery:] = net_for_charge(np.diff(np.concatenate((before, corrected), axis=-1), axis=-1), battery)
    return physical


def batch_value(study, position, battery, recovery, anchor, premium, quotes, paths, offers):
    limit = np.where(offers > 0., quotes[1], np.where(offers < 0., quotes[0], np.nan))
    price = paths.prices[None, :, :]
    depth = paths.opposing_volume_mw
    fills = clear_bids(offers[:, None, :], limit[:, None, :], price, depth[..., 1], depth[..., 0], .25, study.auction)
    nominal = position + fills
    physical = ordinary_delivery(nominal, battery, recovery)
    deviation = physical - nominal
    auction = fills * price - np.abs(fills) * study.auction.fee_eur_mwh
    auction -= np.maximum(fills, 0.) * study.costs.sale_tax(price, ROOT)
    imbalance = deviation * np.where(deviation > 0., anchor - premium[1], anchor + premium[0])
    delivery = physical_cost(physical, study.costs, 0.) + study.auction.final_import_fee_eur_mwh * np.maximum(0., -nominal)
    net = (auction + imbalance - delivery).sum(axis=-1)
    tail = len(paths.prices) * TAIL
    tail_weights = np.clip(tail - np.arange(len(paths.prices)), 0., 1.) / tail
    risk = study.settings["risk_weight"]
    utility = (1. - risk) * net.mean(axis=-1) + risk * (np.sort(net, axis=-1) @ tail_weights)
    volume = np.abs(deviation).sum(axis=-1).mean(axis=-1)
    return utility, volume


def nearby_sizes(position, offered, caps, battery, recovery):
    for sign, limits in ((-1, caps[0]), (1, caps[1])):
        for t in np.flatnonzero(limits > 0.):
            options = {0, *[int(np.floor(limits[t] * ratio / LOT_MWH + 1e-8)) for ratio in SIZE_LEVELS]}
            for count in sorted(options):
                proposed = sign * 4. * LOT_MWH * count
                if proposed == offered[t]:
                    continue
                revised = offered.copy()
                revised[t] = proposed
                if robust_portfolio(position, revised, battery, recovery):
                    yield revised


def choose_order(study, timeline, position, battery, stage, paths, offered, limits):
    rows, estimates, (depth, premium, _) = stage
    if not rows.index.equals(timeline):
        raise ValueError("IDA2 search requires the complete delivery timeline")
    recovery = recovery_index(timeline)
    anchor = rows["da_price"].to_numpy()
    quotes = auction_quote_limits(estimates, study.auction)
    limits_mw = np.asarray(submitted_caps(depth, battery, study.auction))
    caps = safe_leg_caps(position, limits_mw / 4., battery, recovery)
    pair, _ = select_pair(study, timeline, position, battery, stage, paths, offered, limits)
    start = np.vstack((offered, np.zeros(len(offered)), pair[0]))
    value, repair = batch_value(study, position, battery, recovery, anchor, premium, quotes, paths, start)
    permitted = repair[0] + RECOVERY_MARGIN_MWH
    best = int(np.argmax(np.where(repair <= permitted, value, -np.inf)))
    current, best_value, best_repair = start[best], float(value[best]), float(repair[best])
    examined = 3
    for _ in range(SWEEPS):
        updates = list(nearby_sizes(position, current, caps, battery, recovery))
        if not updates:
            break
        candidates = np.unique(np.asarray(updates), axis=0)
        examined += len(candidates)
        for offset in range(0, len(candidates), 96):
            subset = candidates[offset:offset + 96]
            improvement, need = batch_value(study, position, battery, recovery, anchor, premium, quotes, paths, subset)
            index = np.argmax(np.where(need <= permitted, improvement, -np.inf))
            if need[index] <= permitted and improvement[index] > best_value + .02:
                current, best_value, best_repair = subset[index], float(improvement[index]), float(need[index])
    gain = best_value - value[0]
    audit = {"action": "current", "forecast_gain_eur": float(gain), "examined": examined,
             "original_recovery_mwh": float(repair[0]), "chosen_recovery_mwh": best_repair}
    if gain <= MIN_GAIN_EUR:
        return (offered, limits), audit
    audit["action"] = "revise"
    return (current, np.where(current > 0., quotes[1], np.where(current < 0., quotes[0], np.nan))), audit


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policy": POLICY, "code_sha256": code_fingerprint(),
                "paths": PATH_COUNT, "sweeps": SWEEPS, "recovery_margin_mwh": RECOVERY_MARGIN_MWH,
                "minimum_forecast_gain_eur": MIN_GAIN_EUR}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("Historical replay must match the development selection")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, history_audit = calibration_history(study)
    decisions = []

    def options_for_day(_policy, day, _i, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        rows, estimates, (depth, _, _) = stage
        paths, release = price_and_depth(day, rows["gate"].iat[0], rows["da_price"].to_numpy(), estimates,
                                         depth, rows["quarter"].to_numpy(), history, PATH_COUNT)
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, delivery, position, offered, limits):
            result, audit = choose_order(study, delivery, position, battery, stage, paths, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), **release, **audit})
            return result

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, (POLICY,), options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "targets": target_checks(metrics[POLICY]) if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "fill_history": history_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    row = metrics[POLICY]
    print(f"{POLICY}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in (*MARKET_INPUT_DEFAULTS, "benchmark", "selection"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
