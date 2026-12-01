"""Compare paired and independent recovery prices on identical IDA2 scenarios."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_scenario_paths import collect_history, gate_market_forecast, gate_signals
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT, earlier_buyback_shift, move_or_trim_order
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_fill_balance import order_menu
from experiments.ida2_market_prints import earlier_prints
from experiments.ida2_move_execution import HISTORY_START, keep_if_withdrawn, prepare_paths
from experiments.ida2_recovery_risk import (
    LOOKBACK_DAYS, RECOVERY_QUARTERS, cash_under_prices, code_fingerprint as risk_fingerprint,
    risk_adjusted_gain, settlement_exposure, spread_library,
)
from experiments.ida2_recovery_signal import PUBLICATION_BUFFER_DAYS, published_context


POLICIES = ("guard_with_crossed_recovery_paths", "guard_with_same_day_recovery_paths")
RANK_POLICIES = ("rank_with_crossed_recovery_paths", "rank_with_same_day_recovery_paths")
MIN_HISTORY_DAYS = 10
UNCONDITIONAL_WEIGHT = .15


def code_fingerprint():
    source = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(source + risk_fingerprint().encode()).hexdigest()


def history_and_forecast(study, end):
    settings = {**study.settings, "test_start": HISTORY_START, "test_end": end}
    prepared = {market: prepare_auction_forecast(*study.market_inputs, market, study.imbalance, settings, as_of=ROOT)
                for market in (ROOT, LATER)}
    stages = {market: make_auction_stages(forecasts, 1) for market, forecasts in prepared.items()}
    dates, history = collect_history(ROOT, stages)
    audit = {market.value: item[-1]["published_history"] for market, item in prepared.items()}
    return pd.to_datetime(dates), history, stages[LATER], audit


def eligible_rows(day, gate, dates, history, settlements):
    earliest = day - pd.Timedelta(days=LOOKBACK_DAYS)
    latest = day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)
    complete = dates.isin(settlements.index)
    return np.flatnonzero(complete & (dates >= earliest) & (dates <= latest) & (history.available_at < gate))


def sample_rows(history, rows, signals, gate):
    candidates = history.signals[rows]
    known = np.isfinite(signals) & np.isfinite(candidates).all(axis=0)
    weights = None
    if known.any():
        low, high = np.quantile(candidates[:, known], [.25, .75], axis=0)
        distance = (((candidates[:, known] - signals[known]) / np.maximum(high - low, .05)) ** 2).mean(axis=1)
        affinity = np.exp(-.5 * (distance - distance.min()))
        weights = (1. - UNCONDITIONAL_WEIGHT) * affinity / affinity.sum() + UNCONDITIONAL_WEIGHT / len(rows)
    return np.random.default_rng(gate.value + 173).choice(rows, PATHS, replace=True, p=weights)


def matched_auction_paths(history, indices, stage, later, snapshot):
    paths = {}
    for market, forecast, start_quarter in ((ROOT, stage, 0), (LATER, later, 80)):
        curves = gate_market_forecast(forecast)
        ranks = history.ranks[market][indices][:, curves.quarter]
        ratios = history.opposing_volume_ratios[market][indices][:, curves.quarter]
        prices = np.column_stack([np.interp(ranks[:, i], curves.probabilities, curve)
                                  for i, curve in enumerate(curves.prices)])
        prices += earlier_buyback_shift(forecast, snapshot, from_quarter=start_quarter)
        paths[market] = AuctionScenarios(prices, ratios * curves.opposing_volume_mw[None, :, :])
    return paths


def matched_spread_prices(stage, recovery, spreads):
    rows = stage[0]
    indices = rows["quarter"].to_numpy()[recovery:] - RECOVERY_QUARTERS[0]
    if (indices < 0).any() or (indices >= len(RECOVERY_QUARTERS)).any():
        raise ValueError("The historical settlement path must cover the operational recovery window")
    anchor = rows["da_price"].to_numpy()[recovery:]
    price = anchor + spreads[:, :, indices]
    return price[:, 0], price[:, 1]


def price_scores(base, revised, up, down, risk_weight):
    base_cash, base_adjustment = base
    trim_cash, trim_adjustment = revised
    if up.shape != down.shape or len(base_cash) != len(trim_cash) or len(base_cash) != len(up):
        raise ValueError("Every auction path needs one matching recovery-price path")
    gain = cash_under_prices(trim_cash, trim_adjustment, up, down) - cash_under_prices(base_cash, base_adjustment, up, down)
    # The diagonal keeps each auction path with its own day's settlement prices.
    # The full product gives both sides exactly the same marginal samples.
    crossed = risk_adjusted_gain(gain, np.full(len(gain), 1. / len(gain)), risk_weight)
    paired = risk_adjusted_gain(np.diag(gain)[:, None], np.ones(1), risk_weight)
    return crossed, paired


def review_trim(study, delivery, position, battery, stage, later, original_paths, joint, policy, offered, limits):
    paths, pool, _, _ = original_paths
    current = offered, limits
    proposed, audit = move_or_trim_order(study, delivery, position, battery, stage, later, paths, pool, *current)
    proposed, audit = keep_if_withdrawn(current, proposed, audit)
    if audit["choice"] != "trim" or joint is None:
        return proposed, audit
    matched, spreads = joint
    recovery = recovery_index(delivery)
    up, down = matched_spread_prices(stage, recovery, spreads)
    inputs = study, position, battery, recovery, stage, later, matched, pool
    cache = {}
    base = settlement_exposure(*inputs, *current, cache)
    revision = settlement_exposure(*inputs, *proposed, cache)
    crossed, paired = price_scores(base, revision, up, down, study.settings["risk_weight"])
    audit.update(crossed_gain_eur=crossed, same_day_gain_eur=paired)
    passes = crossed > MIN_GAIN_EUR if policy == POLICIES[0] else paired > MIN_GAIN_EUR
    if passes:
        return proposed, audit
    audit.update(choice="current", rejected_trim=True, forecast_gain_eur=0.,
                 selected_recovery_mwh=audit["reference_recovery_mwh"])
    audit.pop("changed_orders", None)
    return current, audit


def rank_orders(study, delivery, position, battery, stage, later, original_paths, joint, policy, offered, limits):
    original = offered, limits
    if joint is None:
        candidate, audit = move_or_trim_order(study, delivery, position, battery, stage, later, *original_paths[:2], *original)
        return keep_if_withdrawn(original, candidate, audit)
    matched, spreads = joint
    recovery = recovery_index(delivery)
    up, down = matched_spread_prices(stage, recovery, spreads)
    _, estimate, (depth, _, _) = stage
    cap_mw = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(estimate, study.auction))
    pool = original_paths[1]
    inputs = study, position, battery, recovery, stage, later, matched, pool
    cache = {}
    base = settlement_exposure(*inputs, *original, cache)
    base_recovery = float(np.abs(base[1]).sum(axis=1).mean())
    choice, best = original, MIN_GAIN_EUR
    audit = {"choice": "current", "alternatives": 0, "forecast_gain_eur": 0.,
             "reference_recovery_mwh": base_recovery, "selected_recovery_mwh": base_recovery}
    for action, volume, price in order_menu(offered, limits, delivery, position, cap_mw, quotes, battery, True):
        if action == "current":
            continue
        audit["alternatives"] += 1
        outcome = settlement_exposure(*inputs, volume, price, cache)
        adjustment = float(np.abs(outcome[1]).sum(axis=1).mean())
        if adjustment > base_recovery + MAX_EXTRA_RECOVERY_MWH:
            continue
        crossed, paired = price_scores(base, outcome, up, down, study.settings["risk_weight"])
        gain = crossed if policy == RANK_POLICIES[0] else paired
        if gain > best:
            best, choice = gain, (volume, price)
            audit.update(choice=action, forecast_gain_eur=gain, selected_recovery_mwh=adjustment,
                         crossed_gain_eur=crossed, same_day_gain_eur=paired)
    changed = np.flatnonzero(choice[0] != offered)
    if len(changed):
        audit["changed_orders"] = ", ".join(f"{delivery[i].isoformat()} {offered[i]:+.1f} -> {choice[0][i]:+.1f} MW" for i in changed)
    return keep_if_withdrawn(original, choice, audit)


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies), "paths": PATHS,
                "minimum_joint_days": MIN_HISTORY_DAYS, "minimum_gain_eur": MIN_GAIN_EUR,
                "scenario_history_start": HISTORY_START, "settlement_lookback_days": LOOKBACK_DAYS,
                "settlement_publication_buffer_days": PUBLICATION_BUFFER_DAYS, "code_sha256": code_fingerprint(),
                "print_archive_sha256": [fingerprint(p) for p in args.print_archives]}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark
                and read_json(args.selection) == settings):
            raise ValueError("Historical evaluation requires a frozen rule and the linked benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    dates, history, forecasts, forecast_audit = history_and_forecast(study, args.end)
    tape, tape_audit = earlier_prints(study, args.print_archives)
    _, panel = published_context(study.market_inputs[0], args.end)
    settlements = spread_library(panel, study.market_inputs[1])
    prepared, decisions = {}, []

    def options(policy, day, _i, stage):
        future = forecasts.get(day)
        snapshot = tape.get(day, {}).get("wide")
        if stage[2] is None or future is None or future[2] is None or snapshot is None:
            return {"auction_scenario_policy": auction_paths}
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
            raise ValueError("Both forecasts must be available before IDA2")
        if day not in prepared:
            paths = prepare_paths(history, stage, future, snapshot)
            eligible = eligible_rows(day, gate, dates, history, settlements)
            joint, audit = None, {"joint_history_days": len(eligible)}
            if paths is not None and len(eligible) >= MIN_HISTORY_DAYS:
                indices = sample_rows(history, eligible, gate_signals(stage), gate)
                selected = dates[indices]
                spreads = settlements.loc[selected].to_numpy().reshape(len(indices), 2, len(RECOVERY_QUARTERS))
                joint = matched_auction_paths(history, indices, stage, future, snapshot), spreads
                audit.update(latest_settlement_day=selected.max().strftime("%Y-%m-%d"),
                             latest_auction_issue_utc=history.available_at[indices].max().isoformat(),
                             source_delivery_days=selected.strftime("%Y-%m-%d").tolist())
            prepared[day] = paths, joint, audit
        paths, joint, source = prepared[day]
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            choose = rank_orders if policy in RANK_POLICIES else review_trim
            revised, audit = choose(study, delivery, position, battery, stage, future, paths, joint, policy, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **source, **audit})
            return revised

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": forecast_audit, "earlier_trade_cutoffs": tape_audit})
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
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", choices=(*POLICIES, *RANK_POLICIES), nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
