"""Forecast fill sizes at possible IDA2 destinations and replay the resulting bids."""

import argparse
import re
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import (
    LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT, code_fingerprint as buyback_fingerprint,
    earlier_buyback_shift, move_or_trim_order,
)
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_market_prints import earlier_prints
from experiments.ida2_recourse import recourse_inputs


CHOICES = ("reroute_with_earlier_ida2_prices", "review_with_earlier_ida2_prices")
KEEP_ON_SKIP = "keep_on_skip_with_earlier_ida2_prices"
HISTORY_START = (pd.Timestamp(START) - pd.Timedelta(days=70)).strftime("%Y-%m-%d")
MOVE = re.compile(r"(\S+) ([+-]\d+\.\d+) -> ([+-]\d+\.\d+) MW")


def code_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode() + buyback_fingerprint().encode()).hexdigest()


def read_moves(path):
    ledger = pd.read_csv(path, usecols=["date", "action", "order_changes"])
    if not ledger["date"].between(START, DESIGN_END).all():
        raise ValueError("Use the development order menu")
    rows = []
    for row in ledger.loc[ledger["action"].eq("move")].itertuples(index=False):
        parts = MOVE.findall(row.order_changes)
        destination = [(stamp, float(after)) for stamp, before, after in parts if float(before) == 0. and float(after) != 0.]
        if len(parts) != 2 or len(destination) != 1:
            raise ValueError("Each move must have one empty destination")
        stamp, offered = destination[0]
        rows.append((pd.Timestamp(row.date), pd.Timestamp(stamp), offered))
    return pd.DataFrame(rows, columns=["date", "delivery_utc", "offered_mw"])


def estimate_fill(paths, location, offered, quotes, auction):
    price = paths.prices[:, location]
    depth = paths.opposing_volume_mw[:, location]
    fills = np.abs(clear_bids(offered, quotes, price, depth[..., 1], depth[..., 0], .25, auction))
    return fills.mean(axis=0), (fills > 0.).mean(axis=0)


def candidate_forecasts(study, stage, moves, original, revised, observed):
    rows, quantiles, _ = stage
    location = rows.index.get_indexer(moves["delivery_utc"])
    if (location < 0).any():
        raise ValueError("The movement audit and forecast must share the same delivery quarters")
    released = rows["ida_published_at"].notna().to_numpy()[location]
    cleared = rows["ida_status"].eq("cleared").to_numpy()[location] & released
    if not cleared.any():
        return moves.iloc[:0]
    moves = moves.loc[cleared].copy()
    location = location[cleared]
    offered = moves["offered_mw"].to_numpy()
    buy, sell = auction_quote_limits(quantiles, study.auction)
    quotes = np.where(offered > 0., sell[location], buy[location])
    confirm = rows.iloc[location]
    fills = clear_bids(offered, quotes, confirm["ida_price"].to_numpy(), confirm["ida_buy_volume"].to_numpy(),
                      confirm["ida_sell_volume"].to_numpy(), .25, study.auction)
    moves["actual_mwh"] = np.abs(fills)
    moves["actual_fill"] = fills != 0.
    moves["trade_signal"] = observed[location]
    moves["fixed_quote_eur_mwh"] = quotes
    for name, simulation in (("original", original), ("earlier_prices", revised)):
        moves[f"{name}_mwh"], moves[f"{name}_probability"] = estimate_fill(simulation, location, offered, quotes, study.auction)
    return moves


def errors(frame):
    summary = {"moves": len(frame), "days": int(frame["date"].nunique())}
    if not len(frame):
        return summary
    return {**summary, **{name: {"mwh_error": float(frame[f"{name}_mwh"].sub(frame["actual_mwh"]).abs().mean()),
                                 "fill_probability_error": float(frame[f"{name}_probability"].sub(frame["actual_fill"]).pow(2).mean())}
                         for name in ("original", "earlier_prices")}}


def prepare_paths(history, stage, future, snapshot):
    stages = {ROOT: stage, LATER: future}
    paths = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
    if paths is None:
        return None
    pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)[LATER]
    base = paths[ROOT]
    shift = earlier_buyback_shift(stage, snapshot, from_quarter=0)
    timeline, _, _, earlier = snapshot
    observed = np.isin(timeline.get_indexer(stage[0].index), earlier)
    future_shift = earlier_buyback_shift(future, snapshot)
    updated = {ROOT: replace(base, prices=base.prices + shift), LATER: replace(paths[LATER], prices=paths[LATER].prices + future_shift)}
    return updated, replace(pool, prices=pool.prices + future_shift), base, observed


def keep_if_withdrawn(original, revised, audit):
    if audit["choice"] != "skip":
        return revised, audit
    updated = {**audit, "choice": "current", "rejected_skip_gain_eur": audit["forecast_gain_eur"],
               "forecast_gain_eur": 0., "selected_recovery_mwh": audit["reference_recovery_mwh"]}
    updated.pop("changed_orders", None)
    return original, updated


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies), "paths": PATHS,
                "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH, "minimum_gain_eur": MIN_GAIN_EUR,
                "scenario_history_start": HISTORY_START,
                "code_sha256": code_fingerprint(), "print_archive_sha256": [fingerprint(p) for p in args.print_archives]}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark
                and read_json(args.selection) == settings and args.moves is None and not args.screen_only):
            raise ValueError("Historical evaluation requires a frozen rule and the linked benchmark")
    if args.screen_only and not args.moves:
        raise ValueError("The forecast screen requires the audited development moves")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    # Keep the scenario history anchored at the same date for every replay window.
    scenario_study = replace(study, dates=pd.date_range(START, study.dates[-1]))
    history, forwards, history_audit = recourse_inputs(scenario_study)
    tape, tape_audit = earlier_prints(study, args.print_archives)
    prepared, decisions = {}, []
    for day in study.dates:
        stage, future = study.stages[ROOT][day], forwards.get(day)
        if stage[2] is None or future is None or future[2] is None:
            continue
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
            raise ValueError("Both forecasts must be available before IDA2")
        snapshot = tape.get(day, {}).get("wide")
        if snapshot is not None:
            paths = prepare_paths(history, stage, future, snapshot)
            if paths is not None:
                prepared[day] = paths
    if args.moves:
        ledger = read_moves(args.moves)
        compared = []
        for day, rows in ledger.groupby("date"):
            if day in prepared:
                current, _, original, observed = prepared[day]
                compared.append(candidate_forecasts(study, study.stages[ROOT][day], rows, original, current[ROOT], observed))
        if not compared:
            raise ValueError("No archived moves overlap earlier trade data and later verified fills")
        data = pd.concat(compared, ignore_index=True)
        compare = {"available": errors(data), "with_trade_signal": errors(data.loc[data["trade_signal"]]),
                   "signal_by_month": {month: errors(rows) for month, rows in data.loc[data["trade_signal"]].groupby(data["date"].dt.strftime("%Y-%m"))}}
        write_json(args.output / "execution_screen.json", {**settings, "comparison": compare, "move_ledger_sha256": fingerprint(args.moves)})
        atomic_write(args.output / "execution_screen.csv", data.to_csv(index=False).encode())
        print(compare, flush=True)
    if args.screen_only:
        return

    def options(policy, day, _i, stage):
        if day not in prepared:
            return {"auction_scenario_policy": auction_paths}
        paths, pool, _, observed = prepared[day]
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            updated, audit = move_or_trim_order(study, delivery, position, battery, stage, forwards[day], paths, pool,
                                               offered, limits, moves_only=policy == CHOICES[0])
            if policy == KEEP_ON_SKIP:
                updated, audit = keep_if_withdrawn((offered, limits), updated, audit)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "trade_observed_quarters": int(observed.sum()), **audit})
            return updated

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    benchmark = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, benchmark)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": benchmark, "results": metrics, "selection": settings,
               "historical_live_receipt_verified": False,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": history_audit, "earlier_trade_cutoffs": tape_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "moves", "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", choices=(*CHOICES, KEEP_ON_SKIP), nargs="+", default=list(CHOICES))
    parser.add_argument("--screen-only", action="store_true")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
