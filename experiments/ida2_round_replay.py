"""Test earlier round price signals in the fixed four-auction replay."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases
from experiments.ida2_learning_replay import code_fingerprint as print_fingerprint
from experiments.ida2_market_prints import earlier_prints, print_hooks
from experiments.ida2_round_prices import BUFFER, WINDOW, round_calendar


POLICIES = ("round_recent", "round_wide", "round_and_prints")
SHORT_WINDOW = pd.Timedelta(hours=2)


def code_fingerprint():
    source = Path(__file__)
    files = (source, source.with_name("ida2_round_prices.py"))
    value = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(value + replay_fingerprint().encode() + print_fingerprint().encode()).hexdigest()


def source_rounds(path):
    data = pd.read_csv(path, parse_dates=["date"])
    if not data["date"].between(START, HISTORICAL_END).all():
        raise ValueError("Round features must stay inside the historical research dates")
    for column in ("delivery_utc", "round_end_utc", "cutoff_utc", "archive_release_utc"):
        data[column] = pd.to_datetime(data[column], utc=True, format="mixed")
        if data[column].isna().any():
            raise ValueError(f"Round snapshot has an invalid {column} timestamp")
    if not np.isfinite(data["price_eur_mwh"]).all() or data.duplicated(["delivery_utc", "round_end_utc"]).any():
        raise ValueError("Round prices must be finite and unique by contract and round")
    days = {}
    for day, rows in data.groupby("date"):
        calendar = round_calendar(day - pd.Timedelta(days=1))
        cutoff = pd.Timestamp(Market.IDA2.auction_gate(day.date())).tz_convert("UTC") - BUFFER
        if calendar is None:
            raise ValueError(f"{day:%Y-%m-%d}: round prices supplied for an excluded calendar")
        closes, minutes = calendar
        periods = pd.DatetimeIndex(Market.IDA2.eligible_periods(day.date()).values())
        if (not rows["round_end_utc"].eq(rows["round_number"].map(closes)).all() or not rows["round_minutes"].eq(minutes).all()
                or not rows["cutoff_utc"].eq(cutoff).all() or not rows["round_end_utc"].lt(cutoff).all()
                or not rows["round_end_utc"].gt(cutoff - WINDOW).all() or not rows["round_end_utc"].le(rows["archive_release_utc"]).all()
                or not rows["delivery_utc"].isin(periods).all() or rows["source_sha256"].nunique() != 1):
            raise ValueError(f"{day:%Y-%m-%d}: round features do not match the pre-gate schedule")
        rows = rows.assign(age=(cutoff - rows["round_end_utc"]).dt.total_seconds() / 3600.)
        short = rows.loc[rows["round_end_utc"].gt(cutoff - SHORT_WINDOW)].sort_values("round_end_utc")
        newest = short.drop_duplicates("delivery_utc", keep="last").set_index("delivery_utc")
        weight = np.exp(-rows["age"] / 2.)
        totals = rows.assign(weight=weight, weighted=weight * rows["price_eur_mwh"]).groupby("delivery_utc").sum(numeric_only=True)
        days[day] = newest[["price_eur_mwh", "age"]], totals["weighted"] / totals["weight"]
    return days


def recent_shift(median, price, age):
    known = np.isfinite(price) & np.isfinite(age)
    gap = np.where(known, np.clip(price - median, -35., 35.), 0.)
    weight = np.where(known, .70 * np.exp(-age / 5.), 0.)
    kernel = np.array([.1, .2, .4, .2, .1])
    count = np.convolve(known.astype(int), np.ones(len(kernel)), mode="same")
    total = np.convolve(weight, kernel, mode="same")
    near = np.divide(np.convolve(gap * weight, kernel, mode="same"), total, out=np.zeros_like(total), where=count >= 2.)
    return np.where(known, .7 * gap * weight + .25 * near, .4 * near)


def round_hooks(policy, stage, context):
    if context is None or stage[2] is None:
        return {"auction_scenario_policy": auction_paths}
    index = stage[0].index
    newest, wide = context
    price, age = newest.reindex(index).to_numpy().T
    wide_price = wide.reindex(index).to_numpy()

    def paths(market, timeline, position, anchor, estimates, volume, issued):
        if market != Market.IDA2:
            return auction_paths(market, timeline, position, anchor, estimates, volume, issued)
        median = estimates[:, 4]
        if policy == "round_wide":
            correction = np.where(np.isfinite(wide_price), .66 * np.clip(wide_price - median, -35., 35.), 0.)
            return (median + correction)[None, :]
        adjustment = recent_shift(median, price, age)
        return median + adjustment + .25 * (issued - median) * (adjustment != 0.)

    return {"auction_scenario_policy": paths}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    if "round_and_prints" in args.policies and not args.print_archives:
        raise ValueError("Supply the existing print archives for the combined policy")
    settings = {"development_dates": [START, DESIGN_END], "code_sha256": code_fingerprint(), "policies": list(args.policies),
                "print_archives_sha256": [fingerprint(path) for path in args.print_archives],
                "window_hours": WINDOW.total_seconds() / 3600., "cutoff_buffer_minutes": BUFFER.total_seconds() / 60.}
    if not development:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or args.selection is None or args.benchmark is None:
            raise ValueError("Historical evaluation requires a frozen rule and the linked benchmark")
        selected = read_json(args.selection)
        if any(selected.get(key) != value for key, value in settings.items()):
            raise ValueError("The settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    rounds = source_rounds(args.rounds)
    prints, print_audit = earlier_prints(study, args.print_archives) if args.print_archives else ({}, [])
    decisions = []

    def options_for_day(policy, day, index, stage):
        use_prints = policy == "round_and_prints" and "short" in prints.get(day, {})
        signal = rounds.get(day)
        decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy,
                          "input": "print" if use_prints else "rounds" if signal is not None else "reference"})
        if use_prints:
            return print_hooks("print_neighbors", study, day, prints)
        return round_hooks(policy, stage, signal)

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    round_hash = fingerprint(args.rounds)
    if development:
        selected = {**settings, "development_rounds_sha256": round_hash}
        write_json(args.output / "development_settings.json", selected)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selected, "round_prices_sha256": round_hash,
               "historical_live_receipt_verified": False,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {"day_ahead": audit, "intraday_prints": print_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "rounds", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES[:2]))
    parser.add_argument("--print-archives", type=Path, nargs="+", default=[])
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
