"""Use the direction of timestamped trades to refine the earlier IDA2 price signal."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.rolling_continuous import LOOKBACK, archive_days, price_snapshot, read_tape
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_learning_replay import code_fingerprint as print_fingerprint
from experiments.ida2_market_prints import ARRIVAL_BUFFER, merge_tapes, price_change


ROOT = Market.IDA2
POLICIES = ("one_hour_reference", "recent_trade_movement", "fitted_trade_movement")
RECENT = pd.Timedelta(minutes=25)
MIN_TRAINING_DAYS = 12
PENALTY = 110.
MAX_MOVE = 15.


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + print_fingerprint().encode()).hexdigest()


def trade_movement(tape, timeline, cutoff, short):
    features = np.zeros((len(timeline), 3))
    for period, (stamps, price, mw) in tape.items():
        bounds = [cutoff - LOOKBACK, cutoff - RECENT, cutoff]
        older, recent, stop = np.searchsorted(stamps, [stamp.value for stamp in bounds], side="left")
        # Compare two distinct intervals with enough quotes to reduce single-print noise.
        if recent - older < 2 or stop - recent < 2:
            continue
        before, now = slice(older, recent), slice(recent, stop)
        early_price = np.average(price[before], weights=mw[before])
        latest_price = np.average(price[now], weights=mw[now])
        freshest_minutes = (cutoff.value - stamps[stop - 1]) / 60e9
        volume = min(mw[before].sum(), mw[now].sum())
        strength = min(1., volume / 1.5) * np.exp(-freshest_minutes / 25.)
        features[period] = (np.clip(latest_price - early_price, -MAX_MOVE, MAX_MOVE),
                            np.clip(latest_price - short[period], -MAX_MOVE, MAX_MOVE), strength)
    return features


def earlier_tape(study, paths):
    result, audits = {}, []
    with ExitStack() as stack:
        sessions = {}
        for path in paths:
            archive = stack.enter_context(ZipFile(path))
            for date, member in archive_days(archive).items():
                old = sessions.get(date)
                if old is None or int(member.rsplit(".", 1)[1]) > int(old[1].rsplit(".", 1)[1]):
                    sessions[date] = archive, member
        for day in study.dates:
            previous = day - pd.Timedelta(days=1)
            sources = [sessions[d] for d in (previous, day) if d in sessions]
            if not sources:
                continue
            timeline = pd.DatetimeIndex(study.sessions[day]["delivery_utc"])
            gate = pd.Timestamp(ROOT.auction_gate(day.date())).tz_convert("UTC")
            cutoff = gate - ARRIVAL_BUFFER
            if len(sources) == 2 and sources[0][0] is sources[1][0]:
                tape, _ = read_tape(sources[1][0], sources[1][1], timeline, prior_session=sources[0][1])
            else:
                tape = merge_tapes([read_tape(book, member, timeline)[0] for book, member in sources])
            estimates, depth, stamps = price_snapshot(tape, np.zeros(len(timeline)), np.ones(len(timeline), dtype=bool),
                                                     cutoff, use_recent=True)
            if not stamps:
                continue
            if max(stamps.values()) >= cutoff:
                raise ValueError(f"{day:%Y-%m-%d}: trade timestamps include the trading cutoff")
            movement = trade_movement(tape, timeline, cutoff, estimates[:, 4])
            result[day] = timeline, estimates[:, 4], depth[:, 0], np.array(sorted(stamps)), movement
            audits.append({"date": day.strftime("%Y-%m-%d"), "cutoff_utc": cutoff.isoformat(),
                           "latest_trade_utc": max(stamps.values()).isoformat(), "quoted_quarters": len(stamps),
                           "trajectory_quarters": int(np.count_nonzero(movement[:, 2]))})
    return result, audits


def inputs_for_stage(stage, record):
    rows, estimates, _ = stage
    timeline, prices, depth, available, movement = record
    order = timeline.get_indexer(rows.index)
    if (order < 0).any():
        raise ValueError("Earlier trades must align with the IDA2 delivery clock")
    known = np.flatnonzero(np.isin(order, available))
    median = estimates[:, 4]
    original = price_change(median, prices[order], depth[order], known, True)
    move, latest, strength = movement[order].T
    # Estimate a change on the existing hourly signal only when each side of the window was observed.
    feature = np.column_stack((move / 10., latest / 10., move / 10. * (rows["quarter"].to_numpy() >= 80),
                               move / 10. * np.clip((estimates[:, 6] - estimates[:, 2]) / 35. - 1., -1., 2.)))
    return original, feature * strength[:, None], (move, latest, strength)


def training_material(study, prices):
    records = []
    for day, snapshot in prices.items():
        stage = study.stages[ROOT][day]
        if stage[2] is None:
            continue
        rows, estimates, _ = stage
        baseline, design, (_, _, strength) = inputs_for_stage(stage, snapshot)
        actual = rows["ida_price"].to_numpy()
        published = rows["ida_published_at"]
        usable = (strength > 0.) & published.notna().to_numpy() & np.isfinite(actual) & rows["ida_status"].eq("cleared").to_numpy()
        if usable.any():
            residual = actual[usable] - (estimates[:, 4] + baseline)[usable]
            records.append((day, published.iloc[np.flatnonzero(usable)].max(), rows["quarter"].to_numpy()[usable],
                            design[usable], residual))
    return records


def fit_before(material, day):
    gate = pd.Timestamp(ROOT.auction_gate(day.date()))
    previous = [entry for entry in material if entry[0] < day and entry[1] < gate]
    if len(previous) < MIN_TRAINING_DAYS:
        return None
    inputs = np.vstack([entry[3] for entry in previous])
    target = np.concatenate([entry[4] for entry in previous])
    weight = np.concatenate([1. + 2. * (entry[2] >= 80) for entry in previous]) ** .5
    weighted = inputs * weight[:, None]
    coefficients = np.linalg.solve(weighted.T @ weighted + PENALTY * np.eye(inputs.shape[1]),
                                   weighted.T @ (np.clip(target, -30., 30.) * weight))
    return {"days": len(previous), "latest_issue_utc": max(row[1] for row in previous).isoformat(),
            "coefficients": coefficients.tolist()}


def trajectory_shift(policy, data, model):
    original, predictors, (move, recent, strength) = data
    if policy == POLICIES[0]:
        return original
    if policy == POLICIES[1]:
        return original + (.35 * recent + .20 * move) * strength
    if model is not None:
        correction = predictors @ np.asarray(model["coefficients"])
        return original + np.clip(correction, -MAX_MOVE, MAX_MOVE)
    return original


def diagnostics(study, prints, models):
    errors = {p: [] for p in POLICIES}
    for day, snapshot in prints.items():
        stage = study.stages[ROOT][day]
        if stage[2] is None:
            continue
        rows, estimates, _ = stage
        data = inputs_for_stage(stage, snapshot)
        track = data[-1][-1] > 0.
        actual = rows["ida_price"].to_numpy()
        valid = track & (rows["quarter"].to_numpy() >= 80) & np.isfinite(actual) & rows["ida_published_at"].notna().to_numpy()
        valid &= rows["ida_status"].eq("cleared").to_numpy()
        for name in POLICIES:
            shift = trajectory_shift(name, data, models[day])
            errors[name].extend(np.abs(actual[valid] - estimates[:, 4][valid] - shift[valid]))
    return {p: {"quarters": len(v), "mae_eur_mwh": float(np.mean(v)) if v else None} for p, v in errors.items()}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "recent_window_minutes": RECENT.total_seconds() / 60., "price_cap_eur_mwh": MAX_MOVE,
                "archive_sha256": [fingerprint(path) for path in args.print_archives]}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        selection = read_json(args.selection)
        if any(selection.get(key) != value for key, value in settings.items()):
            raise ValueError("The frozen selection must match the code and chosen raw trade archives")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    prices, quote_audit = earlier_tape(study, args.print_archives)
    diagnostics_result = {}
    if development:
        material = training_material(study, prices)
        models = {day: fit_before(material, day) for day in study.dates}
        selection = {**settings, "fit": fit_before(material, pd.Timestamp(PRIMARY_DATES[0]))}
        diagnostics_result = diagnostics(study, prices, models)

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None or day not in prices:
            return {"auction_scenario_policy": auction_paths}
        fitted = models[day] if development else selection["fit"]
        stage_data = inputs_for_stage(stage, prices[day])
        shift = trajectory_shift(policy, stage_data, fitted)

        def scenarios(market, timeline, position, anchor, estimates, volume, issued):
            if market == ROOT:
                median = estimates[:, 4]
                return median + shift + .25 * (issued - median) * (shift != 0.)
            return auction_paths(market, timeline, position, anchor, estimates, volume, issued)

        return {"auction_scenario_policy": scenarios}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selection, "price_diagnostics": diagnostics_result,
               "historical_live_receipt_verified": False,
               "targets": {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "trade_cutoffs": quote_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--print-archives", type=Path, required=True, nargs="+")
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
