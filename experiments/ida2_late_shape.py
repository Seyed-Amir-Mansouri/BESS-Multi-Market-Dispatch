"""Use earlier auction price shapes for the last two IDA2 delivery windows."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_stack import prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases


ROOT = Market.IDA2
POLICIES = ("ida1_shape", "fitted_shape", "fitted_shape_paths")
BLOCKS = (np.arange(80, 88), np.arange(88, 96))
WARMUP = "2026-01-01"
MIN_DAYS = 12
PENALTY = 180.
PRIOR = np.array([.75, 0., 0., 0.])
MAX_CORRECTION = 12.
LEVEL_SHRINK = .25
SHAPE_SHRINK = .65


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + replay_fingerprint().encode()).hexdigest()


def centered(values):
    return values - values.mean(axis=-1, keepdims=True)


def block_design(estimate, da, ida1, width):
    older = centered(ida1 - estimate)
    day_ahead = centered(da - estimate)
    auction_change = np.clip(np.mean(ida1 - da) / 15., -2., 2.)
    scale = np.clip(np.mean(width) / 25. - 1., -1., 2.)
    return np.column_stack((older, day_ahead, older * auction_change, older * scale))


def design_blocks(rows, estimates):
    quarter = rows["quarter"].to_numpy()
    anchor = rows["da_price"].to_numpy()
    ida1 = anchor + rows["ida1_known_spread"].to_numpy()
    blocks = {}
    for block, quarters in enumerate(BLOCKS):
        periods = np.flatnonzero(np.isin(quarter, quarters))
        observed = ida1[periods]
        if not np.array_equal(quarter[periods], quarters) or not np.isfinite(observed).all():
            continue
        prices = estimates[periods]
        inputs = block_design(prices[:, 4], anchor[periods], observed, prices[:, 6] - prices[:, 2])
        if np.isfinite(inputs).all():
            blocks[block] = (periods, inputs)
    return blocks


def training_material(study):
    settings = {**study.settings, "test_start": WARMUP, "test_end": DESIGN_END}
    _, rows, estimates, _, audit = prepare_auction_forecast(*study.market_inputs, ROOT, study.imbalance, settings)
    observations = []
    for day, indices in rows.groupby("date", sort=True).indices.items():
        frame, forecast = rows.iloc[indices], estimates[indices]
        outcomes = frame["ida_price"].to_numpy()
        for block, (loc, design) in design_blocks(frame, forecast).items():
            report = frame["ida_published_at"].iloc[loc]
            if (report.isna().any() or not frame["ida_status"].iloc[loc].eq("cleared").all()
                    or not np.isfinite(outcomes[loc]).all()):
                continue
            observed = outcomes[loc] - forecast[loc, 4]
            observations.append((day, block, report.max(), design, observed))
    return observations, audit["published_history"]


def constrained_shift(design, coefficients):
    shift = centered(design @ coefficients)
    return shift * min(1., MAX_CORRECTION / max(1e-8, np.abs(shift).max()))


def fit_before(observations, day):
    gate = pd.Timestamp(ROOT.auction_gate(day.date()))
    earlier = [row for row in observations if row[0] < day and row[2] < gate]
    days = len({row[0] for row in earlier})
    if days < MIN_DAYS:
        return None
    design = np.vstack([row[3] for row in earlier])
    target = np.concatenate([centered(row[4]) for row in earlier])
    weight = np.ones(len(target))
    for _ in range(3):
        weighted = design * weight[:, None]
        coefficient = np.linalg.solve(design.T @ weighted + PENALTY * np.eye(len(PRIOR)),
                                      weighted.T @ target + PENALTY * PRIOR)
        weight = np.minimum(1., 6. / np.maximum(6., np.abs(target - design @ coefficient)))
    paths = {}
    for date, block, _, inputs, observed in earlier:
        paths.setdefault(date, {})[block] = observed - constrained_shift(inputs, coefficient)
    paired = [np.concatenate((rows[0], rows[1])) for rows in paths.values() if len(rows) == len(BLOCKS)]
    return {"days": days, "latest_issue_utc": max(row[2] for row in earlier).isoformat(),
            "coefficients": coefficient.tolist(), "joint_late_errors": np.asarray(paired).tolist()}


def late_paths(day, blocks, estimates, policy, model, count):
    center = estimates[:, 4].copy()
    coefficients = PRIOR if policy == POLICIES[0] else np.asarray(model["coefficients"])
    for loc, inputs in blocks.values():
        center[loc] += constrained_shift(inputs, coefficients)
    if policy != POLICIES[2] or len(model["joint_late_errors"]) < MIN_DAYS:
        return center[None, :]
    errors = np.asarray(model["joint_late_errors"]).reshape(-1, len(BLOCKS), len(BLOCKS[0]))
    errors = errors - np.median(errors, axis=0)
    rng = np.random.default_rng(int(day.strftime("%Y%m%d")) + 822)
    draws = errors[rng.integers(len(errors), size=count)]
    scenarios = np.broadcast_to(center, (count, len(center))).copy()
    for block, (loc, _) in blocks.items():
        common = draws[:, block, :].mean(axis=-1, keepdims=True)
        short_term = draws[:, block, :] - common
        scenarios[:, loc] += LEVEL_SHRINK * common + SHAPE_SHRINK * short_term
    return scenarios


def price_diagnostic(observations, models):
    data = {"reference_shape": [], **{name: [] for name in POLICIES[:2]}}
    for day, _, _, inputs, prices in observations:
        if not pd.Timestamp(START) <= day <= pd.Timestamp(DESIGN_END):
            continue
        model = models.get(day)
        if model is not None:
            target = centered(prices)
            data["reference_shape"].extend(np.abs(target))
            for name, coefficient in zip(POLICIES[:2], (PRIOR, np.asarray(model["coefficients"])), strict=True):
                data[name].extend(np.abs(target - constrained_shift(inputs, coefficient)))
    return {name: {"quarters": len(values), "mae_eur_mwh": float(np.mean(values)) if values else None}
            for name, values in data.items()}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "late_local_blocks": [block.tolist() for block in BLOCKS], "level_shrink": LEVEL_SHRINK, "shape_shrink": SHAPE_SHRINK}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        selected = read_json(args.selection)
        if any(selected.get(key) != value for key, value in settings.items()):
            raise ValueError("Frozen settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    diagnostics = {}
    if development:
        examples, forecast_audit = training_material(study)
        models = {day: fit_before(examples, day) for day in study.dates}
        selected = {**settings, "fit": fit_before(examples, pd.Timestamp(PRIMARY_DATES[0]))}
        diagnostics = price_diagnostic(examples, models)
    decisions = []

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        blocks = design_blocks(stage[0], stage[1])
        model = models[day] if development else selected["fit"]
        if not blocks or (model is None and policy != POLICIES[0]):
            return {"auction_scenario_policy": auction_paths}
        paths = late_paths(day, blocks, stage[1], policy, model, study.settings["scenarios"])
        decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "blocks": len(blocks), "paths": len(paths),
                          "trained_days": model["days"] if model is not None and policy != POLICIES[0] else 0,
                          "latest_issue_utc": model["latest_issue_utc"] if model is not None and policy != POLICIES[0] else None})

        def scenarios(market, timeline, position, anchor, estimates, volume, original):
            if market == ROOT:
                return paths
            return auction_paths(market, timeline, position, anchor, estimates, volume, original)

        return {"auction_scenario_policy": scenarios}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selected, "price_diagnostics": diagnostics,
               "targets": {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "training": forecast_audit if development else None})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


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
