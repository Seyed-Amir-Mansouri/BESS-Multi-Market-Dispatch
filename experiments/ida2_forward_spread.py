"""Use a direct probabilistic forecast of the IDA3 minus IDA2 spread."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import gate_times
from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases
from experiments.ida2_pair_learning import stage_table


ROOT, LATER = Market.IDA2, Market.IDA3
POLICIES = ("separate_price_spread", "direct_spread_value", "direct_spread_guarded")
WARMUP = "2025-11-01"
CALIBRATION_DAYS = 12
MIN_FIT_DAYS = 18
PENALTY = 125.
MAX_SHIFT = 15.
QUANTILES = np.array([.25, .50, .75])


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name("ida2_pair_learning.py"))
    payload = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(payload + replay_fingerprint().encode()).hexdigest()


def prepared_forward(study, first, last):
    settings = {**study.settings, "test_start": first, "test_end": last}
    fit = prepare_auction_forecast(*study.market_inputs, LATER, study.imbalance, settings, as_of=ROOT)
    return fit, make_auction_stages(fit, 1)


def market_features(rows, now, later):
    quarter = rows["quarter"].to_numpy()
    anchor = rows["da_price"].to_numpy()
    earlier = rows["ida1_known_spread"].to_numpy()
    available = np.isfinite(earlier)
    previous = np.where(available, earlier, 0.)
    median = later[:, 4] - now[:, 4]
    phase = quarter * 2. * np.pi / 96.
    width_now = now[:, 6] - now[:, 2]
    width_later = later[:, 6] - later[:, 2]
    design = np.column_stack((np.ones(len(rows)), np.sin(phase), np.cos(phase), quarter >= 88,
                              np.clip(anchor / 80., -3., 3.), np.clip(previous / 15., -3., 3.), available,
                              np.clip((now[:, 4] - anchor) / 15., -3., 3.),
                              np.clip(median / 15., -3., 3.), np.clip(width_now / 30., 0., 4.),
                              np.clip(width_later / 30., 0., 4.)))
    return quarter, median, design


def earlier_pairs(study, forward_fit):
    settings = {**study.settings, "test_start": WARMUP, "test_end": DESIGN_END}
    root = prepare_auction_forecast(*study.market_inputs, ROOT, study.imbalance, settings)
    now, now_prices = stage_table(root)
    later, later_prices = stage_table(forward_fit)
    index = now.index.intersection(later.index)
    now, later = now.loc[index], later.loc[index]
    if "ida2_known_spread" in later or not now["gate"].equals(later["gate"]):
        raise ValueError("Both input price curves must be available at the same IDA2 gate")
    fair = (now["duration_minutes"].eq(15) & now["ida_status"].eq("cleared") & later["ida_status"].eq("cleared")
            & now["da_known"] & later["da_known"]
            & now["ida_published_at"].lt(gate_times(later["date"], LATER))
            & later["ida_published_at"].ge(gate_times(later["date"], LATER)))
    samples = []
    for day, rows in now.loc[fair].groupby("date", sort=True):
        periods = rows.index
        quarter, median, inputs = market_features(rows, now_prices.loc[periods].to_numpy(), later_prices.loc[periods].to_numpy())
        actual = later.loc[periods, "ida_price"].to_numpy() - rows["ida_price"].to_numpy()
        usable = np.isfinite(actual) & np.isfinite(inputs).all(axis=1)
        if usable.any():
            samples.append((day, later.loc[periods[usable], "ida_published_at"].max(), quarter[usable],
                            inputs[usable], median[usable], actual[usable]))
    return samples, root[-1]["published_history"]


def bucket(quarters):
    return np.searchsorted([72, 88], quarters, side="right")


def fit_before(samples, decision):
    gate = pd.Timestamp(ROOT.auction_gate(decision.date()))
    history = [row for row in samples if row[0] < decision and row[1] < gate]
    if len(history) < CALIBRATION_DAYS + MIN_FIT_DAYS:
        return None
    train, calibration = history[:-CALIBRATION_DAYS], history[-CALIBRATION_DAYS:]
    design = np.vstack([row[3] for row in train])
    target = np.concatenate([row[5] - row[4] for row in train])
    weights = np.concatenate([(1. + 2. * (row[2] >= 80)) * np.exp(-(decision - row[0]).days / 80.) for row in train]) ** .5
    design = design * weights[:, None]
    coefficient = np.linalg.solve(design.T @ design + PENALTY * np.eye(design.shape[1]),
                                  design.T @ (np.clip(target, -35., 35.) * weights))
    quarters = np.concatenate([row[2] for row in calibration])
    errors = np.concatenate([row[5] - row[4] - np.clip(row[3] @ coefficient, -MAX_SHIFT, MAX_SHIFT) for row in calibration])
    blocks = bucket(quarters)
    shifts = [np.quantile(errors[blocks == band] if (blocks == band).sum() >= 20 else errors, QUANTILES).tolist()
              for band in range(3)]
    return {"training_days": len(train), "calibration_days": len(calibration),
            "latest_issue_utc": max(row[1] for row in history).isoformat(),
            "coefficients": coefficient.tolist(), "band_offsets": shifts}


def predict(model, quarters, median, design):
    point = median + np.clip(design @ np.asarray(model["coefficients"]), -MAX_SHIFT, MAX_SHIFT)
    return point[:, None] + np.asarray(model["band_offsets"])[bucket(quarters)]


def spread_score(data, models):
    scored = []
    for day, _, quarters, design, median, actual in data:
        fit = models.get(day)
        if fit is not None:
            mask = quarters >= 80
            forecast = predict(fit, quarters, median, design)
            for estimated, base, outcome in zip(forecast[mask], median[mask], actual[mask], strict=True):
                scored.append([*estimated, base, outcome])
    if not scored:
        return {"quarters": 0}
    lo, mid, hi, base, observed = np.asarray(scored).T
    return {"quarters": len(scored), "direct_mae_eur_mwh": float(np.abs(observed - mid).mean()),
            "separate_mae_eur_mwh": float(np.abs(observed - base).mean()),
            "central_half_coverage": float(((lo <= observed) & (observed <= hi)).mean()),
            "direct_sign_accuracy": float((np.sign(mid) == np.sign(observed)).mean()),
            "separate_sign_accuracy": float((np.sign(base) == np.sign(observed)).mean())}


def edge_value(policy, ranges, root_depth, later_depth, assumptions):
    lower, middle, upper = np.asarray(ranges).T
    cost = 2. * assumptions.fee_eur_mwh + 1.
    if policy == POLICIES[2]:
        long_edge = np.maximum(0., lower - cost)
        short_edge = np.maximum(0., -upper - cost)
    else:
        spread_risk = .15 * (upper - lower)
        long_edge = np.maximum(0., middle - cost - spread_risk)
        short_edge = np.maximum(0., -middle - cost - spread_risk)
    # Selling later uses opposing buy volume. Buying later uses opposing sell volume.
    minimum_mw = .30
    usable_depth = assumptions.opposing_volume_share
    buy_weight = np.clip(later_depth[:, 1] * usable_depth / np.maximum(minimum_mw, root_depth[:, 0] * usable_depth), 0., 1.)
    sell_weight = np.clip(later_depth[:, 0] * usable_depth / np.maximum(minimum_mw, root_depth[:, 1] * usable_depth), 0., 1.)
    return .75 * (np.minimum(20., long_edge) * buy_weight - np.minimum(20., short_edge) * sell_weight)


def hooks(policy, study, day, stage, later, model, audit):
    if stage[2] is None or later is None or later[2] is None or model is None:
        return {"auction_scenario_policy": auction_paths}
    rows, now, (volume, _, _) = stage
    future, forward, (forward_volume, _, _) = later
    if "ida2_known_spread" in future or not future["gate"].eq(rows["gate"].iat[0]).all():
        raise ValueError("IDA3 inputs extend beyond the IDA2 gate")
    active = rows.index.get_indexer(future.index)
    if (active < 0).any():
        raise ValueError("IDA3 delivery periods do not align with IDA2")
    quarters, median, design = market_features(rows.iloc[active], now[active], forward)
    if policy == POLICIES[0]:
        interval = .25 * (forward[:, 6] - forward[:, 2] + now[active, 6] - now[active, 2])
        ranges = np.column_stack((median - interval, median, median + interval))
    else:
        ranges = predict(model, quarters, median, design)
    edge = np.zeros(len(rows))
    edge[active] = edge_value(policy, ranges, volume[active], forward_volume, study.auction)
    if not np.any(edge):
        return {"auction_scenario_policy": auction_paths}
    audit.update(active_periods=int(np.count_nonzero(edge)), latest_issue_utc=model["latest_issue_utc"])

    def economics(market, current, risk):
        if market == ROOT:
            return replace(current, continuation_eur_per_mwh=-edge), risk
        return current, risk

    return {"auction_scenario_policy": auction_paths, "auction_economics_policy": economics}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies,
                "code_sha256": code_fingerprint(), "penalty": PENALTY, "calibration_days": CALIBRATION_DAYS}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        selection = read_json(args.selection)
        if any(selection.get(key) != value for key, value in settings.items()):
            raise ValueError("The frozen spread model must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    forward_fit, forward = prepared_forward(study, WARMUP if development else args.start, args.end)
    diagnostics = {}
    root_audit = None
    if development:
        samples, root_audit = earlier_pairs(study, forward_fit)
        models = {day: fit_before(samples, day) for day in study.dates}
        selection = {**settings, "fit": fit_before(samples, pd.Timestamp(PRIMARY_DATES[0]))}
        diagnostics = spread_score(samples, models)
    decisions = []

    def options_for_day(policy, day, _i, stage):
        model = models[day] if development else selection["fit"]
        row = {"date": day.strftime("%Y-%m-%d"), "policy": policy, "active_periods": 0}
        decisions.append(row)
        return hooks(policy, study, day, stage, forward.get(day), model, row)

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selection, "spread_diagnostics": diagnostics,
               "targets": {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "ida2_history": root_audit, "ida3_history": forward_fit[-1]["published_history"]})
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
