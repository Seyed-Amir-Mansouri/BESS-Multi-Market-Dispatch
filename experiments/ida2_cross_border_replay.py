"""Screen pre-gate cross-border signals in the matched four-auction replay."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import gate_times, report_times
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_stack import prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_cross_border import FEATURES, LEAD, START as WARMUP
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases
from experiments.ida2_late_shape import BLOCKS, centered


ROOT = Market.IDA2
POLICIES = ("auction_prices_only", "cross_border_median", "cross_border_late_shape")
MIN_DAYS = 15
PENALTY = 125.
MAX_SHIFT = 12.


def code_fingerprint():
    files = [Path(__file__), Path(__file__).with_name("ida2_cross_border.py"), Path(__file__).with_name("ida2_late_shape.py")]
    data = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(data + replay_fingerprint().encode()).hexdigest()


def read_signals(path):
    rows = pd.read_csv(path, parse_dates=["date"])
    rows["delivery_utc"] = pd.to_datetime(rows["delivery_utc"], utc=True, format="mixed")
    earliest = gate_times(rows["date"], Market.IDA1)
    latest = gate_times(rows["date"], ROOT) - LEAD
    valid = np.isfinite(rows[list(FEATURES)]).all(axis=1)
    for field in ("price_issue_utc", "capacity_issue_utc"):
        issues = report_times(rows[field])
        valid &= issues.ge(earliest) & issues.lt(latest)
    if not valid.all() or rows["delivery_utc"].duplicated().any():
        raise ValueError("Cross-border observations must be finite, unique and available before IDA2")
    return rows.set_index("delivery_utc")


def predictors(rows, estimates, signals):
    lookup = signals.reindex(rows.index)
    quarter = rows["quarter"].to_numpy()
    median = estimates[:, 4]
    ida1_spread = rows["ida1_known_spread"].to_numpy()
    anchor = rows["da_price"].to_numpy()
    remaining = np.isfinite(lookup[list(FEATURES)]).all(axis=1).to_numpy() & np.isfinite(ida1_spread)
    phase = 2. * np.pi * quarter / 96.
    recent_shift = np.clip(ida1_spread / 15., -3., 3.)
    late = quarter >= 80
    base = np.column_stack((np.ones(len(rows)), np.sin(phase), np.cos(phase), late,
                            np.clip(median / 80., -3., 3.), recent_shift,
                            np.clip((median - anchor - ida1_spread) / 12., -3., 3.),
                            np.clip((estimates[:, 6] - estimates[:, 2]) / 30., 0., 4.),
                            recent_shift * late))
    gap = np.clip(lookup["pt_price_difference"].to_numpy() / 20., -3., 3.)
    extra = [gap, gap * late]
    for name in ("pt", "fr"):
        imported = lookup[f"{name}_import_used"].abs().to_numpy()
        exported = lookup[f"{name}_export_used"].abs().to_numpy()
        flow = np.clip((exported - imported) / 2500., -3., 3.)
        in_room = np.clip(-lookup[f"{name}_import_free"].to_numpy(), 0., 8000.)
        out_room = np.clip(lookup[f"{name}_export_free"].to_numpy(), 0., 8000.)
        import_pressure = 1. / (1. + in_room / 350.)
        export_pressure = 1. / (1. + out_room / 350.)
        extra.extend((flow, import_pressure, export_pressure, (import_pressure - export_pressure) * late,
                      flow * recent_shift))
    return base, np.column_stack((base, *extra)), remaining


def training_material(study, signals):
    settings = {**study.settings, "test_start": WARMUP, "test_end": DESIGN_END}
    _, rows, estimates, _, audit = prepare_auction_forecast(*study.market_inputs, ROOT, study.imbalance, settings)
    examples = []
    for date, index in rows.groupby("date", sort=True).indices.items():
        frame = rows.iloc[index].set_index("delivery_utc")
        forecasts = estimates[index]
        base, extended, timely = predictors(frame, forecasts, signals)
        actual = frame["ida_price"].to_numpy()
        valid = timely & frame["ida_status"].eq("cleared").to_numpy() & frame["ida_published_at"].notna().to_numpy()
        valid &= np.isfinite(actual) & np.isfinite(extended).all(axis=1)
        if valid.any():
            examples.append((date, frame["ida_published_at"].iloc[np.flatnonzero(valid)].max(),
                             frame["quarter"].to_numpy()[valid], base[valid], extended[valid], actual[valid] - forecasts[valid, 4]))
    return examples, audit["published_history"]


def fit_before(examples, as_of):
    gate = pd.Timestamp(ROOT.auction_gate(as_of.date()))
    history = [entry for entry in examples if entry[0] < as_of and entry[1] < gate]
    if len(history) < MIN_DAYS:
        return None
    target = np.concatenate([entry[-1] for entry in history])
    weights = np.concatenate([(1. + 2. * (entry[2] >= 80)) * np.exp(-(as_of - entry[0]).days / 90.) for entry in history])
    models = {}
    for name, pos in (("auction", 3), ("border", 4)):
        design = np.vstack([entry[pos] for entry in history])
        weighted = design * weights[:, None] ** .5
        outcome = np.clip(target, -35., 35.) * weights ** .5
        models[name] = np.linalg.solve(weighted.T @ weighted + PENALTY * np.eye(design.shape[1]), weighted.T @ outcome).tolist()
    return {"days": len(history), "latest_issue_utc": max(item[1] for item in history).isoformat(), "coefficients": models}


def adjustment(policy, model, quarter, base, full, valid):
    source, data = ("auction", base) if policy == POLICIES[0] else ("border", full)
    delta = np.where(valid, np.clip(data @ np.asarray(model["coefficients"][source]), -MAX_SHIFT, MAX_SHIFT), 0.)
    if policy != POLICIES[2]:
        return delta
    shape = np.zeros(len(quarter))
    for block in BLOCKS:
        periods = np.flatnonzero(np.isin(quarter, block))
        if np.array_equal(quarter[periods], block) and valid[periods].all():
            residual = centered(delta[periods])
            shape[periods] = residual * min(1., MAX_SHIFT / max(1e-8, np.abs(residual).max()))
    return shape


def price_diagnostic(examples, models):
    scored = {"reference": [], **{name: [] for name in POLICIES}}
    for day, _, quarters, base, full, target in examples:
        fit = models.get(day)
        if fit is None:
            continue
        late = quarters >= 80
        scored["reference"].extend(np.abs(target[late]))
        for policy in POLICIES:
            delta = adjustment(policy, fit, quarters, base, full, np.ones(len(quarters), dtype=bool))
            scored[policy].extend(np.abs(target[late] - delta[late]))
    return {name: {"quarters": len(errors), "mae_eur_mwh": float(np.mean(errors)) if errors else None}
            for name, errors in scored.items()}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies,
                "code_sha256": code_fingerprint(), "penalty": PENALTY, "maximum_shift_eur_mwh": MAX_SHIFT}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        selection = read_json(args.selection)
        if any(selection.get(key) != value for key, value in settings.items()):
            raise ValueError("Frozen settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    signals = read_signals(args.signals)
    diagnostics = {}
    forecast_audit = None
    if development:
        examples, forecast_audit = training_material(study, signals)
        models = {day: fit_before(examples, day) for day in study.dates}
        selection = {**settings, "fit": fit_before(examples, pd.Timestamp(PRIMARY_DATES[0])),
                     "training_signals_sha256": fingerprint(args.signals)}
        diagnostics = price_diagnostic(examples, models)
    decisions = []
    predictors_by_day = {}

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        model = models[day] if development else selection["fit"]
        if model is None:
            return {"auction_scenario_policy": auction_paths}
        if day not in predictors_by_day:
            predictors_by_day[day] = predictors(stage[0], stage[1], signals)
        base, extended, valid = predictors_by_day[day]
        if not valid.any():
            return {"auction_scenario_policy": auction_paths}
        rows, estimates, _ = stage
        shift = adjustment(policy, model, rows["quarter"].to_numpy(), base, extended, valid)
        if not np.any(shift):
            return {"auction_scenario_policy": auction_paths}
        decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "revised_quarters": int(np.count_nonzero(shift)),
                          "trained_days": model["days"], "latest_issue_utc": model["latest_issue_utc"]})

        def scenarios(market, timeline, position, anchor, quantiles, depth, issued):
            if market == ROOT:
                return (estimates[:, 4] + shift)[None, :]
            return auction_paths(market, timeline, position, anchor, quantiles, depth, issued)

        return {"auction_scenario_policy": scenarios}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selection, "price_diagnostics": diagnostics,
               "signals_sha256": fingerprint(args.signals),
               "targets": {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "training": forecast_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "signals", "output"):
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
