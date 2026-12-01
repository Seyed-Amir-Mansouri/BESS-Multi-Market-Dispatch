"""Replay IDA2 sizing with earlier afternoon forecasts under fixed auction rules."""

import argparse
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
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
from experiments.ida2_curve_replay import MAX_SHIFT, MIN_TRAINING_DAYS, START, code_fingerprint as curve_fingerprint, replay_cases
from experiments.ida2_weather_pilot import (
    QUANTILES, WEATHER_LAG, archived_samples, boosted_forecast, earlier_sample, fit_sample, weather_history, weather_predictors,
)


POLICIES = ("refit_prices", "afternoon_weather")
DESIGN = {"refit_prices": "prices", "afternoon_weather": "afternoon"}


def code_fingerprint():
    source = Path(__file__)
    paths = (source, source.with_name("ida2_weather_pilot.py"))
    source_text = b"".join(path.read_text(encoding="utf-8").encode() for path in paths)
    return sha256(source_text + curve_fingerprint().encode()).hexdigest()


def fit(examples, as_of):
    earlier = earlier_sample(examples, as_of)
    if earlier["date"].nunique() < MIN_TRAINING_DAYS:
        return None
    design, target, weights = fit_sample(earlier)
    models = {name: boosted_forecast(design[mode], target, weights) for name, mode in DESIGN.items()}
    audit = {"fit_date": as_of.strftime("%Y-%m-%d"), "days": earlier["date"].nunique(),
             "latest_outcome_utc": earlier["outcome_issue"].max().isoformat()}
    return models, audit


def gate_rows(study):
    records = []
    for day, (rows, estimates, inputs) in study.stages[Market.IDA2].items():
        if inputs is None or not np.isfinite(rows[["da_price", "ida1_known_spread"]]).all().all():
            continue
        values = {name: estimates[:, loc] for name, loc in zip(QUANTILES, (2, 4, 6), strict=True)}
        records.append(pd.DataFrame({"date": day, "delivery_utc": rows.index, "day_ahead_eur_mwh": rows["da_price"],
                                     "ida1_known_spread": rows["ida1_known_spread"], **values}))
    if not records:
        raise ValueError("The replay has no eligible IDA2 gate rows")
    return pd.concat(records, ignore_index=True)


def weather_hooks(policy, stage, context, models):
    original = {"auction_scenario_policy": auction_paths}
    if context is None or models is None or stage[2] is None or not context.index.equals(stage[0].index):
        return original
    design = weather_predictors(context)[DESIGN[policy]]
    if not np.isfinite(design).all():
        return original
    correction = np.clip(models[policy].predict(design, num_threads=2), -MAX_SHIFT, MAX_SHIFT)

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        reference = auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        return reference + correction if market == Market.IDA2 else reference

    return {"auction_scenario_policy": paths}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    if not development and not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.benchmark and args.selection):
        raise ValueError("Historical evaluation requires a frozen earlier fit and the linked benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    rows, weather_sources = weather_history(gate_rows(study), args.prior_cache, args.afternoon_cache, download=args.download)
    available = {day: rows.set_index("delivery_utc", drop=False) for day, rows in rows.groupby("date")}
    frozen, models = None, None
    if development:
        if args.examples is None:
            raise ValueError("Development requires the audited IDA2 gate ledger")
        examples, training_sources = weather_history(archived_samples(args.examples, args.auctions), args.prior_cache, args.afternoon_cache)
        folds = {day: fit(examples, day) for day in study.dates[::7]}
        final = fit(examples, pd.Timestamp(DESIGN_END) + pd.Timedelta(days=1))
        if final is None:
            raise ValueError("Too few eligible earlier weather examples")
    else:
        frozen = read_json(args.selection)
        if (frozen["code_sha256"] != code_fingerprint() or frozen["development_dates"] != [START, DESIGN_END]
                or frozen["policies"] != args.policies):
            raise ValueError("Use the same frozen weather fit and settings for historical evaluation")
        models = {policy: lgb.Booster(model_str=frozen["models"][policy]) for policy in args.policies}

    def options_for_day(policy, day, index, stage):
        window = folds[study.dates[index - index % 7]] if development else (models, None)
        return weather_hooks(policy, stage, available.get(day), None if window is None else window[0])

    daily, audits = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    source = {"code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
              "weather_sha256": weather_sources, "weather_assumed_delay_minutes": WEATHER_LAG.total_seconds() / 60.,
              "weather_receipt_verified": False}
    if development:
        audits["weather_fits"] = [fold[1] for fold in folds.values() if fold is not None]
        write_json(args.output / "development_fit.json", {**source, "development_dates": [START, DESIGN_END],
                   "policies": list(args.policies), "training_weather_sha256": training_sources,
                   "examples_sha256": fingerprint(args.examples), "fit": final[1],
                   "models": {name: final[0][name].model_to_string() for name in args.policies}})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", audits)
    write_json(args.output / "ida2_weather_comparison.json", {**study.contract, **source, "dates": [args.start, args.end],
               "days": len(study.dates), "perfect_foresight_eur": bounds, "results": metrics, "selection": frozen,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "prior-cache", "afternoon-cache", "auctions", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*(name for name in MARKET_INPUT_DEFAULTS if name != "auctions"), "examples", "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--download", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
