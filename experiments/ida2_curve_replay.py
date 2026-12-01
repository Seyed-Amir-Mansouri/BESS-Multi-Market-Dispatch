"""Test whether the published IDA1 curves improve IDA2 sizing forecasts."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_history import confirmed_issues, gate_times, report_times
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_dispatch_study import check_earlier_auctions, code_fingerprint as reference_fingerprint, day_plan
from experiments.ida2_earlier_curves import FEATURES, LEAD


START = "2026-03-01"
POLICIES = ("price_only", "curve_all_quarters", "curve_evening")
LATE_HOUR = 20
PENALTY = 60.
MAX_SHIFT = 15.
MIN_TRAINING_DAYS = 12


def code_fingerprint():
    source = Path(__file__)
    files = (source, source.with_name("ida2_earlier_curves.py"))
    contents = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(contents + reference_fingerprint().encode()).hexdigest()


def read_curves(path):
    frame = pd.read_csv(path, parse_dates=["date"])
    frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    earliest = gate_times(frame["date"], Market.IDA1)
    deadline = gate_times(frame["date"], Market.IDA2) - LEAD
    issue = report_times(frame["curve_issue_utc"])
    clearing = report_times(frame["clearing_issue_utc"])
    valid = issue.ge(earliest) & clearing.ge(earliest) & issue.lt(deadline) & clearing.lt(deadline)
    if not valid.all() or frame["delivery_utc"].duplicated().any() or not np.isfinite(frame[list(FEATURES)]).all().all():
        raise ValueError("The IDA1 features must be unique, finite and known at the earlier cutoff")
    return frame


def predictors(timeline, da, ida1_spread, quantiles, curve=None):
    clock = timeline.tz_convert(MADRID)
    angle = 2. * np.pi * (clock.hour * 60 + clock.minute) / (24. * 60)
    q10, median, q90 = quantiles.T
    from_ida1 = np.clip((median - da - ida1_spread) / 12., -4., 4.)
    width = np.clip((q90 - q10) / 20., 0., 4.)
    late = (clock.hour >= LATE_HOUR).astype(float)
    base = [np.ones(len(timeline)), np.clip(median / 80., -4., 4.), np.sin(angle), np.cos(angle),
            np.clip(ida1_spread / 12., -4., 4.), from_ida1, width, from_ida1 * late, width * late]
    if curve is not None:
        pressure, near_skew, wide_skew, near_depth, wide_depth = curve.T
        base.extend((pressure / 8., near_skew, wide_skew, near_depth / 4., wide_depth / 4.,
                     from_ida1 * near_skew, from_ida1 * pressure / 8., pressure * late / 8., width * near_skew))
    return np.column_stack(base)


def training_examples(path, curve, auctions):
    examples = pd.read_csv(path, parse_dates=["date"])
    if not examples["date"].between(START, DESIGN_END).all() or not examples["market"].eq(Market.IDA2).all():
        raise ValueError("The feature and bid ledger must be from the March–April IDA2 development window")
    examples["delivery_utc"] = pd.to_datetime(examples["delivery_utc"], utc=True, format="mixed")
    features = examples.merge(curve[["delivery_utc", "date", *FEATURES]], on=["delivery_utc", "date"], validate="one_to_one")
    targets = auctions.loc[auctions["market"].eq(Market.IDA2) & auctions["status"].eq("cleared"),
                           ["delivery_utc", "price_eur_mwh", "volume_report_issued_at"]]
    features = features.merge(targets, on="delivery_utc", validate="one_to_one")
    features["outcome_issue"] = confirmed_issues(features["volume_report_issued_at"], gate_times(features["date"], Market.IDA2))
    needed = ["day_ahead_eur_mwh", "ida1_known_spread", "q10_eur_mwh", "q50_eur_mwh", "q90_eur_mwh", "price_eur_mwh"]
    return features.dropna(subset=["outcome_issue", *needed]).sort_values("delivery_utc")


def fit(examples, as_of):
    gate = pd.Timestamp(Market.IDA2.auction_gate(as_of.date()))
    earlier = examples.loc[examples["date"].lt(as_of) & examples["outcome_issue"].lt(gate)]
    count = earlier["date"].nunique()
    if count < MIN_TRAINING_DAYS:
        return None
    timeline = pd.DatetimeIndex(earlier["delivery_utc"])
    late = np.asarray(timeline.tz_convert(MADRID).hour >= LATE_HOUR)
    observed_bids = earlier["current_bid_mw"].ne(0.).to_numpy()
    weights = np.sqrt(1. + late * 2. + observed_bids * 3.)
    quantiles = earlier[["q10_eur_mwh", "q50_eur_mwh", "q90_eur_mwh"]].to_numpy()
    target = np.clip(earlier["price_eur_mwh"] - quantiles[:, 1], -42., 42.).to_numpy() * weights
    values = {}
    for label, curve in (("price_only", None), ("curve", earlier[list(FEATURES)].to_numpy())):
        design = predictors(timeline, earlier["day_ahead_eur_mwh"].to_numpy(), earlier["ida1_known_spread"].to_numpy(), quantiles, curve)
        weighted = design * weights[:, None]
        values[label] = np.linalg.solve(weighted.T @ weighted + PENALTY * np.eye(weighted.shape[1]), weighted.T @ target).tolist()
    return {"as_of": as_of.strftime("%Y-%m-%d"), "days": count, "latest_outcome_utc": earlier["outcome_issue"].max().isoformat(),
            "coefficients": values}


def curve_hooks(policy, stage, context, model):
    if model is None or context is None or stage[2] is None:
        return {"auction_scenario_policy": auction_paths}
    rows = stage[0]
    curve = context.reindex(rows.index)[list(FEATURES)].to_numpy()
    earlier = rows["ida1_known_spread"].to_numpy()
    if not np.isfinite(curve).all() or not np.isfinite(earlier).all():
        return {"auction_scenario_policy": auction_paths}
    eligible = rows.index.tz_convert(MADRID).hour >= LATE_HOUR if policy == "curve_evening" else np.ones(len(rows), dtype=bool)
    use_curve = policy != "price_only"
    coefficients = np.asarray(model["coefficients"]["curve" if use_curve else "price_only"])

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        reference = auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        if market != Market.IDA2:
            return reference
        design = predictors(rows.index, np.asarray(anchor), earlier, estimates[:, [2, 4, 6]], curve if use_curve else None)
        shift = np.where(eligible, np.clip(design @ coefficients, -MAX_SHIFT, MAX_SHIFT), 0.)
        return reference + shift

    return {"auction_scenario_policy": paths}


def replay_cases(study, known, policies, options_for_day):
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    results = []
    for index, day in enumerate(study.dates):
        label = day.strftime("%Y-%m-%d")
        plan, battery = day_plan(study, day, forecasts[day], history, costs)
        baseline = study.replay(day, plan, battery, auction_scenario_policy=auction_paths)
        if abs(baseline["net_eur"].sum() - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the fixed forecast settlement")
        opportunities = market_opportunities(study, day, plan, battery)
        baseline_execution = verify_auction_execution(study, day, plan, baseline, battery, opportunities)
        snapshot = None
        if study.costs.tax_fraction_for(Market.IDA1) == 0.:
            snapshot = baseline.assign(scheduled_mwh=plan["exported_mwh"] - plan["imported_mwh"] + baseline["ida1_filled_mwh"])
        stage = study.stages[Market.IDA2][day]
        for policy in policies:
            options = options_for_day(policy, day, index, stage)
            adjusted = options["auction_scenario_policy"] is not auction_paths
            replay, execution = baseline, baseline_execution
            if adjusted:
                replay = study.replay(day, plan, battery, ida1_snapshot=snapshot, **options)
                check_earlier_auctions(baseline, replay)
                execution = verify_auction_execution(study, day, plan, replay, battery, opportunities)
            profit = float(replay["net_eur"].sum())
            results.append({"date": label, "policy": policy, "net_eur": profit,
                            "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": replay["soc_mwh"].iat[-1],
                            "recovery_mwh": float(replay["deviation_mwh"].abs().sum()), **execution,
                            "forecast_adjusted": adjusted,
                            **{f"{m.lower()}_filled_mwh": float(replay[f"{m.lower()}_filled_mwh"].abs().sum()) for m in AUCTIONS}})
        if index % 14 == 0 or day == study.dates[-1]:
            print(f"Checked IDA2 sizing forecasts through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(results)], ignore_index=True).sort_values(["date", "policy"])
    return daily, audits


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    curves = read_curves(args.curves)
    curve_days = {day: rows.set_index("delivery_utc") for day, rows in curves.groupby("date")}
    if development:
        if not args.examples:
            raise ValueError("Development requires the audited IDA2 bid and forecast ledger")
        frozen = None
    else:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or not args.benchmark or not args.selection:
            raise ValueError("Evaluation requires frozen coefficients and the linked historical benchmark")
        frozen = read_json(args.selection)
        if (frozen["code_sha256"] != code_fingerprint() or frozen["development_dates"] != [START, DESIGN_END]
                or frozen["policies"] != args.policies):
            raise ValueError("The frozen policy selection and implementation must match")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    if development:
        examples = training_examples(args.examples, curves, study.market_inputs[0])
        models = {day: fit(examples, day) for day in study.dates[::7]}
        final = fit(examples, pd.Timestamp(DESIGN_END) + pd.Timedelta(days=1))
        if final is None:
            raise ValueError("Too few eligible development dates to freeze a model")
    def options_for_day(policy, day, index, stage):
        model = models[study.dates[index - index % 7]] if development else frozen["fit"]
        return curve_hooks(policy, stage, curve_days.get(day), model)

    daily, audits = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    source = {"code_sha256": code_fingerprint(), "curves_sha256": fingerprint(args.curves),
              "control_daily_sha256": fingerprint(args.control_replay / "daily.csv")}
    report = {**study.contract, **source, "dates": [args.start, args.end], "days": len(study.dates),
              "solver": study.solver[0], "perfect_foresight_eur": bounds, "results": metrics, "selection": frozen,
              "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}}
    if development:
        audits["curve_fits"] = [model for model in models.values() if model is not None]
        write_json(args.output / "development_fit.json", {**source, "development_dates": [START, DESIGN_END],
                   "examples_sha256": fingerprint(args.examples), "policies": list(args.policies), "fit": final})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", audits)
    write_json(args.output / "ida2_curve_comparison.json", report)
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "curves", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "examples", "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
