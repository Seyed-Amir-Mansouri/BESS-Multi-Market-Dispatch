"""Use ranked charging and selling hours on days with unusually wide forecasts."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.auction_history import confirmed_prices
from bess_optimizer.day_ahead_forecast_replay import forecast_months, recent_quarters
from bess_optimizer.day_ahead_study import shape_features
from bess_optimizer.forecast import feature_frame
from bess_optimizer.fundamental_history import saved_archive
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.auction_timing_error_boost import code_fingerprint as boost_fingerprint
from experiments.auction_timing_neighborhood import code_fingerprint as neighbor_fingerprint, neighbor_paths


POLICY = "rank_guard"
FALLBACK = "reliable_error"


def rank_signal(values):
    return pd.Series(values).rank(pct=True).to_numpy()


def fit_ranks(study):
    history = feature_frame(*study.market_inputs, as_of=Market.DAY_AHEAD, fundamental_archive=saved_archive(study.settings))
    history["known_at"] = confirmed_prices(history)
    frame, features = shape_features(history)
    results, audits = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        train, _, audit = recent_quarters(frame, first)
        target = np.ceil(9. * train.groupby("date")["price_eur_mwh"].rank(pct=True)).astype(int)
        groups = train.groupby("date", sort=False).size().tolist()
        parameters = {"objective": "lambdarank", "verbosity": -1, "learning_rate": .05, "num_leaves": 19,
                      "min_data_in_leaf": 60, "num_threads": 2, "seed": 2026, "deterministic": True,
                      "force_col_wise": True, "lambdarank_truncation_level": 24}
        high = lgb.train(parameters, lgb.Dataset(train[features], label=target, group=groups), num_boost_round=180)
        low = lgb.train(parameters, lgb.Dataset(train[features], label=(10-target), group=groups), num_boost_round=180)
        held = frame.loc[frame["date"].isin(study.dates) & frame["date"].dt.to_period("M").eq(first.to_period("M"))]
        held = held.assign(top=high.predict(held[features], num_threads=2), bottom=low.predict(held[features], num_threads=2))
        for day, rows in held.groupby("date"):
            results[day] = rank_signal(rows["top"]), rank_signal(-rows["bottom"])
        audits.append({"month": first.strftime("%Y-%m"), **audit})
    return results, audits


def reorder_curve(paths, merit):
    center = paths.mean(axis=0)
    placement = np.argsort(merit, kind="stable")
    candidate = center.copy()
    candidate[placement] = np.sort(center)
    return paths + candidate - center


def rank_curves(day, quarters, context, fixed, history, ranks):
    closest, details = neighbor_paths(day, quarters, context, fixed, history, ("nearest_neighbors",))
    prices = closest["nearest_neighbors"]
    anchor = rank_signal(prices.mean(axis=0))
    high, low = ranks
    spread = .55 * anchor + .45 * (.5 * high + .5 * low)
    return reorder_curve(prices, spread), details


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + boost_fingerprint().encode() + neighbor_fingerprint().encode()).hexdigest()


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep historic development and evaluation separate and end in November")
    selection = read_json(args.selection)
    cutoff = selection["width_cutoff_eur_mwh"]
    if (selection["code_sha256"] != code_fingerprint() or selection["policy"] != POLICY
            or selection["development_dates"][-1] != DESIGN_END or (args.start > DESIGN_END and not args.benchmark)):
        raise ValueError("Use the frozen decision rule and its linked benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    report_path = args.fallback_replay / "timing_error_boost_comparison.json"
    if args.end <= DESIGN_END and not report_path.is_file():
        report_path = args.fallback_replay / "timing_feedback_comparison.json"
    fallback_report = read_json(report_path)
    if (fallback_report["dates"] != [args.start, args.end] or fallback_report["submission_audit"] != "partial_fill_extrema"
            or fallback_report["control_daily_sha256"] != fingerprint(args.control_replay / "daily.csv")
            or any(fallback_report[key] != value for key, value in study.contract.items())):
        raise ValueError("The fallback rule must use the same auctions, data and battery as the current control")
    fallback = pd.read_csv(args.fallback_replay / "daily.csv")
    fallback = fallback.loc[fallback["policy"].eq(FALLBACK)].set_index("date").sort_index()
    if fallback.index.tolist() != study.dates.strftime("%Y-%m-%d").tolist():
        raise ValueError("The fallback rule must cover every delivery date")
    fields = ["opening_soc_mwh", "closing_soc_mwh"]
    np.testing.assert_allclose(fallback[fields], study.control.loc[study.dates, fields], atol=1e-6, rtol=0.)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    ranks, rank_audit = fit_ranks(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, timing = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        saved = study.sessions[day]
        width = float((saved["q90"] - saved["q10"]).mean())
        if width < cutoff:
            records.append({**fallback.loc[label].to_dict(), "date": label, "policy": POLICY, "used_rank": False})
            timing.append({"date": label, "width_eur_mwh": width, "used_rank": False})
        else:
            started = perf_counter()
            schedule, battery = study.plan(day)
            hours = schedule["duration_minutes"].to_numpy() / 60.
            local = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
            quarters = np.asarray(local.hour * 4 + local.minute // 15)
            context = forecasts[day][-1][1]
            fixed, _ = analog_timing(day, quarters, context, history)
            paths, audit = rank_curves(day, quarters, context, fixed, history, ranks[day])
            timing.append({**audit, "width_eur_mwh": width, "used_rank": True})
            stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
            market = market_opportunities(study, day, schedule, battery)
            plan = day_dispatch(study, schedule, battery, costs, hours, paths, stock)
            offers = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
            result = study.replay(day, offers, battery, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, offers, result, battery, market)
            profit = float(result["net_eur"].sum())
            records.append({"date": label, "policy": POLICY, "net_eur": profit,
                            "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                            "used_rank": True, "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()),
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum()) for m in AUCTIONS}})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {day:%Y-%m-%d}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    targets = {POLICY: target_checks(metrics[POLICY])} if (args.start, args.end) == PRIMARY_DATES else {}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "matched_days": timing, "rank_models": rank_audit})
    write_json(args.output / "timing_rank_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": code_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "selection": selection, "solver": study.solver[0], "submission_audit": "partial_fill_extrema",
               "fallback_daily_sha256": fingerprint(args.fallback_replay / "daily.csv"),
               "perfect_foresight_eur": bounds, "results": metrics, "targets": targets})
    row = metrics[POLICY]
    print(f"{POLICY}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "fallback-replay", "auctions", "esios", "gas", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
