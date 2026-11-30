"""Compare opt-in day-ahead timing and overnight charge policies across four auctions."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_history import confirmed_prices
from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_rule_report import benchmark_bounds, summarize
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import TAIL, write_json
from bess_optimizer.day_ahead_adaptation import CONTEXT_COLUMNS, MINIMUM_DAYS, available_error_days
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import solve_dispatch
from bess_optimizer.forecast import feature_frame
from bess_optimizer.fundamental_history import saved_archive
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.overnight_weather import second_day_price_shapes


ADAPTIVE = "da_context_error_risk"
INITIAL_TIMING_POLICIES = ("timing_smooth", "timing_agreement")
TIMING_POLICIES = (*INITIAL_TIMING_POLICIES, "timing_analog", "timing_trade_penalty")
INITIAL_CARRY_POLICIES = ("carry_neutral", "carry_agreement")
CARRY_POLICIES = (*INITIAL_CARRY_POLICIES, "carry_weather")
COMBINED_POLICIES = tuple(f"{timing}+{carry}" for timing in TIMING_POLICIES for carry in CARRY_POLICIES)
DESIGN_END = "2026-04-27"
HISTORICAL_END = "2026-11-29"
NEUTRAL_WEIGHT = .25
MAX_AGREED_MOVE_MWH = 5.
PRIMARY_DATES = ("2026-05-01", "2026-10-31")


def experiment_fingerprint():
    files = (Path(__file__), Path(__file__).with_name("overnight_weather.py"))
    return sha256(b"\0".join(path.read_text(encoding="utf-8").encode() for path in files)).hexdigest()


def smooth_correction(base, adjusted):
    """Smooth the estimated correction while preserving its average and the original scenario deviations."""
    correction = adjusted.mean(axis=0) - base.mean(axis=0)
    centered = np.convolve(np.pad(correction, 2, mode="edge"), [.125, .25, .25, .25, .125], mode="valid")
    return adjusted + centered - correction + (correction.mean() - centered.mean())


def price_analogs(study):
    frame = feature_frame(*study.market_inputs, as_of=Market.DAY_AHEAD, fundamental_archive=saved_archive(study.settings))
    frame = frame.loc[frame["duration_minutes"].eq(15)]
    issued = confirmed_prices(frame).groupby(frame["date"]).max()
    shape = frame.pivot_table(index="date", columns="quarter", values="price_eur_mwh").reindex(columns=range(96)).dropna()
    shape = shape.sub(shape.median(axis=1), axis=0).clip(-250., 250.)
    features = frame.assign(block=frame["quarter"] // 16).groupby(["date", "block"])[CONTEXT_COLUMNS].mean().unstack()
    return shape, issued, features


def analog_timing(day, quarters, paths, history):
    shapes, issued, profiles = history
    available = available_error_days(day, shapes, issued)
    same = available[(available.day_of_week >= 5) == (day.day_of_week >= 5)]
    if len(same) >= MINIMUM_DAYS:
        available = same
    last_issue = issued.loc[available].max().isoformat() if len(available) else None
    audit = {"date": day.strftime("%Y-%m-%d"), "number_of_analogs": len(available), "latest_issue_utc": last_issue}
    if len(available) < MINIMUM_DAYS:
        return paths, audit
    current = profiles.loc[day].to_numpy()
    previous = profiles.loc[available].to_numpy()
    valid = np.isfinite(previous).all(axis=0) & np.isfinite(current)
    if not valid.any():
        return paths, audit
    scale = np.maximum(np.quantile(previous[:, valid], .85, axis=0) - np.quantile(previous[:, valid], .15, axis=0), 250.)
    distance = np.mean(np.square((previous[:, valid] - current[valid]) / scale), axis=1)
    age = (day - available).days.to_numpy()
    score = -.5 * distance - age / 14.
    analog = np.average(shapes.loc[available].to_numpy(), axis=0, weights=np.exp(score - score.max()))[quarters]
    curve = paths.mean(axis=0)
    return paths + .25 * (analog - np.median(analog) - (curve - np.median(curve))), audit


def timing_dispatch(study, policy, day, schedule, asset, costs, hours, context, base, rolling, stock, adaptive, analogs):
    audit = None
    if policy == "timing_agreement":
        return day_dispatch(study, schedule, asset, costs, hours, np.vstack([context, rolling]), adaptive,
                            groups=(len(context), len(rolling))), audit
    prices = context
    if policy == "timing_smooth":
        prices = smooth_correction(base, context)
    elif policy == "timing_analog":
        local = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        prices, audit = analog_timing(day, np.asarray(local.hour * 4 + local.minute // 15), context, analogs)
    elif policy == "timing_trade_penalty":
        # Add an uncertainty premium to the planning objective. Settlement still uses the actual wear cost.
        shape = context - np.median(context, axis=1, keepdims=True)
        premium = float(np.clip(.2 * np.quantile(shape.std(axis=0), .75), 0., 10.))
        costs = replace(costs, wear_eur_mwh_discharged=costs.wear_eur_mwh_discharged + premium)
    return day_dispatch(study, schedule, asset, costs, hours, prices, stock), audit


def agreed_target(original, first, second):
    """Allow a limited change when both forward curves favor the same direction."""
    lower, upper = sorted((first, second))
    if lower <= original <= upper:
        return original
    closer = lower if original < lower else upper
    return float(np.clip(closer, original - MAX_AGREED_MOVE_MWH, original + MAX_AGREED_MOVE_MWH))


def day_dispatch(study, schedule, asset, costs, hours, prices, reference=None, groups=None):
    if reference is None:
        reference = solve_dispatch(schedule["q50"].to_numpy(), hours, asset, costs, study.solver)
    return solve_dispatch(prices, hours, asset, costs, study.solver,
                          risk_weight=study.settings["risk_weight"], risk_reference=reference, forecast_group_sizes=groups)


def forward_curve(study, day, schedule):
    if day == study.dates[-1]:
        return np.empty(0), np.empty(0)
    following = study.sessions[day + pd.Timedelta(days=1)]
    shift = float(schedule["q50"].median() - study.forward.loc[schedule["delivery_utc"]].median())
    return (study.forward.loc[following["delivery_utc"]].to_numpy() + shift,
            following["duration_minutes"].to_numpy() / 60.)


def carry_target(study, policy, day, schedule, context, hours, asset, original, costs, weather_shapes):
    if day == study.dates[-1]:
        return original, 0.
    forward, following_hours = forward_curve(study, day, schedule)
    level = float(np.median(forward))
    mark = (level - study.costs.marginal_export_eur_mwh) * asset.discharge_efficiency
    if policy == "carry_neutral":
        return (1. - NEUTRAL_WEIGHT) * original + NEUTRAL_WEIGHT * study.battery.initial_soc_mwh, mark
    horizon = replace(asset, terminal_soc_mwh=study.battery.target_soc_mwh)
    bounds = (len(hours) - 1, *study.contract["overnight_bounds_mwh"])
    alternative = level + .5 * (forward - level)
    if policy == "carry_weather":
        shape = weather_shapes.get(day)
        if shape is None:
            return original, mark
        tomorrow = study.sessions[day + pd.Timedelta(days=1)]["delivery_utc"]
        delta = (shape.reindex(tomorrow).to_numpy() - (forward - level)).clip(-40., 40.)
        alternative = forward + .6 * np.nan_to_num(delta, nan=0.)
    targets = [solve_dispatch(np.r_[context.mean(axis=0), curve],
                              np.r_[hours, following_hours], horizon, costs, study.solver,
                              interim_soc_bounds=bounds).soc_mwh[len(hours) - 1] for curve in (forward, alternative)]
    return agreed_target(original, *targets), mark


def report_metrics(daily, bounds=None):
    metrics = summarize(daily, bounds)
    control = metrics[ADAPTIVE]
    pivot = daily.pivot(index="date", columns="policy", values="net_eur")
    deltas = pivot.sub(pivot[ADAPTIVE], axis=0).groupby(pivot.index.str[:7]).sum()
    for policy, row in metrics.items():
        gain = row["net_profit_eur"] - control["net_profit_eur"]
        row["gain_vs_adaptive_eur"] = gain
        row["gain_vs_adaptive_fraction"] = gain / control["net_profit_eur"]
        row["monthly_gain_vs_adaptive_eur"] = deltas[policy].to_dict()
        row["positive_months_vs_adaptive"] = int(deltas[policy].gt(.02).sum())
        row["worst_days_change_vs_adaptive_eur"] = row[TAIL] - control[TAIL]
        row["runtime_seconds"] = float(daily.loc[daily["policy"].eq(policy), "runtime_seconds"].sum())
    return metrics


def profit_targets(metrics):
    return {"profit": metrics["gain_vs_adaptive_fraction"] >= .005,
            "months": metrics["positive_months_vs_adaptive"] >= 4,
            "worst_days": metrics["worst_days_change_vs_adaptive_eur"] >= 0.}


def linked_benchmark(path, study, daily):
    settings = read_json(path / "benchmark.json")
    metadata = settings.get("benchmark_audit", [settings])
    if any(not entry["fixed_overnight_target"] or any(entry[key] != study.contract[key] for key in ("markets", "control_settings"))
           for entry in metadata):
        raise ValueError("The benchmark must use the same four auctions, asset, fees and charge policy")
    base = daily.loc[daily["policy"].eq("current")].set_index("date")
    net = base[["net_eur"]]
    bounds = benchmark_bounds(path / "blocks.csv", settings, study.contract, base, study.control, net)
    blocks = pd.read_csv(path / "blocks.csv")
    for policy, rows in daily.groupby("policy"):
        timeline = rows.set_index("date")
        np.testing.assert_allclose(rows["opening_soc_mwh"].to_numpy()[1:], rows["closing_soc_mwh"].to_numpy()[:-1], atol=1e-6, rtol=0.)
        for block in blocks.itertuples(index=False):
            window = timeline.loc[block.first:block.last]
            # At internal cuts the upper bound prices the candidate's actual carried charge.
            opening, closing = np.nan_to_num([block.opening_mark_eur_mwh, block.closing_mark_eur_mwh], nan=0.)
            cash = window["net_eur"].sum() + closing * window["closing_soc_mwh"].iat[-1] - opening * window["opening_soc_mwh"].iat[0]
            if cash > block.priced_upper_eur + .02:
                raise ValueError(f"The linked benchmark excludes {policy} in the block starting {block.first}")
    return bounds


def run(args):
    if args.end > HISTORICAL_END:
        raise ValueError("The experiment ends before the prospective validation")
    if args.start <= DESIGN_END < args.end:
        raise ValueError("Run development and historical evaluation separately")
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != experiment_fingerprint() or selection.get("development_dates", [None, None])[-1] != DESIGN_END
                or selection.get("policies") != list(args.policies) or not args.benchmark):
            raise ValueError("Evaluate a frozen development selection with its matched linked benchmark")
    study = load_study(args)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    reference_daily = pd.concat([pd.read_csv(path) for path in args.adaptive_reference], ignore_index=True)
    known = reference_daily.loc[reference_daily["policy"].eq(ADAPTIVE)].set_index("date")["net_eur"]
    policies = ("current", ADAPTIVE, *args.policies)
    components = {item for policy in policies for item in policy.split("+")}
    analogs = price_analogs(study) if "timing_analog" in components else None
    weather, weather_audit = second_day_price_shapes(study, args.weather_cache) if "carry_weather" in components else ({}, [])
    analog_audit = {}
    carried = dict.fromkeys(policies, float(study.control.at[study.dates[0], "opening_soc_mwh"]))
    held_value = dict.fromkeys(policies, 0.)
    records = []
    for day in study.dates:
        day_key = day.strftime("%Y-%m-%d")
        schedule, original = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        _, _, base, _, _, (rolling, context) = forecasts[day]
        before_solve = perf_counter()
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, original, study.solver)
        before_adaptive = perf_counter()
        adaptive = day_dispatch(study, schedule, original, costs, hours, context, stock)
        adaptive_seconds = perf_counter() - before_adaptive
        stock_seconds = before_adaptive - before_solve
        typical = study.control.loc[day]
        for policy in policies:
            started = perf_counter()
            asset = original
            mark = 0.
            if policy == "current":
                dispatch = stock
            elif policy == ADAPTIVE:
                dispatch = adaptive
            else:
                timing, _, carry = policy.partition("+")
                if policy in CARRY_POLICIES:
                    timing, carry = "", policy
                reference, adaptive_reference = stock, adaptive
                if carry:
                    asset = replace(original, initial_soc_mwh=carried[policy])
                    target, mark = carry_target(study, carry, day, schedule, context, hours, asset, original.target_soc_mwh, costs, weather)
                    asset = replace(asset, terminal_soc_mwh=target)
                    reference = solve_dispatch(schedule["q50"].to_numpy(), hours, asset, costs, study.solver)
                    if timing == "timing_agreement":
                        adaptive_reference = day_dispatch(study, schedule, asset, costs, hours, context, reference)
                if timing:
                    dispatch, audit = timing_dispatch(study, timing, day, schedule, asset, costs, hours, context, base, rolling,
                                                      reference, adaptive_reference, analogs)
                    if audit is not None:
                        analog_audit[day_key] = audit
                else:
                    dispatch = day_dispatch(study, schedule, asset, costs, hours, context, reference)
            planned = schedule.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
            result = study.replay(day, planned, asset, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            if policy in ("current", ADAPTIVE, *TIMING_POLICIES):
                runtime += stock_seconds
            if policy in (ADAPTIVE, "timing_agreement"):
                runtime += adaptive_seconds
            markets = market_opportunities(study, day, planned, asset)
            execution = verify_auction_execution(study, day, planned, result, asset, markets)
            net = float(result["net_eur"].sum())
            if policy == "current" and abs(net - typical["net_eur"]) >= .02:
                raise ValueError(f"{day_key}: original policy differs from the saved settlement")
            if policy == ADAPTIVE and abs(net - known.at[day_key]) >= .02:
                raise ValueError(f"{day_key}: adaptive policy differs from the saved settlement")
            closing = float(result["soc_mwh"].iat[-1])
            if not np.isclose(closing, asset.target_soc_mwh, atol=1e-6, rtol=0):
                raise ValueError(f"{day_key}: {policy} failed the shared closing charge rule")
            inventory = (closing - typical["closing_soc_mwh"]) * mark
            records.append({"date": day_key, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + typical["inventory_value_change_eur"] + inventory - held_value[policy],
                            "opening_soc_mwh": asset.initial_soc_mwh, "closing_soc_mwh": closing,
                            "recovery_mwh": float(result["deviation_mwh"].abs().sum()), "runtime_seconds": runtime,
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum())
                                            for m in AUCTIONS}})
            held_value[policy] = inventory
            carried[policy] = closing
        if (day - study.dates[0]).days % 5 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {day_key}", flush=True)
    daily = pd.DataFrame(records)
    np.testing.assert_allclose(list(carried.values()), study.control.at[study.dates[-1], "closing_soc_mwh"], atol=1e-6, rtol=0)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = report_metrics(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    if analogs is not None:
        audits["timing_analogs"] = list(analog_audit.values())
    if weather_audit:
        audits["second_day_weather"] = weather_audit
    write_json(args.output / "forecast_audit.json", audits)
    targets = {policy: profit_targets(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    write_json(args.output / "timing_carry_comparison.json", {**study.contract, "dates": [args.start, args.end],
               "design_end": DESIGN_END, "days": len(study.dates), "solver": study.solver[0], "perfect_foresight_eur": bounds,
               "submission_audit": "partial_fill_extrema", "experimental_code_sha256": experiment_fingerprint(),
               "results": metrics, "targets": targets})
    for name in policies:
        row = metrics[name]
        print(f"{name}: {row['gain_vs_adaptive_eur']:+.2f} EUR vs adaptive, "
              f"worst-day average {row['worst_days_change_vs_adaptive_eur']:+.2f} EUR", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--adaptive-reference", type=Path, nargs="+", required=True)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--selection", type=Path, help="Use the frozen development choice for evaluation dates")
    parser.add_argument("--weather-cache", type=Path, default=Path("data/raw/weather"))
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--start", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--end", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--policies", choices=TIMING_POLICIES + CARRY_POLICIES + COMBINED_POLICIES, nargs="+",
                        default=INITIAL_TIMING_POLICIES + INITIAL_CARRY_POLICIES)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
