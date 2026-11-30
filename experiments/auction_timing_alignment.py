"""Replay similar-day prices aligned to the expected timing of net demand."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_adaptation import MINIMUM_DAYS, available_error_days
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.forecast import feature_frame
from bess_optimizer.fundamental_history import saved_archive
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import match_quality, read_control, score, target_checks
from experiments.auction_timing_error_boost import amplify_nearest
from experiments.auction_timing_feedback import feedback_paths, make_observation
from experiments.auction_timing_market_lag import code_fingerprint as market_fingerprint, lag_market_profiles, use_market_shape
from experiments.auction_timing_neighborhood import neighbor_distances


POLICY = "aligned_timing"
QUARTERS = np.arange(96)
ALIGNMENT_WINDOWS = ((32, 58), (60, 84), (78, 94))


def code_fingerprint():
    source = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(source + market_fingerprint().encode()).hexdigest()


def align_price_curves(quarter, prior_prices, prior_demand, target_demand):
    offsets = []
    allowable = np.arange(-4, 5)
    centers = []
    for start, end in ALIGNMENT_WINDOWS:
        centers.append((start + end) / 2.)
        band = np.arange(start, end)
        current = target_demand[band]
        standard = max(600., current.std())
        shifted = prior_demand[:, np.clip(band[None, :] + allowable[:, None], 0, 95)]
        relative = shifted - shifted.mean(axis=2, keepdims=True)
        error = relative - (current - current.mean())
        loss = np.mean(np.square(error / standard), axis=2) + .025 * allowable ** 2
        offsets.append(allowable[loss.argmin(axis=1)])
    curves = []
    for values, shifts in zip(prior_prices, np.array(offsets).T, strict=True):
        lag = np.interp(quarter, [0, *centers, 95], np.r_[0, shifts, 0])
        curves.append(np.interp(quarter + .8 * lag, QUARTERS, values))
    return np.asarray(curves), np.asarray(offsets)


def aligned_paths(day, quarter, context, fixed, feature_sets, history, demand, feedback):
    shapes, issued, profile = history
    available = available_error_days(day, shapes, issued)
    weekdays = available[(available.day_of_week < 5) == (day.day_of_week < 5)]
    if len(weekdays) >= MINIMUM_DAYS:
        available = weekdays
    available = available.intersection(demand.index)
    audit = {"number_matched": len(available)}
    if len(available) < MINIMUM_DAYS or day not in demand.index:
        return fixed, audit
    da, _, da_issue, _ = feature_sets
    if day in da_issue.index:
        profile = profile.join(da.fillna(0.))
    profile = profile.fillna({name: 0. for name in profile.columns if name[0] == "lagged_da"})
    previous, current = profile.loc[available], profile.loc[day]
    _, raw = neighbor_distances(previous.to_numpy(), current.to_numpy())
    if not raw.shape[1]:
        return fixed, audit
    groups = previous.columns.get_level_values(0).unique()
    centered_history = pd.concat([previous[group].sub(previous[group].mean(axis=1), axis=0) for group in groups], axis=1)
    centered_current = pd.concat([current[group] - current[group].mean() for group in groups])
    _, relative = neighbor_distances(centered_history.to_numpy(), centered_current.to_numpy())
    distance = .4 * raw.mean(axis=1) + .6 * relative.mean(axis=1) if relative.shape[1] else raw.mean(axis=1)
    scores = -2. * distance - (day - available).days.to_numpy() / 14.
    weights = np.exp(scores - scores.max())
    weights /= weights.sum()
    effective_days = 1. / np.sum(weights ** 2)
    if effective_days < 4.:
        return fixed, audit
    shifted, offsets = align_price_curves(quarter, shapes.loc[available].to_numpy(),
                                          demand.loc[available].to_numpy(), demand.loc[day].to_numpy())
    analog = np.average(shifted, axis=0, weights=weights)
    expected = context.mean(axis=0)
    closest = context + .40 * ((analog - np.median(analog)) - (expected - np.median(expected)))
    quality = match_quality(day, quarter, (shapes, issued, profile))
    paths, blend = amplify_nearest(context, closest, fixed, feedback, effective_days, quality)
    audit.update(effective_days=float(effective_days), blend=blend, latest_issue_utc=issued.loc[available].max().isoformat(),
                 lag_da_issue_utc=da_issue.at[day].isoformat() if day in da_issue.index else None,
                 mean_shift_quarters=np.average(np.abs(offsets), axis=1, weights=weights).tolist())
    return paths["reliable_error"], audit


def run(args):
    if not args.start <= args.end <= HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep development and historical evaluation separate and end in November")
    warmup_hashes = [fingerprint(path) for path in args.warmup]
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policy") != POLICY or not args.benchmark
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END
                or (args.start, args.end) == PRIMARY_DATES and selection.get("evaluation_warmup_sha256") != warmup_hashes):
            raise ValueError("Use the development selection and matched benchmark and warm-up")
    if args.warmup_begin and (args.warmup_begin >= args.start or args.start > DESIGN_END or args.warmup):
        raise ValueError("Earlier reconstructed data is for development only")
    first = args.warmup_begin or args.start
    all_dates = load_study(argparse.Namespace(**{**vars(args), "start": first}))
    dates = all_dates.dates[all_dates.dates >= pd.Timestamp(args.start)]
    study = replace(all_dates, dates=dates)
    known = read_control(study, args.control_replay)
    history = price_analogs(study)
    features = lag_market_profiles(study.market_inputs[0])
    archive = saved_archive(study.settings)
    net_demand = feature_frame(*study.market_inputs, as_of=Market.DAY_AHEAD, fundamental_archive=archive)
    net_demand = net_demand.loc[net_demand["duration_minutes"].eq(15)]
    net_demand = net_demand.pivot_table(index="date", columns="quarter", values="net_demand").reindex(columns=QUARTERS).dropna()
    forecasts, audits = forecast_months(all_dates, adaptive_errors=True)
    observations = []
    for path in args.warmup:
        observations.extend({**row, "day": pd.Timestamp(row["day"]), "issued": pd.Timestamp(row["issued"])} for row in read_json(path))
    if any(row["day"] >= study.dates[0] for row in observations) or len({row["day"] for row in observations}) != len(observations):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    first_observation = len(observations)
    records, decisions = [], []
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    for day in all_dates.dates:
        raw = study.sessions[day]
        local = pd.DatetimeIndex(raw["delivery_utc"]).tz_convert(MADRID)
        quarter = np.asarray(local.hour * 4 + local.minute // 15)
        context = forecasts[day][-1][1]
        fixed, _ = analog_timing(day, quarter, context, history)
        corrected, audit = feedback_paths(day, quarter, context, fixed, observations)
        observation = make_observation(day, history[1].get(day), quarter, context, fixed, raw["price_eur_mwh"].to_numpy())
        if observation is not None:
            observations.append(observation)
        if day < dates[0]:
            continue
        feedback = corrected["shape_feedback"]
        prices, alignment = aligned_paths(day, quarter, context, fixed, features, history, net_demand, feedback)
        if prices is fixed:
            fallback, fallback_audit = use_market_shape(day, quarter, context, fixed, feedback, history, features, ("lagged_da_match",))
            prices = fallback["lagged_da_match"]
            alignment["fallback"] = fallback_audit["lagged_da_match"]
        decisions.append({**audit, "alignment": alignment})
        schedule, battery = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        reference = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, battery, study.solver)
        opportunities = market_opportunities(study, day, schedule, battery)
        started = perf_counter()
        plan = day_dispatch(study, schedule, battery, costs, hours, prices, reference)
        submitted = schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)
        result = study.replay(day, submitted, battery, auction_scenario_policy=auction_paths)
        runtime = perf_counter() - started
        executed = verify_auction_execution(study, day, submitted, result, battery, opportunities)
        net = float(result["net_eur"].sum())
        records.append({"date": day.strftime("%Y-%m-%d"), "policy": POLICY, "net_eur": net,
                        "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                        "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": battery.target_soc_mwh,
                        "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()), **executed,
                        **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum()) for market in AUCTIONS}})
        if (day - dates[0]).days % 7 == 0 or day == dates[-1]:
            print(f"Replayed the four auctions through {day:%Y-%m-%d}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    results = score(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "alignment_decisions": decisions})
    write_json(args.output / "published_feedback.json", [{**row, "day": row["day"].isoformat(), "issued": row["issued"].isoformat()}
               for row in observations[first_observation:]])
    write_json(args.output / "timing_alignment_comparison.json",
               {**study.contract, "dates": [args.start, args.end], "days": len(dates), "code_sha256": code_fingerprint(),
                "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"), "selection": selection,
                "fundamental_forecast_receipt_times": archive is not None, "warmup_begin": args.warmup_begin or None,
                "warmup_sha256": warmup_hashes, "solver": study.solver[0], "submission_audit": "partial_fill_extrema",
                "perfect_foresight_eur": bounds, "results": results,
                "targets": target_checks(results[POLICY]) if (args.start, args.end) == PRIMARY_DATES else {}})
    result = results[POLICY]
    print(f"{POLICY}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--warmup-begin", default="", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d") if value else "")
    parser.add_argument("--warmup", nargs="*", type=Path, default=[])
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--solver", default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
