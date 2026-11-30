"""Test confidence-weighted similar-day forecasts against the frozen 25% blend."""

import argparse
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_rule_report import summarize
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import TAIL, write_json
from bess_optimizer.day_ahead_adaptation import MINIMUM_DAYS, available_error_days
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import ADAPTIVE, DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch
from experiments.auction_timing_carry import experiment_fingerprint, linked_benchmark, price_analogs


CONTROL = "timing_analog"
WEIGHT = .25
POLICIES = ("match_weight", "consensus_weight", "period_weight", "skill_weight", "fixed_10", "fixed_45")
GATED = "gated_weight"


@dataclass(frozen=True)
class Match:
    distance: float
    count: float
    spread: np.ndarray


def match_quality(day, quarters, history):
    shapes, issued, profiles = history
    available = available_error_days(day, shapes, issued)
    same = available[(available.day_of_week >= 5) == (day.day_of_week >= 5)]
    if len(same) >= MINIMUM_DAYS:
        available = same
    if len(available) < MINIMUM_DAYS:
        return None
    current = profiles.loc[day].to_numpy()
    previous = profiles.loc[available].to_numpy()
    valid = np.isfinite(previous).all(axis=0) & np.isfinite(current)
    if not valid.any():
        return None
    scale = np.maximum(np.quantile(previous[:, valid], .85, axis=0) - np.quantile(previous[:, valid], .15, axis=0), 250.)
    distance = np.mean(np.square((previous[:, valid] - current[valid]) / scale), axis=1)
    score = -.5 * distance - (day - available).days.to_numpy() / 14.
    weights = np.exp(score - score.max())
    weights /= weights.sum()
    curves = shapes.loc[available].to_numpy()[:, quarters]
    spread = np.sqrt(weights @ np.square(curves - weights @ curves))
    return Match(float(weights @ distance), float(1. / (weights @ weights)), spread)


def published_skill(day, observations):
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
    present = [row for row in observations if row["issued"] is not None and row["issued"] < gate
               and day - pd.Timedelta(days=45) <= row["date"] < day]
    if len(present) < MINIMUM_DAYS:
        return WEIGHT, present
    age = np.array([(day - row["date"]).days for row in present])
    weights = np.exp(-age / 21.)
    squared = np.array([row["squared"] for row in present])
    benefit = np.array([row["benefit"] for row in present])
    penalty = 8. * np.median(squared)
    denominator = weights @ squared + penalty
    learned = (weights @ benefit + WEIGHT * penalty) / denominator if denominator > 0 else WEIGHT
    return float(np.clip(learned, 0., .65)), present


def shape_observation(day, issued, context, adjustment, prices):
    mean = context.mean(axis=0)
    mean = mean - np.median(mean)
    actual = prices - np.median(prices)
    rank = pd.Series(mean).rank(pct=True).to_numpy()
    weights = 1. + 4. * np.square(rank - .5)
    return {"date": day, "issued": issued, "squared": float(np.mean(weights * adjustment ** 2)),
            "benefit": float(np.mean(weights * adjustment * (actual - mean)))}


def blend_weights(match, context, skill, *, cutoff=None):
    # None means the fixed policy itself fell back to the adaptive price paths.
    if match is None:
        return dict.fromkeys((*POLICIES, GATED), WEIGHT)
    closeness = .10 + .50 * np.exp(-2.5 * match.distance)
    forecast_spread = (context - np.median(context, axis=1, keepdims=True)).std(axis=0)
    evidence = min(1., np.sqrt(match.count / 12.))
    variance = forecast_spread ** 2 + 25.
    relative = variance / (variance + evidence ** -2 * (match.spread ** 2 + 25.))
    period = np.convolve(np.pad(relative, 1, mode="edge"), [.25, .50, .25], mode="valid")
    return {"match_weight": closeness, "consensus_weight": float(np.clip(2. * closeness * relative.mean(), .05, .65)),
            "period_weight": np.clip(2. * closeness * period, .05, .65), "skill_weight": skill,
            "fixed_10": .10, "fixed_45": .45, GATED: .45 if cutoff is not None and match.distance < cutoff else .10}


def source_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode() + experiment_fingerprint().encode()).hexdigest()


def read_control(study, replay):
    report = read_json(replay / "timing_carry_comparison.json")
    dates = study.dates.strftime("%Y-%m-%d").tolist()
    if (report["dates"] != [dates[0], dates[-1]] or report["days"] != len(dates)
            or report["submission_audit"] != "partial_fill_extrema"
            or any(report[key] != value for key, value in study.contract.items())):
        raise ValueError("The archived four-auction control must match the period, archives, costs and battery limits")
    daily = pd.read_csv(replay / "daily.csv")
    known = daily.loc[daily["policy"].isin(("current", ADAPTIVE, CONTROL))].copy()
    for policy, rows in known.groupby("policy"):
        if sorted(rows["date"]) != dates:
            raise ValueError(f"The saved {policy} needs one settlement for every date")
        fields = ["opening_soc_mwh", "closing_soc_mwh"]
        np.testing.assert_allclose(rows.sort_values("date")[fields], study.control.loc[study.dates, fields], atol=1e-6, rtol=0.)
    if set(known["policy"]) != {"current", ADAPTIVE, CONTROL}:
        raise ValueError("The replay needs the original, adaptive and 25% reference policies")
    return known


def score(daily, bounds):
    metrics = summarize(daily, bounds)
    base = metrics[CONTROL]
    paired = daily.pivot(index="date", columns="policy", values="net_eur")
    monthly = paired.sub(paired[CONTROL], axis=0).groupby(paired.index.str[:7]).sum()
    for policy, value in metrics.items():
        gain = value["net_profit_eur"] - base["net_profit_eur"]
        value.update(gain_vs_fixed_eur=gain, gain_vs_fixed_fraction=gain / base["net_profit_eur"],
                     monthly_gain_vs_fixed_eur=monthly[policy].to_dict(), positive_months_vs_fixed=int(monthly[policy].gt(.02).sum()),
                     worst_days_change_vs_fixed_eur=value[TAIL] - base[TAIL])
    return metrics


def target_checks(row):
    return {"profit": row["gain_vs_fixed_fraction"] >= .005, "months": row["positive_months_vs_fixed"] >= 4,
            "worst_days": row["worst_days_change_vs_fixed_eur"] >= 0.}


def run(args):
    if args.end > HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep development, historical evaluation and the prospective validation separate")
    cutoff = args.match_distance_cutoff
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != source_fingerprint() or selection.get("policies") != list(args.policies)
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark):
            raise ValueError("Use a frozen development selection and the matched benchmark")
        if cutoff is not None and cutoff != selection.get("match_distance_cutoff"):
            raise ValueError("The matching cutoff must follow the frozen selection")
        cutoff = selection.get("match_distance_cutoff")
    if GATED in args.policies and (cutoff is None or not np.isfinite(cutoff) or cutoff <= 0.):
        raise ValueError("The gated weight requires a finite positive distance cutoff")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    observations = []
    for path in args.skill_history:
        for item in read_json(path):
            observations.append({**item, "date": pd.Timestamp(item["date"]),
                                 "issued": pd.Timestamp(item["issued"]) if item["issued"] else None})
    if any(row["date"] >= study.dates[0] for row in observations) or len({row["date"] for row in observations}) != len(observations):
        raise ValueError("Warm-up results must be unique and precede the replay window")
    observations_at_start = len(observations)
    fixed_rows = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    records, weight_audit = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, asset = study.plan(day)
        hours = schedule["duration_minutes"].to_numpy() / 60.
        timeline = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
        quarters = np.asarray(timeline.hour * 4 + timeline.minute // 15)
        context = forecasts[day][-1][1]
        fixed, audit = analog_timing(day, quarters, context, history)
        adjustment = (fixed[0] - context[0]) / WEIGHT
        match = match_quality(day, quarters, history)
        skill, eligible = published_skill(day, observations)
        weights = blend_weights(match, context, skill, cutoff=cutoff)
        audit["skill_latest_issue_utc"] = max((row["issued"] for row in eligible), default=None)
        if audit["skill_latest_issue_utc"] is not None:
            audit["skill_latest_issue_utc"] = audit["skill_latest_issue_utc"].isoformat()
        weight_audit.append({**audit, "distance": match.distance if match else None,
                             "effective_days": match.count if match else None,
                             "mean_weights": {name: float(np.mean(weights[name])) for name in args.policies}})
        stock = scheduled_dispatch((schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy(), hours, asset, study.solver)
        markets = market_opportunities(study, day, schedule, asset)
        for policy in args.policies:
            started = perf_counter()
            prices = context + weights[policy] * adjustment
            if np.allclose(prices, fixed, rtol=0., atol=1e-10):
                records.append({**fixed_rows.loc[label].to_dict(), "date": label, "policy": policy})
                continue
            dispatch = day_dispatch(study, schedule, asset, costs, hours, prices, stock)
            planned = schedule.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
            result = study.replay(day, planned, asset, auction_scenario_policy=auction_paths)
            runtime = perf_counter() - started
            execution = verify_auction_execution(study, day, planned, result, asset, markets)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": asset.initial_soc_mwh, "closing_soc_mwh": asset.target_soc_mwh,
                            "runtime_seconds": runtime, "recovery_mwh": float(result["deviation_mwh"].abs().sum()),
                            **execution, **{f"{m.lower()}_filled_mwh": float(result[f"{m.lower()}_filled_mwh"].abs().sum())
                                            for m in AUCTIONS}})
        # Clearing-price labels enter the fit only when their report precedes a later gate.
        issued = history[1].get(day)
        if match is not None and pd.notna(issued):
            observations.append(shape_observation(day, issued, context, adjustment, schedule["price_eur_mwh"].to_numpy()))
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Replayed the four auctions through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", {**audits, "blend_weights": weight_audit})
    write_json(args.output / "published_skill.json", [{**row, "date": row["date"].isoformat(), "issued": row["issued"].isoformat()}
               for row in observations[observations_at_start:]])
    targets = {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}
    write_json(args.output / "timing_confidence_comparison.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "code_sha256": source_fingerprint(), "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
               "match_distance_cutoff": cutoff, "selection": selection,
               "solver": study.solver[0], "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": bounds,
               "results": metrics, "targets": targets})
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"))
    parser.add_argument("--policies", nargs="+", choices=(*POLICIES, GATED), default=POLICIES)
    parser.add_argument("--match-distance-cutoff", type=float)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--skill-history", type=Path, nargs="*", default=())
    run(parser.parse_args())


if __name__ == "__main__":
    main()
