"""Screen recent imbalance conditions as a predictor of IDA2 recovery prices."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths
from bess_optimizer.auction_validation import policy_fingerprint, write_json
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import parse_csv_source, read_source
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import LOOKBACK_DAYS, RECOVERY_QUARTERS, code_fingerprint as risk_fingerprint, spread_library
from experiments.ida2_recovery_signal import (
    CONTEXT, FLOOR_SCALE, PUBLICATION_BUFFER_DAYS, QUARTERS, published_context, score_predictions,
)
from experiments.ida2_weather_recovery import distances, forecast_report, rank_orders


AUCTION, REGIME = POLICIES = ("partial_auction_analogs", "recent_imbalance_analogs")
CONSENSUS = "agreed_recovery_analogs"
REGIME_WINDOW_DAYS = 14
MIN_REGIME_DAYS = 7
MIN_ANALOGS = 20
REGIME_WEIGHT = 1.5
REGIME_SCALE = np.array([18., 18., .15, .15])


def selection_settings(policies, solver):
    paths = (Path(__file__), Path(__file__).with_name("ida2_weather_recovery.py"))
    source = b"".join(path.read_text(encoding="utf-8").encode() for path in paths)
    return {"development_dates": [START, DESIGN_END], "policies": list(policies), "solver": solver,
            "paths": PATHS, "minimum_analogs": MIN_ANALOGS, "regime_scale": REGIME_SCALE.tolist(), "regime_weight": REGIME_WEIGHT,
            "regime_window_days": REGIME_WINDOW_DAYS, "minimum_regime_days": MIN_REGIME_DAYS, "settlement_lookback_days": LOOKBACK_DAYS,
            "settlement_buffer_days": PUBLICATION_BUFFER_DAYS, "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH,
            "minimum_gain_eur": MIN_GAIN_EUR, "code_sha256": sha256(source + risk_fingerprint().encode() + policy_fingerprint().encode()).hexdigest()}


def partial_market_context(panel, complete):
    entries = []
    for day, rows in panel.groupby("date", sort=True):
        periods = pd.DatetimeIndex(Market.IDA2.periods(day.date()))
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(periods) or rows["da"].isna().any():
            continue
        late = rows.loc[rows["quarter"].isin(QUARTERS), "da"]
        if len(late) != len(QUARTERS):
            continue
        da = rows["da"]
        ida1 = complete.loc[day, ["late_ida1_spread", "ida1_shift_vs_day"]].to_numpy() if day in complete.index else (np.nan, np.nan)
        entries.append((day, late.mean(), late.mean() - da.mean(), da.quantile(.9) - da.quantile(.1), *ida1, float(day.weekday() >= 5)))
    return pd.DataFrame(entries, columns=["date", *CONTEXT]).set_index("date")


def recent_conditions(library, dates):
    """Use delivery-stamped outcomes only once their lag has elapsed."""
    values = library.to_numpy().reshape(len(library), 2, len(RECOVERY_QUARTERS))
    signed = np.clip(values, -150., 150.).mean(axis=2)
    discount = (values < -25.).mean(axis=2)
    daily = pd.DataFrame(np.column_stack((signed, discount)), index=library.index)
    calendar = pd.date_range(min(dates.min(), library.index.min()), max(dates.max(), library.index.max()))
    delayed = daily.reindex(calendar).shift(PUBLICATION_BUFFER_DAYS)
    return delayed.rolling(REGIME_WINDOW_DAYS, min_periods=MIN_REGIME_DAYS).mean().dropna()


def market_distances(values, current):
    present = np.isfinite(current) & np.isfinite(values).any(axis=0)
    shared = np.isfinite(values[:, present])
    expected = values[:, present]
    scale = np.maximum(np.nanquantile(expected, .8, axis=0) - np.nanquantile(expected, .2, axis=0), FLOOR_SCALE[present])
    square = np.square(np.clip((expected - current[present]) / scale, -5., 5.))
    return np.where(shared, square, 1.).mean(axis=1)


def regime_ensembles(day, library, market, conditions):
    if day not in market.index or day not in conditions.index:
        return {}, pd.DatetimeIndex([])
    earlier = library.loc[day - pd.Timedelta(days=LOOKBACK_DAYS):day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)]
    eligible = earlier.index.intersection(market.index).intersection(conditions.index)
    if len(eligible) < MIN_ANALOGS:
        return {}, eligible
    distances_to_market = market_distances(market.loc[eligible, CONTEXT].to_numpy(), market.loc[day, CONTEXT].to_numpy())
    adjacent = distances(conditions.loc[eligible].to_numpy(), conditions.loc[day].to_numpy(), REGIME_SCALE)
    market_weight = -3. * distances_to_market - (day - eligible).days.to_numpy() / 45.
    results = {}
    blocks = earlier.loc[eligible].to_numpy().reshape(len(eligible), 2, len(RECOVERY_QUARTERS))
    for policy, weights in ((AUCTION, market_weight), (REGIME, market_weight - REGIME_WEIGHT * adjacent)):
        weights = np.exp(weights - weights.max())
        weights = .8 * weights / weights.sum() + .2 / len(weights)
        results[policy] = blocks, weights, eligible[-1]
    return results, eligible


def agreed_orders(rankings, original):
    (first, audit), (second, other) = rankings[AUCTION], rankings[REGIME]
    if all(np.array_equal(left, right, equal_nan=True) for left, right in zip(first, second, strict=True)):
        return first, {**audit, "forecast_gain_eur": min(audit["forecast_gain_eur"], other["forecast_gain_eur"])}
    return original, {**audit, "choice": "current", "forecast_gain_eur": 0.,
                      "selected_recovery_mwh": audit["reference_recovery_mwh"], "rankings_disagree": True}


def replay(args, predictions, settings):
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, forwards, history_audit = recourse_inputs(replace(study, dates=pd.date_range(START, study.dates[-1])))
    prepared, rankings, decisions = {}, {}, []

    def options(policy, day, _i, stage):
        later = forwards.get(day)
        if day not in predictions or stage[2] is None or later is None or later[2] is None:
            return {"auction_scenario_policy": auction_paths}
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in later[0] or not later[0]["gate"].eq(gate).all():
            raise ValueError("The IDA3 forecast must be available before IDA2")
        ensembles, eligible, _ = predictions[day]
        if day not in prepared:
            stages = {ROOT: stage, LATER: later}
            draws = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
            pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)[LATER] if draws is not None else None
            prepared[day] = draws, pool
        draws, pool = prepared[day]
        if draws is None:
            return {"auction_scenario_policy": auction_paths}
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            key = day, position.tobytes(), offered.tobytes(), limits.tobytes()
            if key not in rankings:
                ranked = rank_orders(study, stage, later, draws, pool, ensembles, delivery, position, battery, offered, limits)
                rankings[key] = {**ranked, CONSENSUS: agreed_orders(ranked, (offered, limits))}
            order, audit = rankings[key][policy]
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "settlement_days": len(eligible),
                              "latest_settlement_day": eligible[-1].strftime("%Y-%m-%d"), "changed_quarters": int(np.count_nonzero(order[0] != offered)), **audit})
            return order

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "replay.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "results": metrics, "selection": settings, "perfect_foresight_eur": bounds,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {},
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"),
               "forecast_audit": {**audit, "joint_history": history_audit}})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def run(args):
    settings = selection_settings(args.policies, args.solver)
    if (args.start, args.end) != (START, DESIGN_END) and not (
            DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.baseline and args.selection and args.benchmark
            and read_json(args.selection) == settings):
        raise ValueError("Historical evaluation requires a frozen recovery rule and the matched benchmark")
    auctions = parse_csv_source(read_source(args.auctions)[0], args.auctions)
    prices = parse_csv_source(read_source(args.esios)[0], args.esios)
    complete, panel = published_context(auctions, args.end)
    market = partial_market_context(panel, complete)
    spreads = spread_library(panel, prices)
    conditions = recent_conditions(spreads, market.index)
    predictions = {}
    for day in pd.date_range(args.start, args.end):
        ensemble, eligible = regime_ensembles(day, spreads, market, conditions)
        if ensemble:
            predictions[day] = ensemble, eligible, False
    forecast = forecast_report(predictions, spreads)
    report = {"dates": [args.start, args.end], "scored_days": 0, "scored_days_without_ida1": 0, "late_quarters": {},
              "settlement_buffer_days": PUBLICATION_BUFFER_DAYS, "regime_window_days": REGIME_WINDOW_DAYS,
              "market_sha256": fingerprint(args.auctions), "imbalance_sha256": fingerprint(args.esios)}
    if not forecast.empty:
        covered = pd.Index(forecast["date"].unique())
        report.update(scored_days=len(covered), scored_days_without_ida1=len(covered.difference(complete.index)),
                      late_quarters=score_predictions(forecast), last_quarter=score_predictions(forecast.loc[forecast["quarter"].eq(95)]),
                      monthly={key: score_predictions(rows) for key, rows in forecast.groupby(forecast["date"].dt.strftime("%Y-%m"))})
    write_json(args.output / "summary.json", report)
    atomic_write(args.output / "forecasts.csv", forecast.to_csv(index=False).encode())
    print(report["late_quarters"])
    if args.baseline:
        replay(args, predictions, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("auctions", "esios", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in ("baseline", "control", "control-replay", "gas", "benchmark", "selection"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--policies", choices=(*POLICIES, CONSENSUS), nargs="+", default=[*POLICIES, CONSENSUS])
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    sources = (args.baseline, args.control, args.control_replay)
    if any(sources) and not all(sources):
        parser.error("The replay requires --baseline, --control and --control-replay together")
    run(args)


if __name__ == "__main__":
    main()
