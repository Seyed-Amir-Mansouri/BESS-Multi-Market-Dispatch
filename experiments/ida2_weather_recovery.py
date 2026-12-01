"""Test archived weather for valuing charge recovery when IDA2 bids are chosen."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths, recovery_index
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.weather import MODEL, fetch_run
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_fill_balance import order_menu
from experiments.ida2_move_execution import HISTORY_START, keep_if_withdrawn
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import (
    LOOKBACK_DAYS, POLICIES as PRICE_POLICIES, code_fingerprint as risk_fingerprint,
    cash_under_prices, recovery_prices, risk_adjusted_gain, settlement_exposure, spread_library,
)
from experiments.ida2_recovery_signal import (
    CONTEXT, FLOOR_SCALE, PUBLICATION_BUFFER_DAYS, published_context, score_predictions, weighted_quantiles,
)
from experiments.ida2_weather_pilot import WEATHER_LAG, runs_at_gate


AUCTION, MORNING, AFTERNOON = POLICIES = ("recovery_auction_only", "recovery_morning_weather", "recovery_afternoon_weather")
WEATHER_SIGNALS = ("late_wind", "evening_wind_ramp", "late_heat", "afternoon_sun")
WEATHER_SCALE = np.array([1.5, 1.5, 3., 90.])
MIN_ANALOGS = 20
WEATHER_WEIGHT = 1.5


def weather_context(panel, morning_cache, afternoon_cache):
    values, hashes, issues = {MORNING: {}, AFTERNOON: {}}, {}, {}
    for day, rows in panel.groupby("date", sort=True):
        runs = runs_at_gate(day.date())
        if runs is None:
            continue
        for policy, run, cache in zip((MORNING, AFTERNOON), runs, (morning_cache, afternoon_cache), strict=True):
            file = cache / f"{MODEL}_{run:%Y%m%dT%H}_spain.json" if cache is not None else None
            if file is None or not file.is_file():
                continue
            quarters = rows["quarter"].to_numpy()
            positions = pd.DatetimeIndex(rows["delivery_utc"]).floor("h")
            _, weather = fetch_run(run, cache)
            forecast = weather.reindex(positions).to_numpy()
            late, early, solar = quarters >= 88, (quarters >= 72) & (quarters < 84), (quarters >= 48) & (quarters < 76)
            if not (late.sum() == 8 and early.sum() == 12 and solar.sum() == 28 and np.isfinite(forecast).all()):
                continue
            temperature, wind, sun = forecast.T
            values[policy][day] = (wind[late].mean(), wind[late].mean() - wind[early].mean(),
                                   np.maximum(18. - temperature[late], 0.).mean(), sun[solar].mean())
            issues[(policy, day)] = run + WEATHER_LAG
            hashes[file.name] = fingerprint(file)
    frames = {policy: pd.DataFrame.from_dict(known, orient="index", columns=WEATHER_SIGNALS) for policy, known in values.items()}
    return frames, hashes, issues


def distances(values, current, floors):
    scale = np.maximum(np.quantile(values, .8, axis=0) - np.quantile(values, .2, axis=0), floors)
    return np.square(np.clip((values - current) / scale, -5., 5.)).mean(axis=1)


def analog_ensembles(day, library, context, weather):
    if day not in context.index or day not in weather[MORNING].index:
        return {}, pd.DatetimeIndex([])
    earlier = library.loc[day - pd.Timedelta(days=LOOKBACK_DAYS):day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)]
    eligible = earlier.index.intersection(context.index).intersection(weather[MORNING].index)
    if len(eligible) < MIN_ANALOGS:
        return {}, eligible
    markets = context.loc[eligible, CONTEXT].to_numpy()
    auction_distance = distances(markets, context.loc[day, CONTEXT].to_numpy(), FLOOR_SCALE)
    market_log_weight = -3. * auction_distance - (day - eligible).days.to_numpy() / 45.
    morning = weather[MORNING].loc[eligible].to_numpy()
    blocks = earlier.loc[eligible].to_numpy().reshape(len(eligible), 2, -1)
    ensembles = {}
    for policy in POLICIES:
        log_weight = market_log_weight
        if policy != AUCTION:
            vintage = weather[policy] if day in weather[policy].index else weather[MORNING]
            log_weight = log_weight - WEATHER_WEIGHT * distances(morning, vintage.loc[day].to_numpy(), WEATHER_SCALE)
        weights = np.exp(log_weight - log_weight.max())
        weights = .8 * weights / weights.sum() + .2 / len(weights)
        ensembles[policy] = blocks, weights, eligible[-1]
    return ensembles, eligible


def forecast_report(predictions, library):
    records = []
    for day, (ensembles, _, _) in predictions.items():
        if day not in library.index:
            continue
        for policy, (blocks, weights, last) in ensembles.items():
            quantiles = weighted_quantiles(blocks.reshape(len(blocks), -1), weights)
            for key, observed, forecast in zip(library.columns, library.loc[day], quantiles, strict=True):
                direction, quarter = key
                records.append({"date": day, "policy": policy, "direction": direction, "quarter": int(quarter),
                                "latest_settlement_day": last, "observed": observed, **dict(zip(("low", "median", "high"), forecast, strict=True))})
    return pd.DataFrame(records)


def rank_orders(study, stage, later, draws, pool, ensembles, timeline, position, battery, offered, limits):
    if not timeline.equals(stage[0].index):
        raise ValueError("IDA2 orders must match the fixed charge plan")
    recovery = recovery_index(timeline)
    _, estimate, (depth, _, _) = stage
    caps = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(estimate, study.auction))
    scenario_prices = {policy: recovery_prices(stage, recovery, ensemble, PRICE_POLICIES[2]) for policy, ensemble in ensembles.items()}
    original = offered, limits
    inputs = study, position, battery, recovery, stage, later, draws, pool
    cache = {}
    original_cash, original_change = settlement_exposure(*inputs, *original, cache)
    reference_recovery = float(np.abs(original_change).sum(axis=1).mean())
    original_value = {policy: cash_under_prices(original_cash, original_change, up, down)
                      for policy, (up, down, _) in scenario_prices.items()}
    audits = {policy: {"choice": "current", "alternatives": 0, "forecast_gain_eur": 0.,
                       "reference_recovery_mwh": reference_recovery, "selected_recovery_mwh": reference_recovery} for policy in ensembles}
    orders = dict.fromkeys(ensembles, original)
    for action, proposed, limit in order_menu(offered, limits, timeline, position, caps, quotes, battery, True):
        if action == "current":
            continue
        cash, change = settlement_exposure(*inputs, proposed, limit, cache)
        expected_recovery = float(np.abs(change).sum(axis=1).mean())
        if expected_recovery > reference_recovery + MAX_EXTRA_RECOVERY_MWH:
            continue
        for policy, (up, down, weights) in scenario_prices.items():
            audit = audits[policy]
            audit["alternatives"] += 1
            difference = cash_under_prices(cash, change, up, down) - original_value[policy]
            gain = risk_adjusted_gain(difference, weights, study.settings["risk_weight"])
            if gain > max(MIN_GAIN_EUR, audit["forecast_gain_eur"]):
                orders[policy] = proposed, limit
                audit.update(choice=action, forecast_gain_eur=gain, selected_recovery_mwh=expected_recovery)
    return {policy: keep_if_withdrawn(original, orders[policy], audit) for policy, audit in audits.items()}


def run(args):
    source = b"".join(Path(__file__).with_name(name).read_bytes() for name in (Path(__file__).name, "ida2_weather_pilot.py"))
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies), "paths": PATHS,
                "minimum_gain_eur": MIN_GAIN_EUR, "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH,
                "weather_weight": WEATHER_WEIGHT, "weather_scale": WEATHER_SCALE.tolist(), "minimum_analogs": MIN_ANALOGS,
                "weather_assumed_delay_minutes": WEATHER_LAG.total_seconds() / 60., "weather_receipt_verified": False,
                "settlement_lookback_days": LOOKBACK_DAYS, "settlement_publication_buffer_days": PUBLICATION_BUFFER_DAYS,
                "code_sha256": sha256(source + risk_fingerprint().encode()).hexdigest()}
    if (args.start, args.end) != (START, DESIGN_END) and not (
            DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark
            and read_json(args.selection) == settings):
        raise ValueError("Historical evaluation requires a frozen weather rule and the matched benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    context, panel = published_context(study.market_inputs[0], args.end)
    library = spread_library(panel, study.market_inputs[1])
    weather, weather_hashes, issues = weather_context(panel, args.morning_cache, args.afternoon_cache)
    predictions = {}
    for day in study.dates:
        ensembles, eligible = analog_ensembles(day, library, context, weather)
        if ensembles:
            predictions[day] = ensembles, eligible, day in weather[AFTERNOON].index
    output = forecast_report(predictions, library)
    forecasts = {"matched_days": len(predictions), "afternoon_days": sum(used for _, _, used in predictions.values()),
                 "weather_sha256": weather_hashes, "settings": settings}
    if not output.empty:
        forecasts.update(all_recovery_quarters=score_predictions(output), last_quarter=score_predictions(output.loc[output["quarter"].eq(95)]),
                         monthly={month: score_predictions(rows) for month, rows in output.groupby(output["date"].dt.strftime("%Y-%m"))})
        atomic_write(args.output / "recovery_forecasts.csv", output.to_csv(index=False).encode())
    write_json(args.output / "recovery_forecasts.json", forecasts)
    if args.forecast_only:
        print(forecasts.get("all_recovery_quarters", {}))
        return
    history, forwards, history_audit = recourse_inputs(replace(study, dates=pd.date_range(START, study.dates[-1])))
    prepared, rankings, decisions = {}, {}, []

    def options(policy, day, _i, stage):
        later = forwards.get(day)
        if day not in predictions or stage[2] is None or later is None or later[2] is None:
            return {"auction_scenario_policy": auction_paths}
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in later[0] or not later[0]["gate"].eq(gate).all():
            raise ValueError("The IDA3 forecast must be available before IDA2")
        ensembles, eligible, afternoon = predictions[day]
        issue = issues[(AFTERNOON if policy == AFTERNOON and afternoon else MORNING, day)]
        if issue >= gate:
            raise ValueError("The weather forecast is late for the IDA2 gate")
        if day not in prepared:
            stages = {ROOT: stage, LATER: later}
            paths = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
            pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)[LATER] if paths is not None else None
            prepared[day] = paths, pool
        paths, pool = prepared[day]
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            key = day, position.tobytes(), offered.tobytes(), limits.tobytes()
            if key not in rankings:
                rankings[key] = rank_orders(study, stage, later, paths, pool, ensembles, delivery, position, battery, offered, limits)
            proposed, audit = rankings[key][policy]
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "settlement_days": len(eligible),
                              "latest_settlement_day": eligible[-1].strftime("%Y-%m-%d"), "weather_assumed_ready_utc": issue,
                              "changed_quarters": int(np.count_nonzero(proposed[0] != offered)), **audit})
            return proposed

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": settings, "weather_sha256": weather_hashes,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": history_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "morning-cache", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark", "afternoon-cache"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--forecast-only", action="store_true")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
