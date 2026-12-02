"""Replay IDA2 reductions with jointly sampled auction and imbalance outcomes."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import GateMarketForecast, collect_history, gate_market_forecast, gate_signals
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import read_control
from experiments.ida2_buyback_guard import LATER, MIN_RISK, PATHS, ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_delivery_calibration import LABEL_DELAY_DAYS, eligible_days
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_learned_trim_review import load_menu
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain, settlement_exposure, spread_library
from experiments.ida2_recovery_signal import SETTLEMENT, published_context
from experiments.ida2_replacement_attribution import bid_from_changes, choices, inventory_impact, reconstruct_gate


ORIGINAL, POINT, CROSSED, MATCHED = "original_score", "earlier_days_point", "crossed_spreads", "same_day_spreads"
POLICIES = (ORIGINAL, POINT, CROSSED, MATCHED)
HISTORY_ROW = "historical_scenario_row"
MIN_PAIRED_DAYS = 10
MAX_HISTORY_DAYS = 70
DRAW_OFFSET = 173


def load_history(study):
    settings = {**study.settings,
                "test_start": (study.dates[0] - pd.Timedelta(days=MAX_HISTORY_DAYS)).date().isoformat(),
                "test_end": study.dates[-1].date().isoformat()}
    stages = {}
    for market in (ROOT, LATER):
        prepared = prepare_auction_forecast(*study.market_inputs, market, study.imbalance, settings, as_of=ROOT)
        stages[market] = make_auction_stages(prepared, 1)
    dates, history = collect_history(ROOT, stages)
    return pd.DatetimeIndex(dates), history, stages[LATER]


def sample_settlement(day, stage, later, dates, history, spreads, quarters, rates, count=PATHS):
    rows = stage[0]
    gate = rows["gate"].iat[0]
    cutoff = day - pd.Timedelta(days=MAX_HISTORY_DAYS)
    available = (dates >= cutoff) & eligible_days(dates, day) & (history.available_at < gate) & dates.isin(spreads.index)
    index = np.flatnonzero(available)
    if len(index) < MIN_PAIRED_DAYS:
        raise ValueError(f"{day.date()}: too few already published auction and settlement pairs")
    columns = pd.MultiIndex.from_product([SETTLEMENT, quarters])
    spread = spreads.loc[dates[index], columns].to_numpy().reshape(len(index), len(SETTLEMENT), len(quarters))
    if not np.isfinite(spread).all():
        raise ValueError("Every paired settlement path must cover the charge recovery quarters")

    # Carry the sampled history row through the same draw as the actual auction paths.
    # This additional array is a row identifier, never a market price or a feature.
    ranks = {market: matrix[index] for market, matrix in history.ranks.items()}
    volumes = {market: matrix[index] for market, matrix in history.opposing_volume_ratios.items()}
    ranks[HISTORY_ROW] = np.broadcast_to(np.linspace(0., 1., len(index))[:, None], (len(index), 96))
    volumes[HISTORY_ROW] = np.ones((len(index), 96, 2))
    forecasts = {ROOT: gate_market_forecast(stage), LATER: gate_market_forecast(later),
                 HISTORY_ROW: GateMarketForecast(np.array([0]), np.array([[0., len(index) - 1.]]),
                                                 np.array([0., 1.]), np.ones((1, 2)))}
    eligible = replace(history, available_at=history.available_at[index], signals=history.signals[index],
                       ranks=ranks, opposing_volume_ratios=volumes)
    draws = eligible.draw(gate, gate_signals(stage), forecasts, count, seed=gate.value + DRAW_OFFSET)
    chosen = np.rint(draws.pop(HISTORY_ROW).prices[:, 0]).astype(int)
    sampled = spread[chosen]
    residuals = sampled - np.median(sampled, axis=0)
    up, down = (rate + residual for rate, residual in zip(rates, np.moveaxis(residuals, 1, 0), strict=True))
    return draws, (up, down), dates[index[chosen]]


def score_day(study, day, schedule, battery, stage, later, dates, history, spreads, expected, archived, count):
    _, gate, original, pool, recovery, rates, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    quotes = auction_quote_limits(stage[1], study.auction)
    quarters = stage[0]["quarter"].to_numpy()[recovery:]
    joint, (up, down), sampled_days = sample_settlement(day, stage, later, dates, history, spreads, quarters, rates, count)
    inputs = study, gate.position, battery, recovery, stage, later
    original_cache, shared_cache = {}, {}

    def values(orders, limits):
        cash, deviation = settlement_exposure(*inputs, original, pool, orders, limits, original_cache)
        original_value = cash_under_prices(cash, deviation, *rates)
        cash, deviation = settlement_exposure(*inputs, joint, pool, orders, limits, shared_cache)
        point_value = cash_under_prices(cash, deviation, *rates)
        crossed = cash_under_prices(cash, deviation, up, down)
        return (original_value, point_value, crossed, np.diag(crossed)[:, None])

    reference = values(gate.offered, gate.limits)
    weights = (np.ones(1), np.ones(1), np.full(count, 1. / count), np.ones(1))
    records = []
    for candidate in archived.itertuples(index=False):
        revised = values(*bid_from_changes(gate, candidate.changes, quotes))
        scores = {name: risk_adjusted_gain(value - base, weight, MIN_RISK)
                  for name, value, base, weight in zip(POLICIES, revised, reference, weights, strict=True)}
        np.testing.assert_allclose(scores[ORIGINAL], candidate.forecast_all, atol=.002, rtol=0.)
        records.append({"date": candidate.date, "window": "ida2", "changed_orders": candidate.changes,
                        "settled_gain_eur": candidate.settled_gain_eur, **scores})
    return records, {"distinct_sampled_days": sampled_days.nunique(), "latest_sampled_day": sampled_days.max().date().isoformat()}


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    candidates, fixed, audit, hashes = load_menu(args.attribution, args.control_replay, DEVELOPMENT)
    if any(audit[key] != value for key, value in study.contract.items()):
        raise ValueError("The archived alternatives must use this replay's asset and controls")
    read_control(study, args.control_replay)
    dates, history, forwards = load_history(study)
    _, panel = published_context(study.market_inputs[0], args.end)
    spreads = spread_library(panel, study.market_inputs[1])
    forecasts, forecast_audit = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, samples = [], {}
    for date, daily in candidates.loc[candidates["action"].ne("current")].groupby("date", sort=True):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        rows, samples[date] = score_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day],
                                        dates, history, spreads, fixed.at[date, "net_eur"], daily, args.paths)
        records.extend(rows)
    scores = pd.DataFrame(records)
    daily = choices(scores, POLICIES, "settled_gain_eur")
    gains = daily.groupby("information")["settled_gain_eur"].sum()
    write_json(args.output / "summary.json", {**study.contract, **hashes, "dates": list(DEVELOPMENT), "paths": args.paths,
               "original_paths": PATHS,
               "history_days": MAX_HISTORY_DAYS, "label_delay_days": LABEL_DELAY_DAYS, "samples": samples,
               "rows": len(scores), "forecast_audit": forecast_audit, "gain_eur": gains.to_dict(),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "scores.csv", scores.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(gains.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "attribution", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--paths", type=int, choices=(PATHS, 128, 256), default=PATHS)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
