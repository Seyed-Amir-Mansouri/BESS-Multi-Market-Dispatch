"""Reprice the matched IDA2 reduction menu using archived gate-time settlement quantiles."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import MAX_EXTRA_RECOVERY_MWH, ROOT
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_limit_review import LIKELY, PROTECT_FILL_PROBABILITY, charge_sales
from experiments.ida2_purchase_protection import matched_size_options
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_quantiles import CALIBRATION_DAYS, HISTORICAL, LEVELS, MARKET, QUANTILE_COLUMNS, SYSTEM
from experiments.ida2_recovery_risk import risk_adjusted_gain, spread_library
from experiments.ida2_recovery_signal import PUBLICATION_BUFFER_DAYS, SETTLEMENT, published_context
from experiments.ida2_replacement_attribution import choices, inventory_impact, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states
from experiments.ida2_settlement_forecast import DECAY_DAYS


CALIBRATED = f"{SYSTEM}_calibrated"
POINTS = (HISTORICAL, MARKET, SYSTEM, CALIBRATED)
RANGES = {f"{case}_range": case for case in (HISTORICAL, CALIBRATED)}
POLICIES = (LIKELY, *POINTS, *RANGES)


def correlated_spreads(history, quantiles):
    ranks = (history.rank(method="average").to_numpy() - .5) / len(history)
    return np.column_stack([np.interp(ranks[:, i], LEVELS, estimate) for i, estimate in enumerate(quantiles)])


def prices(forecast, library, day, rows, recovery, original):
    if forecast is None:
        return {key: (*original, np.ones(1)) for key in (*POINTS, *RANGES)}
    quarters = rows["quarter"].to_numpy()[recovery:]
    anchor = rows["da_price"].to_numpy()[None, recovery:]
    periods = pd.MultiIndex.from_product([SETTLEMENT, quarters])
    earlier = library.loc[day - pd.Timedelta(days=CALIBRATION_DAYS):day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS), periods]
    if earlier.empty:
        raise ValueError("Historical ranks require earlier published settlement labels")
    ages = (day - earlier.index).days.to_numpy()
    weights = np.exp(-ages / DECAY_DAYS)
    estimates = {}
    stored = {}
    for policy in POINTS:
        table = forecast.loc[forecast["forecast"].eq(policy)].set_index(["side", "quarter"], drop=True)
        quantiles = table.reindex(periods)[QUANTILE_COLUMNS].to_numpy(dtype=float)
        if not np.isfinite(quantiles).all():
            raise ValueError("The forecast must cover both directions and all recovery quarters")
        stored[policy] = quantiles
        up, down = quantiles[:, 1].reshape(2, 1, len(quarters))
        estimates[policy] = up + anchor, down + anchor, np.ones(1)
    for policy, source in RANGES.items():
        paths = correlated_spreads(earlier, stored[source])
        up, down = np.moveaxis(paths.reshape(len(paths), 2, len(quarters)), 1, 0)
        estimates[policy] = up + anchor, down + anchor, weights / weights.sum()
    return estimates


def score_day(study, day, schedule, battery, stage, later, history, expected, archived, forecast, library):
    _, gate, draws, pool, recovery, original, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rates = {LIKELY: (*original, np.ones(1)), **prices(forecast, library, day, stage[0], recovery, original)}
    fills, _ = project_joint_fills(ROOT, np.arange(len(gate.offered)), gate.offered, gate.limits, draws[ROOT], study.costs, study.auction)
    protected = charge_sales(gate.offered, gate.position, recovery) & (np.mean(fills > 0., axis=0) >= PROTECT_FILL_PROBABILITY)
    cache = {}

    def project(offers, limits):
        values = half_response_states(study, gate, battery, stage, later, draws, pool, recovery, offers, limits, cache)
        path_cash = {case: half_response_paths(*values, up, down) for case, (up, down, _) in rates.items()}
        return path_cash, np.abs(values[3]).sum(axis=1).mean()

    base, base_recovery = project(gate.offered, gate.limits)
    records = []
    for bids, limits, saved in matched_size_options(gate, stage, study.auction, archived):
        cash, volume = project(bids, limits)
        np.testing.assert_allclose(volume - base_recovery, saved["extra_recovery_mwh"], atol=1e-8, rtol=0.)
        allowed = volume <= base_recovery + MAX_EXTRA_RECOVERY_MWH + 1e-8 and np.all(bids[protected] >= gate.offered[protected] - 1e-8)
        final = {case: risk_adjusted_gain(cash[case] - base[case], block[2], study.settings["risk_weight"]) if allowed else 0.
                 for case, block in rates.items()}
        np.testing.assert_allclose(final[LIKELY], saved[LIKELY], atol=.002, rtol=0.)
        records.append({**saved, **final, "repriced": forecast is not None})
    return records


def read_forecasts(args, study):
    metadata = read_json(args.forecasts / "summary.json")
    if metadata["dates"] != list(DEVELOPMENT) or metadata["market_inputs_sha256"] != study.contract["market_inputs_sha256"]:
        raise ValueError("The settlement forecasts must use the same matching market inputs")
    source = args.forecasts / "forecasts.csv"
    fields = ["date", "side", "quarter", "forecast", "latest_label", "latest_calibration_label", *QUANTILE_COLUMNS]
    values = pd.read_csv(source, usecols=fields)
    values = values.loc[values["forecast"].isin(POINTS)]
    dates = pd.to_datetime(values["date"])
    for field in ("latest_label", "latest_calibration_label"):
        observed = values[field].notna()
        if not (dates[observed] - pd.to_datetime(values.loc[observed, field])).dt.days.ge(PUBLICATION_BUFFER_DAYS).all():
            raise ValueError("A settlement label entered before its publication buffer")
    if values.duplicated(["date", "side", "quarter", "forecast"]).any() or values["date"].nunique() != metadata["days"]:
        raise ValueError("The settlement forecasts must be unique and cover their declared days")
    return dict(tuple(values.groupby("date"))), fingerprint(source)


def run(args):
    args.start, args.end = DEVELOPMENT
    study = load_study(args)
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    report = read_json(args.archived / "summary.json")
    if report["dates"] != list(DEVELOPMENT) or report["fixed_replay_sha256"] != fixed_hash or any(report[key] != value for key, value in study.contract.items()):
        raise ValueError("Use the same reference and complete matched bid menu")
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date").sort_index()
    source = args.archived / "alternatives.csv"
    menu = pd.read_csv(source)
    menu = menu.loc[menu["variant"].str.startswith("retain_")]
    if len(menu) != sum(count for key, count in report["alternatives"].items() if key.startswith("retain_")):
        raise ValueError("The archived reductions are incomplete")
    gate_forecasts, forecast_hash = read_forecasts(args, study)
    _, panel = published_context(study.market_inputs[0], args.end)
    library = spread_library(panel, study.market_inputs[1])
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, (date, candidates) in enumerate(menu.groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(score_day(study, day, schedule, battery, study.stages[ROOT][day], forwards[day], history, fixed.at[date, "net_eur"],
                                 candidates, gate_forecasts.get(date), library))
        if i % 8 == 0:
            print(f"Repriced IDA2 orders through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    daily = choices(outcomes, POLICIES, "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    np.testing.assert_allclose(totals.at[LIKELY], report["gain_eur"][LIKELY], atol=.002, rtol=0.)
    write_json(args.output / "summary.json", {**study.contract, "dates": list(DEVELOPMENT), "fixed_replay_sha256": fixed_hash,
               "alternatives_sha256": fingerprint(source), "forecasts_sha256": forecast_hash, "forecast_audit": {**audits, "stages": history_audit},
               "recovery_rank_lookback_days": CALIBRATION_DAYS, "repriced_dates": int(outcomes.loc[outcomes["repriced"], "date"].nunique()),
               "gain_eur": totals.to_dict(), "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                                                  for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"])})
    atomic_write(args.output / "scores.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "archived", "forecasts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
