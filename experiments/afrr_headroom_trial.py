"""Prepare reserve-aware alternatives to the signed day-ahead dispatch."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.auction_history import confirmed_prices, published_history
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.forecast import feature_frame, fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_day_ahead import plan_reserve_before_auction
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.afrr_bid_evaluation import PLAN, load_study_inputs, signed_rows
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.market_scope_replay import scope_inputs
from experiments.two_day_results import INPUTS


FORECASTS = tuple(Path("runs") / name for name in (
    "balancing_august", "balancing_sep_oct_holdout", "balancing_october_holdout",
))
CAPACITY_DISCOUNTS = {"reserve_da_25": .25, "reserve_da_50": .5}


def known_capacity():
    prices = []
    for folder in FORECASTS:
        note = json.loads((folder / "screen.json").read_bytes())
        if (note["price_feature_cutoff"] != "DA"
                or not note["train_end"] < note["calibration_end"] < note["test_start"]):
            raise ValueError(f"{folder}: capacity forecasts must be frozen before day-ahead")
        forecasts = pd.read_csv(folder / "intervals.csv", usecols=["delivery_utc", *PRICE_FIELDS])
        forecasts["delivery_utc"] = pd.to_datetime(forecasts.delivery_utc, utc=True, format="mixed")
        starts = pd.DatetimeIndex(Market.DAY_AHEAD.periods(pd.Timestamp(note["test_start"]).date()))[0]
        ends = pd.DatetimeIndex(Market.DAY_AHEAD.periods(pd.Timestamp(note["test_end"]).date()))[-1]
        prices.append(forecasts.loc[forecasts.delivery_utc.between(starts, ends)])
    combined = pd.concat(prices).set_index("delivery_utc")
    if not combined.index.is_unique:
        raise ValueError("The day-ahead capacity forecasts overlap")
    return combined


def signed_scenarios(plans, dates, settings):
    archive = [pd.read_csv(INPUTS / f"{name}.csv") for name in ("omie", "esios", "mibgas")]
    history = feature_frame(*archive, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    start, calibration = (pd.Timestamp(settings[key]) for key in ("test_start", "calibration_end"))
    cutoff = pd.Timestamp(settings["train_end"])
    fit, calibrated, audit = published_history(history, cutoff + pd.Timedelta(days=1), calibration + pd.Timedelta(days=1))
    frozen = json.loads(Path("runs/forecast_calibration_study/prepared/audit.json").read_bytes())
    if audit != frozen["day_ahead_fit"]:
        raise ValueError("The first-day scenario calibration differs from the frozen fit")
    model = fit_forecast(fit, calibrated, use_gas=False, rolling=False)
    known = history.loc[history.date.gt(cutoff) & history.date.lt(start)]
    features = history.loc[history.date.isin(pd.to_datetime(dates))].reset_index(drop=True)
    predictions = model.predict(features, known, update_offsets=False)
    scenarios = {}
    for day, rows in features.groupby("date", sort=True):
        label = day.strftime("%Y-%m-%d")
        quantiles = predictions[rows.index]
        plan = plans[label]
        if not pd.DatetimeIndex(rows.delivery_utc).equals(pd.DatetimeIndex(plan.delivery_utc)) or not np.allclose(
                quantiles[:, [2, 4, 6]], plan[["q10", "q50", "q90"]], atol=1e-8, rtol=0):
            raise ValueError(f"{label}: scenario inputs differ from the signed day-ahead forecast")
        paths = model.scenarios(quantiles, rows.quarter.to_numpy(), settings["scenarios"], int(day.strftime("%Y%m%d")))
        scenarios[label] = quantiles[:, 4], paths
    return scenarios


def run(args):
    _, plans, _, signed_dispatch = scope_inputs("reserve_long")
    signed, _ = signed_rows()
    forecast = known_capacity()
    registered = sorted(date for date in signed.index.get_level_values("date").unique() if args.start <= date <= args.end)
    dates = [date for date in registered if forecast.reindex(plans[date].delivery_utc).notna().all().all()]
    if not dates:
        raise ValueError("No eligible day with both signed reserve inputs and pre-day-ahead capacity prices")
    settings, _ = load_study_inputs()
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    fee = settings["auction_assumptions"]["final_import_fee_eur_mwh"]
    objective = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    history_path = Path("data/balancing.csv")
    history = read_activation_history(history_path)
    scenarios = signed_scenarios(plans, dates, settings)
    solver, backup = make_solver("gurobi"), make_solver("gurobi")
    for engine in (solver, backup):
        engine[1].options["Threads"] = 1
    solver[1].options["TimeLimit"] = args.seconds
    args.output.mkdir(parents=True, exist_ok=True)
    sources = (Path(__file__), PLAN, signed_dispatch, history_path,
               Path("bess_optimizer/reserve_day_ahead.py"), Path("runs/forecast_calibration_study/prepared/audit.json"),
               *(INPUTS / f"{name}.csv" for name in ("omie", "esios", "mibgas")),
               *(folder / name for folder in FORECASTS for name in ("screen.json", "intervals.csv")))
    manifest = {"development_only": True, "eligible_dates": dates, "missing_capacity_forecast_dates": sorted(set(registered) - set(dates)),
                "capacity_discounts": CAPACITY_DISCOUNTS, "solve_seconds": args.seconds,
                "sources": {str(path): fingerprint(path) for path in sources}}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Use a new output directory when changing headroom inputs")
    write_json(manifest_path, manifest)
    candidates, audit = [], []
    for label in dates:
        plan = plans[label].reset_index(drop=True)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        asset = battery_for_delivery(battery, plan)
        duty = repeat_call_fractions(history, timeline)
        if duty is None:
            raise ValueError(f"{label}: repeated-call history is incomplete")
        capacity = forecast.reindex(timeline).to_numpy()
        median, paths = scenarios[label]
        baseline = Dispatch(plan.imported_mwh.to_numpy(), plan.exported_mwh.to_numpy(), plan.soc_mwh.to_numpy(), solver[0])
        realized, hours = plan.price_eur_mwh.to_numpy(), plan.duration_minutes.to_numpy() / 60.
        for policy, fraction in CAPACITY_DISCOUNTS.items():
            start = perf_counter()
            candidate, offered, status, expected_eur = plan_reserve_before_auction(
                capacity, median, paths, baseline, asset, objective, asset.usable_mwh * BUDGET_EUR_MWH, .10,
                RECOVERY_QUARTERS, solver, backup, expected_fraction=fraction, repeat_fractions=duty, combine_full_call=True,
            )
            elapsed = perf_counter() - start
            intake, exports = candidate.imported_mwh, candidate.exported_mwh
            if abs(candidate.soc_mwh[-1] - asset.target_soc_mwh) > 1e-6:
                raise ValueError(f"{label}: the headroom candidate changed the fixed daily charge handoff")
            settled = candidate.settle(realized, objective, hours=hours)
            candidates.append(plan.assign(policy=policy, imported_mwh=intake, exported_mwh=exports, soc_mwh=candidate.soc_mwh,
                                          net_eur=settled, wear_eur=wear_charges(exports, hours, costs), final_import_fee_eur=fee * intake,
                                          da_revenue_tax_eur=exports * costs.sale_tax(realized, "DA"),
                                          **metered_charges(intake, exports, costs)))
            audit.append({"date": label, "policy": policy, "status": status, "seconds": elapsed,
                          "forecast_capacity_value_eur": expected_eur, "offered_mw_quarters": offered.sum(),
                          "day_ahead_eur": settled.sum(), "control_day_ahead_eur": plan.net_eur.sum()})
        print(f"aFRR day-ahead plans prepared through {label}", flush=True)
    for name, frame in (("dispatch", pd.concat(candidates, ignore_index=True)), ("planning", pd.DataFrame(audit))):
        atomic_write(args.output / f"{name}.csv", frame.to_csv(index=False).encode())
    write_json(args.output / "report.json", {"dates": dates, "dispatch_sha256": fingerprint(args.output / "dispatch.csv"),
                                             "planning_sha256": fingerprint(args.output / "planning.csv")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="2026-07-18")
    parser.add_argument("--end", default="2026-10-23")
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--output", type=Path, required=True)
    require_local_execution()
    run(parser.parse_args())
