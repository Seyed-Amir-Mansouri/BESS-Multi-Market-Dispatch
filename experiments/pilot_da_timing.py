"""Time the historical day-ahead dispatches against their saved outcomes."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_history import confirmed_prices, published_history
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.forecast import feature_frame, fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.pilot.schedule import verify_dispatch
from experiments.forecast_calibration_one_day import boundary_plan
from experiments.forecast_calibration_prepare import PLAN, ROOT, require_local_execution, simulate_da, verify_control
from experiments.forecast_calibration_report import collect
from experiments.forecast_calibration_study import load_prepared
from experiments.forecast_coordination_report import ROOT as COORDINATION, collect_candidate
from experiments.forward_horizon_prepare import prepare_planning
from experiments.lookahead_comparison import OLD_BASELINE, matched_sources
from experiments.two_day_results import INPUTS


VARIANTS = ("one_day", "current", "da_recent", "da_recent_fixed_overnight")
TIMING_SCOPE = "Day-ahead dispatch and interval cash with frozen forecasts and one solver thread"
PREPARED = ROOT / "prepared"


def source_hashes():
    paths = [PLAN, Path("experiments/pilot_da_timing.py"), PREPARED / "manifest.json", PREPARED / "audit.json", *(
        PREPARED / f"da_{name}_annual.csv" for name in ("current", "recent")),
        OLD_BASELINE / "dispatch.csv", Path("experiments/forecast_calibration_one_day.py"),
        Path("experiments/forecast_calibration_prepare.py"), Path("experiments/forecast_coordination_study.py"),
        Path("experiments/forward_horizon_prepare.py"), Path("bess_optimizer/pilot/schedule.py"),
        *(INPUTS / f"{name}.csv" for name in ("omie", "esios", "mibgas")),
        *sorted(COORDINATION.glob("auctions/*/daily.csv"))]
    return {path.as_posix(): fingerprint(path) for path in paths}


def read_timing(path, expected, dates):
    report = json.loads(path.read_bytes())
    if (report.get("scope") != TIMING_SCOPE or report["dates"] != dates or report["solver"] != "gurobi"
            or report["threads"] != 1 or report["source_sha256"] != source_hashes()):
        raise ValueError("Day-ahead timing requires the same historical window, dispatch code and saved inputs")
    data = pd.DataFrame(report["timings"]).set_index("variant").sort_index()
    if (not data.index.equals(pd.Index(sorted(VARIANTS), name="variant"))
            or not data["delivery_days"].eq(len(pd.date_range(*dates))).all()
            or not np.isfinite(data[["net_eur", "timed_net_eur", "seconds"]]).all().all() or not data.seconds.gt(0.).all()
            or not data.alternate_optimum_days.between(0, data.delivery_days).all()
            or not np.allclose(data.drop(index="one_day").net_eur, data.drop(index="one_day").timed_net_eur, atol=.02, rtol=0)
            or not np.allclose(data.net_eur, expected.reindex(data.index), atol=.02, rtol=0)):
        raise ValueError("Day-ahead timings must reproduce the published net profit for each timed policy")
    return data


def reproduce_forecasts(inputs, settings, dates, current, audit):
    history = feature_frame(*inputs, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    preceding, calibration, fit = published_history(
        history, pd.Timestamp(settings["train_end"]) + pd.Timedelta(days=1),
        pd.Timestamp(settings["calibration_end"]) + pd.Timedelta(days=1))
    if fit != audit["day_ahead_fit"]:
        raise ValueError("The first-day forecast did not use the verified publication cutoffs")
    model = fit_forecast(preceding, calibration, use_gas=False, rolling=False)
    residual_history = history.loc[history.date.gt(pd.Timestamp(settings["train_end"])) & history.date.lt(pd.Timestamp(dates[0]))]
    planning = prepare_planning(inputs[0], current, *dates)
    features = history.loc[history.delivery_utc.isin(planning.delivery_utc)].reset_index(drop=True)
    if not pd.DatetimeIndex(features.delivery_utc).equals(pd.DatetimeIndex(planning.delivery_utc)):
        raise ValueError("The rebuilt forecast features differ from the saved market products")
    fixed = model.predict(features, residual_history, update_offsets=False)
    recent = model.predict(features, residual_history, update_offsets=True)
    forward, actual, fit = forward_forecast(inputs, settings, pd.DatetimeIndex(planning.delivery_utc))
    if fit != audit["second_day_fit"] or not np.array_equal(planning.price_eur_mwh, actual):
        raise ValueError("The rebuilt second-day forecast did not use the frozen point-in-time inputs")
    return planning, fixed, recent, forward


def verify_one_day(result, reference, battery, costs, fee):
    """Keep the original realized results when the same forecast optimum has multiple schedules."""
    objective = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    archive = Dispatch(*(reference[key].to_numpy() for key in ("imported_mwh", "exported_mwh", "soc_mwh")), "gurobi")
    timed = Dispatch(*(result[key].to_numpy() for key in ("imported_mwh", "exported_mwh", "soc_mwh")), "gurobi")
    hours, prices = reference.duration_minutes.to_numpy() / 60, reference.price_eur_mwh.to_numpy()
    if not np.allclose(reference.net_eur, archive.settle(prices, objective, hours=hours), atol=1e-5, rtol=0):
        raise ValueError("Saved one-day cash does not reconcile to the archived dispatch")
    values = result["q50"].to_numpy()
    cash_difference = timed.settle(values, objective, hours=hours) - archive.settle(values, objective, hours=hours)
    differ = np.abs(reference[["imported_mwh", "exported_mwh", "soc_mwh"]] -
                    result[["imported_mwh", "exported_mwh", "soc_mwh"]]).gt(1e-5).any(axis=1)
    for day, rows in reference.groupby("date", sort=True):
        indices = rows.index.to_numpy()
        verify_dispatch(Dispatch(archive.imported_mwh[indices], archive.exported_mwh[indices], archive.soc_mwh[indices], "gurobi"), battery)
        if abs(cash_difference[indices].sum()) > .001:
            raise ValueError(f"{day:%Y-%m-%d} timed one-day schedule changed the archived forecast objective")
    return int(reference.loc[differ, "date"].nunique())


def run(output):
    require_local_execution()
    dates = json.loads(PLAN.read_bytes())["annual_dates"]
    hashes = source_hashes()
    settings, _, audit = load_prepared()
    _, one_day, _, _ = matched_sources()
    current, recent = [pd.read_csv(PREPARED / f"da_{name}_annual.csv", parse_dates=["date"]) for name in ("current", "recent")]
    for frame in (one_day, current, recent):
        frame["date"] = pd.to_datetime(frame.date)
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    fee = settings["auction_assumptions"]["final_import_fee_eur_mwh"]
    solver = make_solver("gurobi")
    if solver[1].options["Threads"] != 1:
        raise ValueError("The timed replays must share one solver thread")

    inputs = tuple(pd.read_csv(INPUTS / f"{name}.csv") for name in ("omie", "esios", "mibgas"))
    planning, fixed, updated, forward = reproduce_forecasts(inputs, settings, dates, current, audit)
    first_day = planning["date"].le(pd.Timestamp(dates[1]))
    recorded = collect_candidate("auctions", collect("auctions", *dates)).set_index("date").day_ahead_only_eur
    records = []

    for variant, saved in zip(VARIANTS, (one_day, current, recent, recent), strict=True):
        if not pd.DatetimeIndex(saved.delivery_utc).equals(pd.DatetimeIndex(planning.loc[first_day, "delivery_utc"])):
            raise ValueError("The timing run requires the exact saved delivery products")
        forecasts = updated if variant.startswith("da_recent") else fixed
        if not np.allclose(forecasts[np.ix_(first_day, [2, 4, 6])], saved[["q10", "q50", "q90"]], atol=1e-8, rtol=0):
            raise ValueError("Rebuilt point forecasts differ from the saved policy")
        start = perf_counter()
        if variant in ("current", "da_recent"):
            result = simulate_da(planning, forecasts, forward, saved, battery, costs, fee, solver, *dates)
        else:
            template = one_day.assign(q50=fixed[first_day, 4]) if variant == "one_day" else current.assign(q50=recent.q50)
            result = pd.concat([boundary_plan(rows, battery if variant == "one_day" else battery_for_delivery(battery, rows),
                                              costs, fee, solver) for _, rows in template.groupby("date", sort=True)], ignore_index=True)
        elapsed = perf_counter() - start
        changed_dates = 0
        if variant == "da_recent_fixed_overnight":
            daily = result.groupby("date").net_eur.sum()
            daily.index = daily.index.strftime("%Y-%m-%d")
            if not daily.index.equals(recorded.index) or not np.allclose(daily, recorded, atol=1e-5, rtol=0):
                raise ValueError("The timed charge-matched candidate did not reproduce its daily cash")
        elif variant == "one_day":
            changed_dates = verify_one_day(result, one_day, battery, costs, fee)
        else:
            verify_control(result, saved)
        net = float(saved.net_eur.sum()) if variant == "one_day" else float(result.net_eur.sum())
        realized = float(result.net_eur.sum())
        records.append({"variant": variant, "seconds": elapsed, "delivery_days": result.date.nunique(), "net_eur": net,
                        "timed_net_eur": realized, "alternate_optimum_days": changed_dates})
        print(f"{variant}: {elapsed:.2f} seconds, archived EUR {net:,.2f}, timed EUR {realized:,.2f}", flush=True)

    if hashes != source_hashes():
        raise ValueError("A timing input changed during the timed replay")
    report = {"scope": TIMING_SCOPE, "dates": dates, "solver": solver[0], "threads": 1,
              "source_sha256": hashes, "timings": records}
    atomic_write(output, (json.dumps(report, indent=2, allow_nan=False) + "\n").encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/pilot_da_timing/verified.json"))
    run(parser.parse_args().output)
