"""Prepare two-day schedules with a frozen first-day forecast cash screen."""

import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_prices, published_history
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.forecast import feature_frame, fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.forecast_calibration_study import load_prepared
from experiments.forward_horizon_prepare import ONE_DAY, ROOT as FORWARD, require_local_execution
from experiments.forward_horizon_replay import load_dispatch
from experiments.recovery_budget_report import tail_mean
from experiments.two_day_results import INPUTS


ROOT = Path("runs/forward_cash_screen")
PLAN = Path("docs/forward-cash-screen-plan.json")
BUDGET_EUR_MWH = 12.5


def screen(aligned, fallback, scenarios, hours, costs, budget):
    n = len(hours)
    slices = [replace(solution, imported_mwh=solution.imported_mwh[:n], exported_mwh=solution.exported_mwh[:n],
                      soc_mwh=solution.soc_mwh[:n]) for solution in (aligned, fallback)]
    forecast_cash = [solution.settle(scenarios, costs, hours=hours).sum(axis=1) for solution in slices]
    shortfall = tail_mean(forecast_cash[0] - forecast_cash[1])
    decline = shortfall < -budget - 1e-7
    return slices[1 if decline else 0], shortfall, decline


def simulate(planning, models, quantiles, forward, shifts, templates, battery, costs, fee, solver, count):
    objective = replace(costs, import_eur_mwh=costs.import_eur_mwh + fee)
    budget = battery.usable_mwh * BUDGET_EUR_MWH
    groups = dict(tuple(planning.groupby("date", sort=True)))
    reference = dict(tuple(templates.groupby("date", sort=True)))
    days = list(reference)
    inventory = float(templates.opening_soc_mwh.iat[0])
    terminal = float(templates.target_soc_mwh.iat[-1])
    plans, audit = [], []
    for day in days:
        rows, following = groups[day], groups[day + ONE_DAY]
        hours = rows.duration_minutes.to_numpy() / 60.
        combined = np.r_[hours, following.duration_minutes.to_numpy() / 60.]
        first = quantiles[rows.index, 4]
        later = forward[following.index]
        asset = replace(battery, initial_soc_mwh=inventory, terminal_soc_mwh=battery.target_soc_mwh)
        boundary = (len(rows) - 1, terminal, terminal) if day == days[-1] else None
        fallback = solve_dispatch(np.r_[first, later], combined, asset, objective, solver, interim_soc_bounds=boundary)
        aligned = solve_dispatch(np.r_[first, later + shifts.loc[day]], combined, asset, objective, solver, interim_soc_bounds=boundary)
        scenarios = models.scenarios(quantiles[rows.index], rows.quarter.to_numpy(), count, int(day.strftime("%Y%m%d")))
        chosen, shortfall, decline = screen(aligned, fallback, scenarios, hours, objective, budget)
        prices = rows.price_eur_mwh.to_numpy()
        closing = float(np.clip(chosen.soc_mwh[-1], 0., battery.usable_mwh))
        plans.append(reference[day].assign(imported_mwh=chosen.imported_mwh, exported_mwh=chosen.exported_mwh,
            soc_mwh=chosen.soc_mwh, opening_soc_mwh=inventory, target_soc_mwh=closing,
            net_eur=chosen.settle(prices, objective, hours=hours), wear_eur=wear_charges(chosen.exported_mwh, hours, costs),
            final_import_fee_eur=fee * chosen.imported_mwh, da_revenue_tax_eur=chosen.exported_mwh * costs.sale_tax(prices, "DA"),
            **metered_charges(chosen.imported_mwh, chosen.exported_mwh, costs)))
        audit.append({"date": day, "budget_eur": budget, "aligned_relative_cash_tail_eur": shortfall,
                      "used_original_forward": decline})
        inventory = closing
    if abs(inventory - terminal) > 1e-6:
        raise ValueError("The cash screen did not return to the common closing charge")
    return pd.concat(plans, ignore_index=True), pd.DataFrame(audit)


def prepare():
    spec = json.loads(PLAN.read_text(encoding="utf-8"))
    settings, _, frozen = load_prepared()
    folder = ROOT / "prepared"
    manifest_path = folder / "manifest.json"
    sources = {path.as_posix(): fingerprint(path) for path in (PLAN, Path(__file__), FORWARD / "prepared/manifest.json",
                                                               Path("experiments/forward_horizon_replay.py"))}
    if manifest_path.exists():
        verify_prepared()
        print("Verified cash-screen preparation", flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    plans = {period: load_dispatch(("current", "forward_aligned"), period)["current"] for period in ("annual", "summer")}
    start, finish = spec["annual_dates"]
    archives = tuple(pd.read_csv(INPUTS / f"{name}.csv") for name in ("omie", "esios", "mibgas"))
    history = feature_frame(*archives, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    fit, calibration, audit = published_history(history, pd.Timestamp(settings["train_end"]) + ONE_DAY,
                                                pd.Timestamp(settings["calibration_end"]) + ONE_DAY)
    if audit != frozen["day_ahead_fit"]:
        raise ValueError("The first-day scenario calibration differs from the frozen fit")
    model = fit_forecast(fit, calibration, use_gas=False, rolling=False)
    planning = history.loc[history.date.between(start, pd.Timestamp(finish) + ONE_DAY)].reset_index(drop=True)
    known = history.loc[history.date.gt(pd.Timestamp(settings["train_end"])) & history.date.lt(pd.Timestamp(start))]
    quantiles = model.predict(planning, known, update_offsets=False)
    annual = pd.concat(plans["annual"].values(), ignore_index=True)
    evaluated = planning.loc[planning.date.le(finish)]
    if not pd.DatetimeIndex(evaluated.delivery_utc).equals(pd.DatetimeIndex(annual.delivery_utc)) or not np.allclose(
            quantiles[evaluated.index][:, [2, 4, 6]], annual[["q10", "q50", "q90"]], atol=1e-8, rtol=0):
        raise ValueError("The first-day scenario input differs from the frozen predictions")
    forward, _, audit = forward_forecast(archives, settings, pd.DatetimeIndex(planning.delivery_utc))
    if audit != frozen["second_day_fit"] or not np.isfinite(forward).all():
        raise ValueError("The second-day forecast differs from the frozen fit")
    gate_audit = FORWARD / "prepared/gate_audit.csv"
    forward_manifest = json.loads((FORWARD / "prepared/manifest.json").read_text(encoding="utf-8"))
    if fingerprint(gate_audit) != forward_manifest["files"][gate_audit.name]:
        raise ValueError("The forward alignment offsets changed")
    shifts = pd.read_csv(gate_audit, parse_dates=["date"]).set_index("date").forward_aligned_shift
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    fee, solver = settings["auction_assumptions"]["final_import_fee_eur_mwh"], make_solver("gurobi")
    measures = []
    for period, template in plans.items():
        start = perf_counter()
        rows, decisions = simulate(planning, model, quantiles, forward, shifts, pd.concat(template.values(), ignore_index=True),
                                   battery, costs, fee, solver, settings["scenarios"])
        atomic_write(folder / f"dispatch_{period}.csv", rows.to_csv(index=False).encode())
        atomic_write(folder / f"decisions_{period}.csv", decisions.to_csv(index=False).encode())
        measures.append({"period": period, "net_eur": float(rows.net_eur.sum()), "seconds": perf_counter() - start,
                         "days_using_original_forward": int(decisions.used_original_forward.sum())})
        print(f"Prepared and verified the {period} cash-screen dispatch", flush=True)
    atomic_write(folder / "day_ahead.csv", pd.DataFrame(measures).to_csv(index=False).encode())
    write_json(manifest_path, {"sources": sources, "files": {path.name: fingerprint(path) for path in sorted(folder.glob("*.csv"))}})


def verify_prepared():
    folder = ROOT / "prepared"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if (any(fingerprint(Path(path)) != digest for path, digest in manifest["sources"].items())
            or any(fingerprint(folder / name) != digest for name, digest in manifest["files"].items())):
        raise ValueError("The cash-screen dispatch or its sources changed")
    return folder


if __name__ == "__main__":
    require_local_execution()
    prepare()
