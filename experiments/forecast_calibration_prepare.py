"""Freeze causal forecast-calibration candidates and matched two-day DA plans."""

import argparse
import json
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_history import confirmed_prices, published_history
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast, recalibrate_auction, score_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.dispatch import Battery, TradingCosts, solve_dispatch
from bess_optimizer.forecast import QUANTILES, feature_frame, fit_forecast
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.two_day_results import BASELINE, INPUTS, input_manifest, study_inputs


ROOT = Path("runs/forecast_calibration_study")
PLAN = Path("docs/forecast-calibration-plan.json")
VARIANTS = json.loads(PLAN.read_text())["variants"]


def require_local_execution():
    """Reject Python network I/O during the local experiment."""
    def reject_network(event, arguments):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
            raise RuntimeError("Network I/O is disabled for this local experiment")
    sys.addaudithook(reject_network)


def preparation_manifest():
    return {"plan_sha256": fingerprint(PLAN), "inputs": input_manifest(),
            "baseline_sha256": fingerprint(BASELINE / "dispatch.csv"),
            "code": {str(path): fingerprint(path) for path in [Path(__file__), Path("experiments/two_day_results.py"),
                      *sorted(Path("bess_optimizer").glob("*.py"))] if path.name != "reconcile_settlement.py"}}


def forecast_scores(prices, quantiles):
    error = np.asarray(prices)[:, None] - quantiles
    return {"observations": len(error), "median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
            "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()),
            "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
            "median_bias_eur_mwh": float(-error[:, 4].mean())}


def simulate_da(planning, quantiles, forward, template, battery, costs, import_fee, solver,
                first, last, *, opening=None, closing=None):
    """Use existing two-day point dispatch with a causal, matched final handoff."""
    objective_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + import_fee)
    groups = dict(tuple(planning.groupby("date", sort=True)))
    reference = dict(tuple(template.groupby("date", sort=True)))
    inventory = battery.initial_soc_mwh if opening is None else opening
    terminal = battery.target_soc_mwh if closing is None else closing
    records = []
    for day in pd.date_range(first, last):
        rows, following = groups[day], groups[day + pd.Timedelta(days=1)]
        paths = np.r_[quantiles[rows.index, 4], forward[following.index]]
        hours = np.r_[rows.duration_minutes.to_numpy(), following.duration_minutes.to_numpy()] / 60
        asset = replace(battery, initial_soc_mwh=float(inventory), terminal_soc_mwh=battery.target_soc_mwh)
        boundary = (len(rows) - 1, terminal, terminal) if day == pd.Timestamp(last) else None
        solved = solve_dispatch(paths, hours, asset, objective_costs, solver, interim_soc_bounds=boundary)
        committed = replace(solved, imported_mwh=solved.imported_mwh[:len(rows)],
                            exported_mwh=solved.exported_mwh[:len(rows)], soc_mwh=solved.soc_mwh[:len(rows)])
        result = reference[day].copy().reset_index(drop=True)
        result["imported_mwh"], result["exported_mwh"], result["soc_mwh"] = (
            committed.imported_mwh, committed.exported_mwh, committed.soc_mwh)
        result["opening_soc_mwh"] = inventory
        inventory = float(np.clip(committed.soc_mwh[-1], 0., battery.usable_mwh))
        result["target_soc_mwh"] = inventory
        result[["q10", "q50", "q90"]] = quantiles[rows.index][:, [2, 4, 6]]
        result["net_eur"] = committed.settle(rows.price_eur_mwh.to_numpy(), objective_costs,
                                             hours=rows.duration_minutes.to_numpy() / 60)
        result["wear_eur"] = wear_charges(committed.exported_mwh, rows.duration_minutes.to_numpy() / 60, costs)
        result["final_import_fee_eur"] = import_fee * committed.imported_mwh
        result["da_revenue_tax_eur"] = committed.exported_mwh * costs.sale_tax(rows.price_eur_mwh.to_numpy(), "DA")
        charges = metered_charges(committed.imported_mwh, committed.exported_mwh, costs)
        for column, values in charges.items():
            result[column] = values
        records.append(result)
    combined = pd.concat(records, ignore_index=True)
    if abs(inventory - terminal) > 1e-6:
        raise RuntimeError("The DA replay did not restore its matched closing charge")
    return combined


def verify_control(actual, reference):
    if not pd.DatetimeIndex(actual.delivery_utc).equals(pd.DatetimeIndex(reference.delivery_utc)):
        raise ValueError("The reproduced DA calendar differs")
    for column in ("imported_mwh", "exported_mwh", "soc_mwh", "opening_soc_mwh", "target_soc_mwh", "net_eur"):
        if not np.allclose(actual[column], reference[column], atol=1e-5, rtol=0):
            raise ValueError(f"The frozen DA reproduction differs in {column}")


def prepare(args):
    folder = ROOT / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = preparation_manifest()
    if args.resume and (folder / "manifest.json").is_file():
        if json.loads((folder / "manifest.json").read_text()) != manifest:
            raise ValueError("Prepared forecasts require unchanged data, policy and code")
        print("Using verified prepared forecasts", flush=True)
        return
    options = SimpleNamespace(baseline=BASELINE, start="2025-11-01", end="2026-10-31", seconds=2.)
    settings, _, auctions, imbalance, ledger, battery, auction, study, _, _, _, _ = study_inputs(
        options, with_reserve=False, solver_name="gurobi")
    fundamentals = pd.read_csv(INPUTS / "esios.csv")
    gas = pd.read_csv(INPUTS / "mibgas.csv")
    history = feature_frame(auctions, fundamentals, gas, as_of=Market.DAY_AHEAD)
    history["known_at"] = confirmed_prices(history)
    train, calibration, audit = published_history(history, pd.Timestamp(settings["train_end"]) + pd.Timedelta(days=1),
                                                  pd.Timestamp(settings["calibration_end"]) + pd.Timedelta(days=1))
    model = fit_forecast(train, calibration, use_gas=False, rolling=False)
    planning = history.loc[history.date.between("2025-11-01", "2026-11-01")].reset_index(drop=True)
    residual_history = history.loc[history.date.gt(pd.Timestamp(settings["train_end"])) & history.date.lt(pd.Timestamp("2025-11-01"))]
    fixed = model.predict(planning, residual_history, update_offsets=False)
    recent = model.predict(planning, residual_history, update_offsets=True)
    evaluated = planning.date.le(pd.Timestamp("2026-10-31")).to_numpy()
    if not np.allclose(fixed[evaluated][:, [2, 4, 6]], ledger[["q10", "q50", "q90"]], atol=1e-8, rtol=0):
        raise ValueError("The fitted DA forecaster differs from the frozen baseline")
    print("Prepared fixed and rolling DA quantiles", flush=True)
    forward, _, forward_audit = forward_forecast((auctions, fundamentals, gas), settings, pd.DatetimeIndex(planning.delivery_utc))
    costs = TradingCosts(**settings["costs"])
    fees = auction.final_import_fee_eur_mwh
    print("Replaying the full-year fixed-forecast DA control", flush=True)
    reproduced = simulate_da(planning, fixed, forward, ledger, battery, costs, fees, study.solver, "2025-11-01", "2026-10-31")
    verify_control(reproduced, ledger)
    solver_difference = {column: float(np.max(np.abs(reproduced[column].to_numpy() - ledger[column].to_numpy())))
                         for column in ("imported_mwh", "exported_mwh", "soc_mwh", "net_eur")}
    solver_difference["annual_net_change_eur"] = float(reproduced.net_eur.sum() - ledger.net_eur.sum())
    print("Replaying the full-year recently calibrated DA candidate", flush=True)
    revised = simulate_da(planning, recent, forward, ledger, battery, costs, fees, study.solver, "2025-11-01", "2026-10-31")
    annual_control = reproduced
    atomic_write(folder / "da_current_annual.csv", annual_control.to_csv(index=False).encode())
    atomic_write(folder / "da_recent_annual.csv", revised.to_csv(index=False).encode())
    summer = annual_control.loc[annual_control.date.between("2026-07-01", "2026-08-31")].reset_index(drop=True)
    opening, closing = float(summer.opening_soc_mwh.iat[0]), float(summer.target_soc_mwh.iat[-1])
    print("Checking matched summer DA boundaries", flush=True)
    reproduced = simulate_da(planning, fixed, forward, ledger, battery, costs, fees, study.solver, "2026-07-01", "2026-08-31",
                             opening=opening, closing=closing)
    verify_control(reproduced, summer)
    revised_summer = simulate_da(planning, recent, forward, ledger, battery, costs, fees, study.solver,
                                "2026-07-01", "2026-08-31", opening=opening, closing=closing)
    atomic_write(folder / "da_current_summer.csv", summer.to_csv(index=False).encode())
    atomic_write(folder / "da_recent_summer.csv", revised_summer.to_csv(index=False).encode())
    scores = [{"market": "DA", "calibration": name, **forecast_scores(planning.loc[evaluated, "price_eur_mwh"].to_numpy(), values[evaluated])}
              for name, values in (("fixed", fixed), ("recent", recent))]
    recent_stages = dict(study.stages)
    for market in (Market.IDA2, Market.IDA3):
        prepared = prepare_auction_forecast(auctions, fundamentals, gas, market, imbalance, settings)
        frozen = make_auction_stages(prepared, settings["scenarios"])
        for day, stage in frozen.items():
            if not np.allclose(stage[1], study.stages[market][day][1], atol=1e-8, rtol=0, equal_nan=True):
                raise ValueError(f"The {market} frozen forecasts differ")
        updated = recalibrate_auction(prepared, market, settings["train_end"])
        recent_stages[market] = make_auction_stages(updated, settings["scenarios"])
        scores.extend({"market": market.value, "calibration": name, **score_auction_forecast(part[1], part[2])}
                      for name, part in (("fixed", prepared), ("recent", updated)))
        print(f"Prepared and verified {market} calibration", flush=True)
    atomic_write(folder / "stages_current.pickle", pickle.dumps(study.stages, protocol=pickle.HIGHEST_PROTOCOL))
    atomic_write(folder / "stages_recent.pickle", pickle.dumps(recent_stages, protocol=pickle.HIGHEST_PROTOCOL))
    atomic_write(folder / "forecast_scores.csv", pd.DataFrame(scores).to_csv(index=False).encode())
    write_json(folder / "settings.json", settings)
    write_json(folder / "audit.json", {"day_ahead_fit": audit, "second_day_fit": forward_audit,
        "summer_opening_soc_mwh": opening, "summer_closing_soc_mwh": closing,
        "solver": "gurobi", "published_solver_difference": solver_difference,
        "day_ahead_only_profit": {"current": float(annual_control.net_eur.sum()), "recent": float(revised.net_eur.sum()),
                                  "published_gurobi": float(ledger.net_eur.sum())},
        "prepared_files": {path.name: fingerprint(path) for path in folder.iterdir() if path.name not in ("manifest.json", "audit.json")}})
    write_json(folder / "manifest.json", manifest)
    print("Prepared all calibration candidates; frozen control reproduced", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require_local_execution()
    prepare(args)


if __name__ == "__main__":
    main()
