"""Reproduce the two-day DA control and isolate changes to the forward curve."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import confirmed_prices, gate_times
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_horizon import forward_forecast
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_prepare import ROOT as CALIBRATION, require_local_execution, simulate_da, verify_control
from experiments.forecast_calibration_study import load_prepared
from experiments.two_day_results import INPUTS


ROOT = Path("runs/forward_horizon_study")
PLAN = Path("docs/forward-horizon-plan.json")
CALIBRATION_DIR = CALIBRATION / "prepared"
DIAGNOSTIC = "forward_realized_diagnostic"
ONE_DAY = pd.Timedelta(days=1)


def decision_shifts(planning):
    """Use complete out-of-sample daily errors available before each DA gate."""
    frame = planning.assign(error=planning.price_eur_mwh - planning.forward_frozen)
    daily = frame.groupby("date").agg(known_at=("known_at", "max"), error=("error", "median"),
                                     finite=("error", lambda values: np.isfinite(values).all()),
                                     first_day=("q50", "median"), forward=("forward_frozen", "median"))
    daily = daily.loc[np.isfinite(daily.first_day)]
    records = []
    for day, row in daily.iterrows():
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        past = daily.loc[(daily.index >= day - 21 * ONE_DAY) & (daily.index < day)
                         & daily.known_at.lt(gate) & daily.finite]
        records.append({"date": day, "decision_gate_utc": gate, "recent_days": len(past),
                        "latest_publication_utc": past.known_at.max(), "forward_aligned_shift": row.first_day - row.forward,
                        "forward_recent_shift": .85 * float(past.error.median()) if len(past) >= 10 else 0.})
    return pd.DataFrame(records)


def prepare_planning(auctions, fixed, first, last):
    days = pd.date_range(first, pd.Timestamp(last) + ONE_DAY)
    products = [pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())) for day in days]
    timeline = pd.DatetimeIndex([interval for periods in products for interval in periods])
    frame = auctions.loc[auctions.market.eq(Market.DAY_AHEAD)].copy()
    frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    frame = frame.set_index("delivery_utc", verify_integrity=True).loc[timeline].reset_index()
    frame["date"] = np.repeat(days, [len(periods) for periods in products])
    if not frame.status.eq("cleared").all() or not np.isfinite(frame.price_eur_mwh).all() or not frame.duration_minutes.eq(15).all():
        raise ValueError("Every second-day plan needs complete cleared quarter-hour products")
    frame["known_at"] = confirmed_prices(frame)
    frame = frame.merge(fixed[["delivery_utc", "q10", "q50", "q90"]], on="delivery_utc", how="left", validate="one_to_one")
    if frame.loc[frame.date.le(last), ["q10", "q50", "q90"]].isna().any().any():
        raise ValueError("The frozen first-day forecast is incomplete")
    return frame


def prepare():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    settings, _, frozen = load_prepared()
    folder = ROOT / "prepared"
    folder.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), Path("experiments/forecast_calibration_prepare.py"), CALIBRATION_DIR / "manifest.json", CALIBRATION_DIR / "audit.json", PLAN]
    manifest_path = folder / "manifest.json"
    signature = {str(path): fingerprint(path) for path in sources}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest["sources"] != signature or any(fingerprint(folder / name) != checksum
                                                    for name, checksum in manifest["files"].items()):
            raise ValueError("The prepared second-day files changed")
        print("Verified second-day preparation", flush=True)
        return

    auctions, esios, gas = (pd.read_csv(INPUTS / f"{name}.csv") for name in ("omie", "esios", "mibgas"))
    templates = {period: pd.read_csv(CALIBRATION_DIR / f"da_current_{period}.csv", parse_dates=["date"])
                 for period in ("annual", "summer")}
    for frame in templates.values():
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    planning = prepare_planning(auctions, templates["annual"], *plan["annual_dates"])
    start = perf_counter()
    forward, actual, audit = forward_forecast((auctions, esios, gas), settings, pd.DatetimeIndex(planning.delivery_utc))
    if audit != frozen["second_day_fit"] or not np.array_equal(actual, planning.price_eur_mwh) or not np.isfinite(forward).all():
        raise ValueError("The reconstructed second-day forecast has different fit inputs or delivery periods")
    planning["forward_frozen"] = forward
    shifts = decision_shifts(planning)
    planning["first_delivery_date"] = planning.date - ONE_DAY
    planning = planning.merge(shifts.rename(columns={"date": "first_delivery_date"}), on="first_delivery_date", how="left", validate="many_to_one")
    planning["current"] = forward
    for variant in plan["variants"]:
        planning[variant] = planning["current"] + planning[f"{variant}_shift"].fillna(0.)
    planning[DIAGNOSTIC] = actual
    quantiles = np.full((len(planning), 9), np.nan)
    quantiles[:, [2, 4, 6]] = planning[["q10", "q50", "q90"]].to_numpy()
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    solver = make_solver("gurobi")
    fee = settings["auction_assumptions"]["final_import_fee_eur_mwh"]
    records = []
    for period, window in (("annual", "annual_dates"), ("summer", "joint_validation_dates")):
        template = templates[period]
        first, last = plan[window]
        targets = planning.loc[planning.first_delivery_date.between(first, last)]
        confirmed = targets.loc[targets.known_at.notna()]
        for variant in ("current", *plan["variants"], DIAGNOSTIC):
            tick = perf_counter()
            result = simulate_da(planning, quantiles, planning[variant].to_numpy(), template, battery, costs, fee, solver,
                                 first, last, opening=float(template.opening_soc_mwh.iat[0]), closing=float(template.target_soc_mwh.iat[-1]))
            if variant == "current":
                verify_control(result, template)
            atomic_write(folder / f"da_{variant}_{period}.csv", result.to_csv(index=False).encode())
            records.append({"period": period, "variant": variant, "net_eur": float(result.net_eur.sum()),
                            "seconds": perf_counter() - tick, "forecast_intervals": len(confirmed),
                            "mae_eur_mwh": None if variant == DIAGNOSTIC else float((confirmed[variant] - confirmed.price_eur_mwh).abs().mean())})
        print(f"Reproduced {period} control and settled second-day DA scenarios", flush=True)
    atomic_write(folder / "gate_audit.csv", shifts.to_csv(index=False).encode())
    atomic_write(folder / "forecast_scores.csv", pd.DataFrame(records).to_csv(index=False).encode())
    write_json(folder / "forecast_fit.json", {"fit": audit, "seconds": perf_counter() - start})
    write_json(manifest_path, {"sources": signature, "files": {path.name: fingerprint(path) for path in sorted(folder.glob("*")) if path != manifest_path}})


if __name__ == "__main__":
    require_local_execution()
    prepare()
