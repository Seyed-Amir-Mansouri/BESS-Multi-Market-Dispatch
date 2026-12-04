"""Review the two-day control and frozen cash-screen challenger at one day-ahead gate."""

import argparse
import json
from datetime import date, timedelta
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Dispatch, TradingCosts
from bess_optimizer.market import Market
from bess_optimizer.pilot.schedule import build_plan, read_schedule, utc_timestamp
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH, screen
from experiments.forward_prospective import PROTOCOL, SELECTION
from experiments.pilot_da_prices import CASH_SCREEN_INPUTS, PRICE_FILES


SCENARIO_COUNT = 32


def digest(payload):
    return sha256(payload).hexdigest()


def check_policy(evidence):
    lock = json.loads(PROTOCOL.read_bytes())
    signed = SELECTION.read_bytes()
    fingerprint = digest(signed)
    if lock["selection_sha256"] != fingerprint or evidence["inputs"]["selection_sha256"] != fingerprint:
        raise ValueError("The forecast package needs the selected frozen price policy")
    selection = json.loads(signed)
    screen_source = "experiments/forward_cash_screen_prepare.py"
    tail_source = "experiments/recovery_budget_report.py"
    for path, required in ((screen_source, selection["sources"][screen_source]), (tail_source, lock["sources"][tail_source])):
        if digest(Path(path).read_bytes()) != required:
            raise ValueError(f"The frozen cash screen source changed: {path}")
    return fingerprint


def checked_package(directory, snapshot, historical):
    manifest = (directory / PRICE_FILES[1]).read_bytes()
    report = json.loads(manifest)
    if report["schema"] != 1 or report["kind"] != "frozen_day_ahead_control_prices" or report["lookahead_days"] != 2:
        raise ValueError("Choose a two-day frozen control forecast package")
    first = date.fromisoformat(report["delivery_date"])
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(first)).tz_convert("UTC")
    issue = utc_timestamp(report["received_utc"])
    if (utc_timestamp(report["gate_utc"]) != gate
            or not utc_timestamp(report["input_snapshot_utc"]) <= issue <= snapshot < gate):
        raise ValueError("The comparison needs issued forecasts available before the day-ahead gate")
    if report["historical_rehearsal"] and not historical:
        raise ValueError("Set a historical comparison time for a historical forecast package")
    if "cash_screen_inputs_sha256" not in report:
        raise ValueError("Issue the forecast package with --cash-screen-inputs for shadow challenger review")
    selection = check_policy(report)
    prices = (directory / PRICE_FILES[0]).read_bytes()
    scenario_payload = (directory / CASH_SCREEN_INPUTS).read_bytes()
    if report["forecasts_sha256"] != digest(prices) or report["cash_screen_inputs_sha256"] != digest(scenario_payload):
        raise ValueError("Forecast or cash-scenario files differ from their issuance hashes")
    scenario_data = json.loads(scenario_payload)
    intervals = pd.DatetimeIndex(Market.DAY_AHEAD.periods(first))
    expected = intervals.append(pd.DatetimeIndex(Market.DAY_AHEAD.periods(first + timedelta(days=1))))
    frame = pd.read_csv(BytesIO(prices))
    if not (pd.DatetimeIndex(frame.delivery_utc.map(utc_timestamp)).equals(expected)
            and frame.received_utc.map(utc_timestamp).eq(issue).all()
            and report["forecast_intervals"] == len(expected) and report["first_day_intervals"] == len(intervals)
            and np.isfinite(frame.price_eur_mwh).all()):
        raise ValueError("The frozen prices need one finite issued value for each of the two delivery days")
    frame["price_eur_mwh"] = frame.price_eur_mwh.astype(float)
    scenarios = np.asarray(scenario_data["scenario_prices_eur_mwh"], dtype=float)
    first_day_forward = np.asarray(scenario_data["first_day_forward_prices_eur_mwh"], dtype=float)
    if (scenario_data["kind"] != "frozen_day_ahead_cash_inputs" or scenario_data["schema"] != 1
            or scenario_data["delivery_date"] != first.isoformat()
            or not pd.DatetimeIndex(list(map(utc_timestamp, scenario_data["delivery_utc"]))).equals(intervals)
            or scenarios.shape != (SCENARIO_COUNT, len(intervals)) or first_day_forward.shape != (len(intervals),)
            or not np.isfinite(scenarios).all() or not np.isfinite(first_day_forward).all()):
        raise ValueError("The cash scenarios and earlier forward prices must match the first day's delivery grid")
    shift = float(np.median(frame.price_eur_mwh.iloc[:len(intervals)]) - np.median(first_day_forward))
    frame.loc[len(intervals):, "price_eur_mwh"] += shift
    aligned_prices = frame.to_csv(index=False, lineterminator="\n").encode()
    return first, gate, prices, aligned_prices, scenarios, shift, selection, digest(manifest)


def dispatch_for_screen(plan):
    rows = read_schedule(plan)
    return Dispatch(rows.imported_mwh.to_numpy(), rows.exported_mwh.to_numpy(), rows.soc_mwh.to_numpy(), plan["solver"])


def compare(args, *, clock=lambda: pd.Timestamp.now(tz="UTC")):
    tick = perf_counter()
    historical = args.as_of is not None
    now = clock()
    snapshot = utc_timestamp(args.as_of) if historical else now
    if snapshot > now:
        raise ValueError("Use a current or historical shadow comparison time")
    if args.output.exists():
        raise ValueError("Choose a new directory for the paired shadow review")
    first, gate, prices, aligned_prices, scenarios, shift, selection, manifest_hash = checked_package(
        args.forecast_package, snapshot, historical)
    asset_hash = digest(args.asset_config.read_bytes())
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "comparison"
        staged.mkdir()
        baseline_path, aligned_path = Path(work) / "control-forecasts.csv", staged / "aligned-forecasts.csv"
        baseline_path.write_bytes(prices)
        aligned_path.write_bytes(aligned_prices)
        common = dict(delivery_date=first, as_of=snapshot.isoformat(), asset_config=args.asset_config,
                      opening_soc_mwh=args.opening_soc_mwh, max_forecast_age_hours=args.max_forecast_age_hours,
                      adverse_price_eur_mwh=None, solver=args.solver)
        control, aligned = (build_plan(SimpleNamespace(forecast=source, **common)) for source in (baseline_path, aligned_path))
        if (control["asset_sha256"] != asset_hash or aligned["asset_sha256"] != asset_hash
                or any(control[key] != aligned[key] for key in ("battery", "costs", "solver"))):
            raise ValueError("Both shadow plans require identical battery assumptions, costs and solver")
        costs = TradingCosts(**control["costs"])
        budget = control["battery"]["usable_mwh"] * BUDGET_EUR_MWH
        _, tail, use_control = screen(dispatch_for_screen(aligned), dispatch_for_screen(control), scenarios,
                                      np.full(scenarios.shape[1], .25), costs, budget)
        selection_path = "control-plan.json" if use_control else "aligned-plan.json"
        plans = {}
        for label, plan in (("control", control), ("aligned", aligned)):
            plan.update(historical_snapshot=historical, paired_shadow_review=True, forward_prices=label)
            path = staged / f"{label}-plan.json"
            payload = (json.dumps(plan, indent=2, allow_nan=False) + "\n").encode()
            path.write_bytes(payload)
            plans[label] = {"file": path.name, "sha256": digest(payload), "expected_net_eur": plan["expected_net_eur"],
                            "first_day_closing_soc_mwh": plan["closing_soc_mwh"]}
        result = {"schema": 1, "kind": "day_ahead_cash_screen_shadow_comparison", "historical_snapshot": historical,
                  "delivery_date": first.isoformat(), "as_of_utc": snapshot.isoformat(), "gate_utc": gate.isoformat(),
                  "forecast_manifest_sha256": manifest_hash, "selection_sha256": selection, "asset_sha256": asset_hash,
                  "opening_soc_mwh": control["battery"]["initial_soc_mwh"],
                  "second_day_terminal_soc_mwh": control["battery"]["terminal_soc_mwh"],
                  "forward_shift_eur_mwh": shift, "cash_scenario_count": len(scenarios), "scenario_budget_eur": budget,
                  "aligned_relative_cash_tail_eur": float(tail), "used_original_forward": bool(use_control),
                  "challenger_plan": selection_path, "plans": plans, "runtime_seconds": perf_counter() - tick}
        (staged / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for attempt in range(2):
            if not historical and not snapshot <= clock() < gate:
                raise ValueError("The paired shadow review missed the gate or the clock moved backwards")
            try:
                staged.rename(args.output)
                break
            except PermissionError:
                if attempt or args.output.exists():
                    raise
                sleep(.05)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forecast-package", type=Path, required=True)
    parser.add_argument("--asset-config", type=Path, required=True)
    parser.add_argument("--opening-soc-mwh", type=float, required=True)
    parser.add_argument("--as-of", help="Historical review time with UTC offset")
    parser.add_argument("--max-forecast-age-hours", type=float, default=24.)
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="gurobi")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    require_local_execution()
    try:
        result = compare(args)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(2, f"{error}\n")
    print(f"Verified shadow challenger selected {result['challenger_plan']} with tail cash EUR {result['aligned_relative_cash_tail_eur']:.2f}")


if __name__ == "__main__":
    main()
