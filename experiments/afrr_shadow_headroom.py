"""Issue a reserve-aware shadow schedule from verified pre-day-ahead receipts."""

import argparse
import json
from dataclasses import replace
from datetime import date, timedelta
from io import StringIO
from pathlib import Path
from time import perf_counter

import pandas as pd

from bess_optimizer.activation_risk import REPEAT_HISTORY, read_activation_history, repeat_call_fractions
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, make_solver
from bess_optimizer.pilot.afrr_capture import ACTIVATION, archive_rows, observed_values
from bess_optimizer.pilot.schedule import read_schedule, utc_timestamp, verify_dispatch
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_day_ahead import plan_reserve_before_auction
from experiments.afrr_da_forecast_evidence import verify as verify_capacity_forecast
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc, sha256
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.pilot_da_challenger import checked_package


def visible_call_history(archive, day, snapshot, checked_at):
    last = day - timedelta(days=REPEAT_HISTORY["delay_days"])
    first = last - timedelta(days=REPEAT_HISTORY["lookback_days"] - 1)
    rows, evidence = archive_rows(archive, first, last, checked_at, snapshot)
    if rows.empty:
        return None, evidence
    observed = observed_values(rows).groupby(level="delivery_utc").tail(1)
    values = observed[list(ACTIVATION)].reset_index().drop(columns="received_utc")
    return read_activation_history(StringIO(values.to_csv(index=False))), evidence


def verified_control(comparison_dir, day, gate, snapshot, forecast_hash, selection):
    raw = (comparison_dir / "comparison.json").read_bytes()
    decision = json.loads(raw)
    if (decision["kind"] != "day_ahead_cash_screen_shadow_comparison" or decision["historical_snapshot"]
            or decision["delivery_date"] != day.isoformat() or utc_timestamp(decision["gate_utc"]) != gate
            or not utc_timestamp(decision["as_of_utc"]) <= snapshot < gate
            or decision["forecast_manifest_sha256"] != forecast_hash or decision["selection_sha256"] != selection):
        raise ValueError("The selected shadow schedule must use the same verified forecast package and day-ahead gate")
    label = "control" if decision["used_original_forward"] else "aligned"
    name = f"{label}-plan.json"
    payload = (comparison_dir / name).read_bytes()
    if (decision["challenger_plan"] != name or decision["plans"][label]["file"] != name
            or decision["plans"][label]["sha256"] != sha256(payload)):
        raise ValueError("The signed cash screen no longer identifies the selected schedule")
    plan = json.loads(payload)
    if (plan["asset_sha256"] != decision["asset_sha256"] or plan["delivery_date"] != day.isoformat()
            or utc_timestamp(plan["as_of_utc"]) != utc_timestamp(decision["as_of_utc"])):
        raise ValueError("The selected schedule differs from the signed comparison")
    return plan, sha256(raw), sha256(payload)


def issue(args, *, clock=now_utc):
    start = perf_counter()
    snapshot = clock()
    day, gate, _, _, scenarios, _, selection, forecast_hash = checked_package(args.forecast_package, snapshot, False)
    if day != args.date:
        raise ValueError("The forecast package and capacity quote must cover the same requested delivery date")
    plan, comparison_hash, schedule_hash = verified_control(args.comparison, day, gate, snapshot, forecast_hash, selection)
    rows = read_schedule(plan)
    timeline = pd.DatetimeIndex(rows.delivery_utc)
    _, before_da = verify_capacity_forecast(args, clock=clock)
    if (not pd.DatetimeIndex(before_da.delivery_utc).equals(timeline)
            or not before_da.received_utc.map(utc_timestamp).le(snapshot).all()):
        raise ValueError("The earlier capacity quote was unavailable at the shadow planning snapshot")
    observed, receipts = visible_call_history(args.activation_receipts, day, snapshot, clock())
    duty = repeat_call_fractions(observed, timeline) if observed is not None else None
    asset = replace(Battery(**plan["battery"]), terminal_soc_mwh=plan["closing_soc_mwh"])
    costs = TradingCosts(**plan["costs"])
    baseline = Dispatch(rows.imported_mwh.to_numpy(), rows.exported_mwh.to_numpy(), rows.soc_mwh.to_numpy(), plan["solver"])
    if duty is None:
        candidate, offered, status, expected_eur = baseline, None, "no_verified_activation_history", None
    else:
        solver, backup = make_solver("gurobi"), make_solver("gurobi")
        for engine in (solver, backup):
            engine[1].options["Threads"] = 1
        solver[1].options["TimeLimit"] = 5.
        candidate, offered, status, expected_eur = plan_reserve_before_auction(
            before_da[list(PRICE_FIELDS)].to_numpy(), rows.price_eur_mwh.to_numpy(), scenarios, baseline, asset, costs,
            asset.usable_mwh * BUDGET_EUR_MWH, .10, RECOVERY_QUARTERS, solver, backup,
            expected_fraction=.5, repeat_fractions=duty, combine_full_call=True,
        )
    verify_dispatch(candidate, asset)
    closing = float(candidate.soc_mwh[-1])
    net = candidate.settle(rows.price_eur_mwh.to_numpy(), costs, hours=.25)
    schedule = [{**original, "imported_mwh": float(candidate.imported_mwh[t]), "exported_mwh": float(candidate.exported_mwh[t]),
                 "soc_mwh": float(candidate.soc_mwh[t]), "expected_net_eur": float(net[t])}
                for t, original in enumerate(plan["schedule"])]
    received = clock()
    output = {**plan, "schedule": schedule, "as_of_utc": snapshot.isoformat(), "expected_net_eur": float(net.sum()),
              "closing_soc_mwh": closing, "solver": candidate.solver, "runtime_seconds": perf_counter() - start,
              "adverse_net_eur": None, "reserve_headroom": {"status": status, "received_utc": received.isoformat(),
                  "shadow_snapshot_utc": snapshot.isoformat(), "scope": "operator_review",
                  "comparison_sha256": comparison_hash, "control_schedule_sha256": schedule_hash,
                  "capacity_forecast_sha256": sha256((args.archive / f"{day}.zip").read_bytes()),
                  "activation_receipts_sha256": receipts, "expected_capacity_eur": expected_eur,
                  "indicative_capacity_mw_quarters": None if offered is None else float(offered.sum()),
                  "runtime_seconds": perf_counter() - start}}
    read_schedule(output)

    def check_publication():
        if not snapshot <= received <= clock() < gate:
            raise ValueError("The reserve-aware schedule missed the day-ahead gate")

    atomic_create(args.output, json_bytes(output), validate_publication=check_publication)
    return output["reserve_headroom"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--date", type=date.fromisoformat, required=True)
    for name in ("forecast-package", "comparison", "model", "archive", "receipts", "omie-archive", "activation-receipts", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    require_local_execution()
    result = issue(args)
    print(f"Saved the reserve-aware shadow schedule with status {result['status']}")


if __name__ == "__main__":
    main()
