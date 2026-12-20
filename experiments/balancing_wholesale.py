"""Case F. Stress the value of retaining flexibility at the day-ahead gate."""

import argparse
from dataclasses import replace
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.dispatch import Dispatch
from bess_optimizer.reserve import PRICE_FIELDS, stress_margins
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_day_ahead import plan_reserve_before_auction
from experiments.balancing_control_trace import prepare, require_local_execution, ROOT
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.phase2_policy import inventory
from experiments.phase2_study import CONTROL, ENTRY, evidence
from experiments.mfrr_scheduled_replay import OUTPUT as MFRR
from experiments.mfrr_positions import checked


OUTPUT = ROOT / "flexible-wholesale-v1"


def check_plan(asset, dispatch, protected, duty, costs, reference, prices, paths):
    hours = np.full(len(prices), .25)
    schedule = dispatch.exported_mwh - dispatch.imported_mwh
    guard = ReserveCommitment(protected[:, 0], protected[:, 1], 1, 2., repeat_fractions=duty, combine_full_call=True)
    shift = dispatch.settle(paths, costs, hours=hours).sum(axis=1) - reference.settle(paths, costs, hours=hours).sum(axis=1)
    weights = np.clip(.10 * len(shift) - np.arange(len(shift)), 0., 1.)
    tail = np.sort(shift) @ weights / weights.sum()
    if (not np.isfinite(shift).all() or tail < -asset.usable_mwh * BUDGET_EUR_MWH - .01
            or np.any(protected[-RECOVERY_QUARTERS:] > 1e-8)
            or not guard.baseline_is_feasible(schedule, hours, asset, len(hours) - RECOVERY_QUARTERS, 2.)
            or min(stress_margins(schedule, protected[:, 0], protected[:, 1], asset, 1, 2.)) < -1e-6
            or not np.allclose(inventory(schedule, asset.initial_soc_mwh), dispatch.soc_mwh, atol=1e-6, rtol=0.)
            or abs(dispatch.soc_mwh[-1] - asset.target_soc_mwh) > 1e-6):
        raise ValueError("Wholesale change violates a battery, reserve, handoff or downside constraint")
    return schedule, tail


def plan(signed, asset, study, forecast, scenarios, duty, planning):
    """No realized auction prices, competing curves or later publications in this decision."""
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    reference = Dispatch(signed.imported_mwh.to_numpy(), signed.exported_mwh.to_numpy(), signed.soc_mwh.to_numpy(),
                         study.solver[0])
    prices, paths = scenarios
    directional = forecast[list(PRICE_FIELDS)].to_numpy()
    started = perf_counter()
    selected, reserve, status, value = plan_reserve_before_auction(
        directional, prices, paths, reference, asset, costs, asset.usable_mwh * BUDGET_EUR_MWH, .10,
        RECOVERY_QUARTERS, planning, study.solver, expected_fraction=1.,
        repeat_fractions=duty, combine_full_call=True)
    position, tail = check_plan(asset, selected, reserve, duty, costs, reference, prices, paths)
    return pd.DataFrame(dict(delivery_utc=signed.delivery_utc, da_mwh=position, da_soc_mwh=selected.soc_mwh,
                             anticipated_up_mw=reserve[:, 0], anticipated_down_mw=reserve[:, 1],
                             forecast_up=directional[:, 0], forecast_down=directional[:, 1],
                             day_ahead_median=prices)), dict(status=status, weighted_reserve_eur=value,
                                                            wholesale_tail_delta_eur=tail, seconds=perf_counter() - started)


def common_dates():
    rows, eligible = evidence()
    report = json.loads((MFRR / "audit.json").read_bytes())
    data = checked(MFRR / "daily.csv", report["outputs"])
    if data.groupby("date").checked.nunique().max() != 1:
        raise ValueError("The scheduled mFRR cohorts disagree")
    labels = sorted(set(data.loc[data.checked, "date"]) & set(eligible.index))
    if len(labels) != 254 or not all("2025-11-01" <= k <= "2026-09-21" for k in labels):
        raise ValueError("Expected the matched development dates")
    return rows, labels


def sources():
    files = [Path(__file__), Path("bess_optimizer/reserve_day_ahead.py"), Path("bess_optimizer/reserve.py"),
             Path("experiments/balancing_control_trace.py"), CONTROL / "audit.json",
             MFRR / "audit.json", ENTRY / "audit.json"]
    return {str(p): fingerprint(p) for p in files}


def load(root, label, refs):
    report = json.loads((root / (label + ".json")).read_bytes())
    path = root / (label + ".csv")
    if report["inputs"] != refs or report["date"] != label or fingerprint(path) != report["outputs"][path.name]:
        raise ValueError("Changed wholesale receipt or source")
    return pd.read_csv(path, parse_dates=["delivery_utc"]), report


def run(output, months):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    started = perf_counter()
    refs = sources()
    data, labels = common_dates()
    selected = [k for k in labels if not months or k[:7] in months]
    if not selected or (months and set(months) != {k[:7] for k in selected}):
        raise ValueError("Invalid development months")
    todo = []
    output.mkdir(exist_ok=True, parents=True)
    for label in selected:
        if (output / (label + ".json")).exists():
            load(output, label, refs)
        else:
            todo.append(label)
    print(f"{len(todo)} day-ahead decisions to evaluate", flush=True)
    if not todo:
        return
    for i, (label, context) in enumerate(prepare(todo), 1):
        inputs = {k: context[k] for k in ("asset", "study", "forecast", "scenarios", "duty", "planning")}
        schedule, meta = plan(context["signed"][["delivery_utc", "imported_mwh", "exported_mwh", "soc_mwh"]], **inputs)
        baseline = data.loc[data.date.eq(label)].reset_index(drop=True)
        if not schedule.delivery_utc.equals(baseline.delivery_utc):
            raise ValueError("Wholesale periods differ from the original schedule")
        path = output / (label + ".csv")
        schedule.to_csv(path, index=False)
        delta = schedule.da_mwh - baseline.da_mwh
        receipt = dict(date=label, inputs=refs, outputs={path.name: fingerprint(path)}, **meta,
                       changed_mwh=delta.abs().sum(), da_change_eur=delta @ baseline.price_eur_mwh)
        (output / (label + ".json")).write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if i % 40 == 0 or i == len(todo):
            print(f"{i} decisions through {label} in {perf_counter() - started:.1f} s", flush=True)
    if refs != sources():
        raise ValueError("Wholesale sources changed during replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output, args.months)
