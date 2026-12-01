"""Trace how the reference resolves charge shortages between IDA2 and delivery."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import SHORTAGE_MWH, diagnosed_days
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan


def trace(schedule, result, battery):
    position = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy() + result["ida1_filled_mwh"].to_numpy()
    now = position + result["ida2_filled_mwh"].to_numpy()
    late = now + result["ida3_filled_mwh"].to_numpy()
    delivered = late + result["deviation_mwh"].to_numpy()
    changes = [charge_change(positions, battery).sum() for positions in (position, now, late, delivered)]
    prior, after_ida2, after_ida3, after_delivery = battery.target_soc_mwh - battery.initial_soc_mwh - np.asarray(changes)
    np.testing.assert_allclose(after_delivery, 0., rtol=0., atol=1e-6)
    cash = auction_profit_breakdown(schedule, result, battery).sum(numeric_only=True)
    return {"target_gap_before_ida2_mwh": prior, "target_gap_after_ida2_mwh": after_ida2,
            "target_gap_after_ida3_mwh": after_ida3, "ida3_change_in_stored_charge_mwh": after_ida2 - after_ida3,
            "delivery_change_in_stored_charge_mwh": after_ida3 - after_delivery,
            "ida3_buys_mwh": float(-result["ida3_filled_mwh"].clip(upper=0.).sum()),
            "ida3_sales_mwh": float(result["ida3_filled_mwh"].clip(lower=0.).sum()),
            "delivery_recovery_mwh": float(result["deviation_mwh"].abs().sum()),
            **{name: float(cash[name]) for name in ("ida2_eur", "ida3_eur", "imbalance_eur", "delivery_cost_eur", "net_eur")}}


def run(args):
    if (args.start, args.end) != (START, DESIGN_END):
        raise ValueError("Trace the published buyback shortlist on the March–April development dates")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    observed = diagnosed_days(known, CONTROL, args.examples, study.battery).set_index("date")
    observed = observed.loc[observed["target_gap_after_ida2_mwh"].ge(SHORTAGE_MWH)]
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for label, recorded in observed.iterrows():
        day = pd.Timestamp(label)
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, result, battery, market_opportunities(study, day, schedule, battery))
        row = trace(schedule, result, battery)
        np.testing.assert_allclose(row["net_eur"], fixed.at[label, "net_eur"], atol=.02, rtol=0.)
        np.testing.assert_allclose(row["target_gap_after_ida2_mwh"], recorded["target_gap_after_ida2_mwh"], atol=1e-6, rtol=0.)
        issue = result["ida2_position_known_at"].iat[0]
        visible = pd.notna(issue) and issue < study.stages[Market.IDA3][day][0]["gate"].iat[0]
        records.append({"date": label, "ida2_report_available_for_ida3": bool(visible), **row})
        print(f"Reconciled the charge trace on {label}", flush=True)
    data = pd.DataFrame(records)
    atomic_write(args.output / "charge_trace.csv", data.to_csv(index=False).encode())
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "shortage_threshold_mwh": SHORTAGE_MWH, "traced_days": len(data), "forecast_audit": audits,
               "ida2_report_late_days": int((~data["ida2_report_available_for_ida3"]).sum()),
               "ida3_days_covering_at_least_half": int(data["ida3_change_in_stored_charge_mwh"].ge(.5 * data["target_gap_after_ida2_mwh"]).sum()),
               "total_shortage_after_ida2_mwh": float(data["target_gap_after_ida2_mwh"].sum()),
               "total_charge_added_by_ida3_mwh": float(data["ida3_change_in_stored_charge_mwh"].sum()),
               "total_charge_added_in_delivery_mwh": float(data["delivery_change_in_stored_charge_mwh"].sum())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "examples", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
