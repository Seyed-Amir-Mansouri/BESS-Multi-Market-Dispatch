"""Trace how the reference resolves charge shortages between IDA2 and delivery."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_activation import recovery_soc_bounds
from bess_optimizer.reserve_commitment import charge_change
from bess_optimizer.settlement import energy_settlement, wear_charges
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import SHORTAGE_MWH, diagnosed_days
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_paired_cycles import safe_leg_caps
from experiments.ida2_recovery_search import ordinary_delivery


def charge_coverage(position, quantity, battery, recovery):
    """Continuous charge bound with power and earlier charge limits held fixed."""
    prior = battery.initial_soc_mwh + np.cumsum(charge_change(position, battery))
    headroom = battery.usable_mwh - prior
    if recovery:
        high = recovery_soc_bounds(battery, (len(position) - recovery) / 4.)[1]
        headroom[recovery - 1] = min(headroom[recovery - 1], high - prior[recovery - 1])
    headroom[-1] = min(headroom[-1], battery.target_soc_mwh - prior[-1])
    gain = charge_change(position - quantity, battery) - charge_change(position, battery)
    covered = 0.
    for increment, room in zip(gain, headroom, strict=True):
        covered = min(covered + increment, max(0., room))
    return covered


def delivery_payoff(study, position, battery, recovery, buyback_price, release_price):
    physical = ordinary_delivery(position, battery, recovery)
    exported = np.maximum(physical, 0.)
    cash = energy_settlement(np.maximum(-physical, 0.), exported, position, release_price, buyback_price,
                             study.costs, study.auction.final_import_fee_eur_mwh)
    cost = sum(cash[key] for key in ("grid_charge_eur", "energy_tax_eur", "final_import_fee_eur"))
    return (cash["imbalance_eur"] - cost - wear_charges(exported, np.full_like(exported, .25), study.costs)).sum(axis=-1)


def single_contract_buyback(study, position, battery, recovery, cap, quote, price, supply, buyback_price, release_price):
    """Price all executable sizes at the original quote in each eligible contract."""
    safe, _ = safe_leg_caps(position, np.stack((cap, np.zeros_like(cap))), battery, recovery)
    lots = np.arange(1, int(np.round(safe.max() / LOT_MWH)) + 1)
    eligible, sizes = np.nonzero(lots[None, :] <= np.round(safe[:, None] / LOT_MWH))
    if not len(eligible):
        return {"best_single_buy_mwh": 0., "best_single_gain_eur": 0., "best_single_period": None}
    offer = -4. * LOT_MWH * lots[sizes]
    clear = -clear_bids(offer, quote[eligible], price[eligible], np.zeros(len(offer)), supply[eligible], .25, study.auction)
    stored = charge_change(position, battery)
    shortage = battery.target_soc_mwh - battery.initial_soc_mwh - stored.sum()
    restored = charge_change(position[eligible] - clear, battery) - stored[eligible]
    hit = (clear > 0.) & (restored <= shortage + 1e-8)
    clear, eligible = clear[hit], eligible[hit]
    if not len(eligible):
        return {"best_single_buy_mwh": 0., "best_single_gain_eur": 0., "best_single_period": None}
    planned = np.broadcast_to(position, (len(eligible), len(position))).copy()
    planned[np.arange(len(eligible)), eligible] -= clear
    total = delivery_payoff(study, planned, battery, recovery, buyback_price, release_price)
    reference = delivery_payoff(study, position, battery, recovery, buyback_price, release_price)
    gain = total - reference - clear * (price[eligible] + study.auction.fee_eur_mwh)
    best = int(gain.argmax())
    if gain[best] <= 0.:
        return {"best_single_buy_mwh": 0., "best_single_gain_eur": 0., "best_single_period": None}
    return {"best_single_buy_mwh": float(clear[best]), "best_single_gain_eur": float(gain[best]),
            "best_single_period": int(eligible[best])}


def buyback_audit(study, schedule, result, battery, stage, visible):
    timeline = pd.DatetimeIndex(result["delivery_utc"])
    recovery = recovery_index(timeline)
    position = (schedule["exported_mwh"] - schedule["imported_mwh"] + result["ida1_filled_mwh"] + result["ida2_filled_mwh"]).to_numpy()
    rows, quantiles, inputs = stage
    periods = timeline.get_indexer(rows.index)
    if (periods < 0).any():
        raise ValueError("IDA3 must use the existing delivery periods")
    opened = bool(visible and inputs is not None)
    actual_clear = rows["ida_status"].eq("cleared").to_numpy()
    price = np.full(len(timeline), np.nan)
    price[periods] = np.where(actual_clear, rows["ida_price"], np.nan)
    supply = np.zeros(len(timeline))
    supply[periods] = np.where(actual_clear, rows["ida_sell_volume"].fillna(0.).clip(lower=0.), 0.)
    quote = np.full(len(timeline), np.nan)
    forecast_mw = np.zeros(len(timeline))
    if opened:
        forecast_mw[periods] = submitted_caps(inputs[0], battery, study.auction)[0]
        quote[periods] = auction_quote_limits(quantiles, study.auction)[0]
    power = np.zeros(len(timeline))
    power[periods] = np.maximum(0., position[periods] + battery.import_mw / 4.)
    allowed = np.minimum(power, forecast_mw / 4.)
    realized_cap = np.floor(supply * study.auction.opposing_volume_share * 10. + 1e-7) / 40.
    executable = -clear_bids(-forecast_mw, quote, price, np.zeros(len(price)), supply, .25, study.auction)
    executable = np.minimum(power, executable)
    offered = result["ida3_bid_mw"].to_numpy()
    forecast_offered = np.clip(-offered / 4., 0., None)
    fill = result["ida3_filled_mwh"].to_numpy()
    buyback_price, release_price = schedule[["imbalance_down", "imbalance_up"]].to_numpy().T
    with_later = delivery_payoff(study, position + fill, battery, recovery, buyback_price, release_price)
    without_later = delivery_payoff(study, position, battery, recovery, buyback_price, release_price)
    exact_delivery = (result["imbalance_eur"] - result[["final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1)).sum()
    np.testing.assert_allclose(with_later, exact_delivery, atol=1e-6, rtol=0.)
    money = (result["ida3_trade_eur"] - result["ida3_fee_eur"] - result["ida3_revenue_tax_eur"]).sum()
    return {"ida3_gate_open_for_buyback": opened,
            **{name: float(charge_coverage(position, qty, battery, recovery)) for name, qty in (
                ("physical_coverage_mwh", power), ("forecast_volume_coverage_mwh", allowed),
                ("reported_volume_coverage_mwh", np.minimum(allowed, realized_cap)), ("quote_coverage_mwh", executable),
                ("submitted_coverage_mwh", forecast_offered), ("buy_fills_coverage_mwh", np.clip(-fill, 0., None)))},
            "reference_ida3_gain_eur": float(with_later + money - without_later),
            **single_contract_buyback(study, position, battery, recovery, allowed, quote, price, supply, buyback_price, release_price)}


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
        if args.audit_buybacks:
            row.update(buyback_audit(study, schedule, result, battery, study.stages[Market.IDA3][day], visible))
        records.append({"date": label, "ida2_report_available_for_ida3": bool(visible), **row})
        print(f"Reconciled the charge trace on {label}", flush=True)
    data = pd.DataFrame(records)
    atomic_write(args.output / "charge_trace.csv", data.to_csv(index=False).encode())
    attribution = {}
    if args.audit_buybacks:
        named = data.filter(regex="_coverage_mwh$")
        attribution = {"uses_settled_outcomes": True, "coverage_mwh": named.sum().to_dict(),
                       "single_contract_positive_days": int(data["best_single_gain_eur"].gt(.02).sum()),
                       "single_contract_buyback_gain_eur": float(data["best_single_gain_eur"].sum()),
                       "fixed_ida3_gain_eur": float(data["reference_ida3_gain_eur"].sum()),
                       "extra_eur_when_replacing_only_if_better": float((data["best_single_gain_eur"] - data["reference_ida3_gain_eur"]).clip(lower=0.).sum())}
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "shortage_threshold_mwh": SHORTAGE_MWH, "traced_days": len(data), "forecast_audit": audits,
               "ida2_report_late_days": int((~data["ida2_report_available_for_ida3"]).sum()),
               "ida3_days_covering_at_least_half": int(data["ida3_change_in_stored_charge_mwh"].ge(.5 * data["target_gap_after_ida2_mwh"]).sum()),
               "total_shortage_after_ida2_mwh": float(data["target_gap_after_ida2_mwh"].sum()),
               "total_charge_added_by_ida3_mwh": float(data["ida3_change_in_stored_charge_mwh"].sum()),
               "total_charge_added_in_delivery_mwh": float(data["delivery_change_in_stored_charge_mwh"].sum()),
               "buyback_attribution": attribution})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "examples", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--audit-buybacks", action="store_true")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
