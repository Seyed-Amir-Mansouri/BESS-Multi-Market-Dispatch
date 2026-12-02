"""Add continuous trading to the fixed linked four-auction reference."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.continuous import ContinuousAssumptions
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import continuous_gate
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.rolling_continuous import ORDER_COLUMNS, RECENT, archive_days, fills_in_window, read_tape
from bess_optimizer.rolling_continuous import recovery_history, recovery_premiums, replay_day, select_replay_days
from experiments.auction_timing_carry import PRIMARY_DATES, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import check_earlier_auctions, day_plan
from experiments.linked_afrr_pilot import load_reserve_pilot, reserve_day


def run(args):
    args.start, args.end = PRIMARY_DATES
    study = load_study(args)
    fixed = read_control(study, args.control_replay).query("policy == @CONTROL").set_index("date")
    continuous = ContinuousAssumptions()
    execution = replace(study.auction, fee_eur_mwh=continuous.fee_eur_mwh, quote_buffer_eur_mwh=continuous.quote_buffer_eur_mwh,
                        opposing_volume_share=continuous.opposing_volume_share)
    history = recovery_history(study.imbalance, study.market_inputs[0])
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    analogs = price_analogs(study)
    daily, orders, reference, untimed = [], [], [], 0
    afrr_daily, awards, backup, quotes = [], [], [], []
    with ZipFile(args.archive) as book:
        sessions = archive_days(book)
        days, _ = select_replay_days(study.dates, sessions, args.pilot_start, args.pilot_end, require_complete=True, require_prior=True)
        reserve = load_reserve_pilot(args, days) if args.afrr_forecast else None
        forecasts, audit = forecast_months(replace(study, dates=days), adaptive_errors=True)
        for day in days:
            date = day.date().isoformat()
            plan, battery = day_plan(study, day, forecasts[day], analogs, costs)
            timeline = pd.DatetimeIndex(plan["delivery_utc"])
            tape, missing_time = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
            untimed += missing_time
            original = study.replay(day, plan, battery, auction_scenario_policy=auction_paths)
            base = float(original["net_eur"].sum())
            np.testing.assert_allclose(base, fixed.at[date, "net_eur"], atol=.02, rtol=0.)
            common = (plan, day, study.stages, tape, recovery_premiums(history, day), battery, study.costs,
                      study.auction, execution, study.solver, study.settings["risk_weight"], TOLERANCE_MWH)
            candidate, ledger = replay_day(*common, RECENT, continuous.slippage_eur_mwh, auction_scenario_policy=auction_paths)
            check_earlier_auctions(original, candidate)
            np.testing.assert_allclose(candidate["soc_mwh"].iat[-1], battery.target_soc_mwh, atol=1e-6, rtol=0.)
            for order in ledger:
                when, observed, expiry = (order[name] for name in ("decision_utc", "last_observation_utc", "expiry_utc"))
                delivery = order["delivery_utc"]
                if not observed < when < expiry <= pd.Timestamp(continuous_gate(delivery)):
                    raise ValueError(f"{date}: continuous order violates its observation or trading window")
                fill = fills_in_window(tape, timeline.get_loc(delivery), when, expiry, order["bid_mw"], order["limit_eur_mwh"],
                                       continuous.opposing_volume_share, continuous.slippage_eur_mwh)
                np.testing.assert_allclose(fill, order["filled_mwh"], atol=1e-7, rtol=0.)
                orders.append(order)
            profit = float(candidate["net_eur"].sum())
            fills = np.asarray([entry["filled_mwh"] for entry in ledger], dtype=float)
            daily.append({"date": date, "four_auction_net_eur": base, "with_continuous_net_eur": profit,
                          "value_of_continuous_eur": profit - base, "continuous_bought_mwh": float(-fills[fills < 0.].sum()),
                          "continuous_sold_mwh": float(fills[fills > 0.].sum()),
                          "continuous_cash_eur": float((candidate["continuous_trade_eur"] - candidate["continuous_fee_eur"]
                                                        - candidate["continuous_revenue_tax_eur"]).sum()),
                          "recovery_change_mwh": float(candidate["deviation_mwh"].abs().sum() - original["deviation_mwh"].abs().sum())})
            da_position = plan["exported_mwh"] - plan["imported_mwh"]
            reference.append(original.assign(opening_soc_mwh=battery.initial_soc_mwh, target_soc_mwh=battery.target_soc_mwh,
                                             day_ahead_mwh=da_position, after_ida1_mwh=da_position + original["ida1_filled_mwh"]))
            if reserve is not None:
                cases, clears, initial, updates = reserve_day(reserve, study, day, plan, battery, original, history,
                                                              continuous=candidate, common=common, slippage=continuous.slippage_eur_mwh)
                afrr_daily.extend(cases)
                awards.extend(clears)
                backup.extend(initial)
                quotes.extend(updates)
            print(f"Replayed {date}", flush=True)
    table = pd.DataFrame(daily).set_index("date")
    inventory = fixed["net_with_inventory_eur"].reindex(table.index)
    weights = np.clip(.10 * len(table) - np.arange(len(table)), 0., 1.)
    tail_change = float(weights @ (np.sort(inventory + table["value_of_continuous_eur"]) - np.sort(inventory)) / weights.sum())
    totals = table.sum().to_dict()
    summary = {**study.contract, "dates": days[[0, -1]].strftime("%Y-%m-%d").tolist(), "days": len(days),
               "archive_sha256": fingerprint(args.archive), "untimed_trades_excluded": untimed, "continuous_assumptions": asdict(continuous),
               "reference_sha256": fingerprint(args.control_replay / "daily.csv"), "forecast_audit": audit, "totals": totals,
               "weakest_tenth_change_eur": tail_change}
    if reserve is not None:
        results = pd.DataFrame(afrr_daily)
        results = results.join(table, on="date", validate="many_to_one")
        results["without_afrr_eur"] = np.where(results["case"].eq("auctions_afrr"), results["four_auction_net_eur"],
                                               results["with_continuous_net_eur"])
        results["value_of_afrr_eur"] = results["net_eur"] - results["without_afrr_eur"]
        results["value_vs_auctions_eur"] = results["net_eur"] - results["four_auction_net_eur"]
        results["missed_delivery"] = results["fully_delivered"].eq(False)
        matched = results.loc[results["status"].ne("unverified clearing")]
        matched_days = table.loc[matched["date"].unique()]
        if matched_days.empty:
            raise ValueError("No dates with verifiable aFRR capacity clearing")
        summary["afrr"] = {**reserve.note, "matched_days": len(matched_days),
                           "unconfirmed_dates": results.loc[results["status"].eq("position unconfirmed"), "date"].unique().tolist(),
                           "unverified_clearing_dates": results.loc[results["status"].eq("unverified clearing"), "date"].unique().tolist(),
                           "awarded_dates": matched.loc[matched["status"].eq("awarded"), "date"].unique().tolist(),
                           "four_auction_net_eur": float(matched_days["four_auction_net_eur"].sum()),
                           "with_continuous_net_eur": float(matched_days["with_continuous_net_eur"].sum()),
                           "cases": matched.groupby(["case", "export_first"], as_index=False)[[
                               "net_eur", "capacity_eur", "activation_eur", "requested_mwh", "missed_mwh", "missed_delivery",
                               "value_of_afrr_eur", "value_vs_auctions_eur",
                           ]].sum().to_dict("records")}
        for name, frame in (("afrr_daily.csv", results), ("afrr_capacity.csv", pd.DataFrame(awards)),
                            ("afrr_backup_energy.csv", pd.DataFrame(backup)), ("afrr_energy_updates.csv", pd.DataFrame(quotes))):
            atomic_write(args.output / name, frame.to_csv(index=False).encode())
    atomic_write(args.output / "daily.csv", table.to_csv().encode())
    atomic_write(args.output / "orders.csv", pd.DataFrame(orders, columns=ORDER_COLUMNS).to_csv(index=False).encode())
    atomic_write(args.output / "reference_dispatch.csv", pd.concat(reference, ignore_index=True).to_csv(index=False).encode())
    write_json(args.output / "summary.json", summary)
    print(f"Continuous trading value {totals['value_of_continuous_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "archive", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--pilot-start", default="2026-08-01")
    parser.add_argument("--pilot-end", default="2026-08-16")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    for name in ("forecast", "market", "curves", "activations"):
        parser.add_argument(f"--afrr-{name}", type=Path)
    parser.add_argument("--afrr-energy-limits", nargs=2, type=float, default=(-1000., 1000.), metavar=("MIN", "MAX"))
    args = parser.parse_args()
    afrr_inputs = (args.afrr_forecast, args.afrr_market, args.afrr_curves, args.afrr_activations)
    if any(afrr_inputs) and not all(afrr_inputs):
        parser.error("Use --afrr-forecast, --afrr-market, --afrr-curves and --afrr-activations together")
    run(args)
