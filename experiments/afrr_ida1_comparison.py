"""Compare keeping and skipping IDA1 when both strategies can sell aFRR."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.rolling_continuous import recovery_history
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.four_auction_cash_breakdown import skip_orders
from experiments.ida2_dispatch_study import day_plan
from experiments.linked_afrr_pilot import load_reserve_pilot, reserve_day


def paired_results(daily, compare_pending=False):
    policy_field = "policy" if compare_pending else "ida1_enabled"
    names = {"with_ida1": "with_ida1_eur", "without_ida1": "without_ida1_eur",
             "pending_ida1": "pending_ida1_eur"} if compare_pending else {True: "with_ida1_eur", False: "without_ida1_eur"}
    order = ["date", "export_first", policy_field]
    if daily.duplicated(order).any():
        raise ValueError("The paired aFRR results require one row per day, policy, and activation order")
    unmatched = sorted(daily.loc[daily["status"].eq("unverified clearing"), "date"].unique())
    matched = daily.loc[~daily["date"].isin(unmatched)]
    if (matched.empty or not matched.groupby("date").size().eq(2 * len(names)).all()
            or matched["net_eur"].isna().any() or set(matched[policy_field]) != names.keys()
            or set(matched["export_first"]) != {True, False}):
        raise ValueError("The paired comparison needs both activation orders for all policies on each matched day")
    profits = matched.pivot(index=["date", "export_first"], columns=policy_field, values="net_eur")
    paired = profits.rename(columns=names).reset_index()
    paired["change_without_ida1_eur"] = paired["without_ida1_eur"] - paired["with_ida1_eur"]
    if compare_pending:
        paired["change_pending_ida1_eur"] = paired["pending_ida1_eur"] - paired["with_ida1_eur"]
    return matched, paired, unmatched


def run(args):
    args.start = args.end = None
    study = load_study(args)
    fixed = read_control(study, args.control_replay).query("policy == @CONTROL").set_index("date")
    days = pd.date_range(args.test_start, args.test_end)
    if days.empty or not days.isin(study.dates).all():
        raise ValueError("Choose test dates within the archived fixed auction replay")
    reserve = load_reserve_pilot(args, days)
    history = recovery_history(study.imbalance, study.market_inputs[0])
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    analogs = price_analogs(study)
    forecasts, audit = forecast_months(replace(study, dates=days), adaptive_errors=True)
    daily, capacity, backup, updates = [], [], [], []
    for day in days:
        date = day.strftime("%Y-%m-%d")
        plan, battery = day_plan(study, day, forecasts[day], analogs, costs)
        originals = {
            True: study.replay(day, plan, battery, auction_scenario_policy=auction_paths),
            False: study.replay(day, plan, battery, auction_scenario_policy=auction_paths,
                                auction_order_policies={Market.IDA1: skip_orders}),
        }
        np.testing.assert_allclose(originals[True]["net_eur"].sum(), fixed.at[date, "net_eur"], atol=.02, rtol=0.)
        np.testing.assert_array_equal(originals[False][["ida1_bid_mw", "ida1_filled_mwh"]].to_numpy(), 0.)
        np.testing.assert_allclose(originals[False]["da_trade_eur"], originals[True]["da_trade_eur"], atol=1e-8, rtol=0.)
        policies = [("with_ida1", True), ("without_ida1", False)]
        if args.pending_ida1:
            policies.append(("pending_ida1", True))
        for policy, enabled in policies:
            original = originals[enabled]
            labels = {"ida1_enabled": enabled}
            if args.pending_ida1:
                labels["policy"] = policy
            np.testing.assert_allclose(original["soc_mwh"].iat[-1], battery.target_soc_mwh, atol=1e-6, rtol=0.)
            cases, clears, initial, quotes = reserve_day(reserve, study, day, plan, battery, original, history,
                                                         pending_ida1=policy == "pending_ida1")
            daily.extend({**row, **labels, "auction_only_eur": float(original["net_eur"].sum()),
                          "ida1_gross_mwh": float(original["ida1_filled_mwh"].abs().sum())} for row in cases)
            for dest, records in ((capacity, clears), (backup, initial), (updates, quotes)):
                dest.extend({**row, **labels} for row in records)
        print(f"Compared IDA1 policies for {date}", flush=True)

    daily = pd.DataFrame(daily)
    matched, paired, unmatched = paired_results(daily, args.pending_ida1)
    daily["matched"] = ~daily["date"].isin(unmatched)
    matched = matched.assign(
        days_with_awards=matched["status"].eq("awarded"),
        days_position_unconfirmed=matched["status"].eq("position unconfirmed"),
        days_missed_delivery=matched["fully_delivered"].eq(False),
    )
    fields = ["net_eur", "auction_only_eur", "capacity_eur", "activation_eur", "requested_mwh", "missed_mwh",
              "ida1_gross_mwh", "days_with_awards", "days_position_unconfirmed", "days_missed_delivery"]
    labels = ["export_first", "ida1_enabled"]
    changes = ["change_without_ida1_eur"]
    if args.pending_ida1:
        labels.append("policy")
        changes.append("change_pending_ida1_eur")
    totals = matched.groupby(labels, as_index=False)[fields].sum()
    differences = paired.groupby("export_first", as_index=False)[changes].sum()
    for name, frame in (("daily_cases", daily), ("paired_daily", paired), ("capacity", pd.DataFrame(capacity)),
                        ("backup_energy", pd.DataFrame(backup)), ("energy_updates", pd.DataFrame(updates))):
        atomic_write(args.output / f"{name}.csv", frame.to_csv(index=False).encode())
    write_json(args.output / "summary.json", {**study.contract, "dates": days[[0, -1]].strftime("%Y-%m-%d").tolist(),
               "matched_dates": sorted(matched["date"].unique()), "unverified_clearing_dates": unmatched,
               "solver": study.solver[0], "control_sha256": fingerprint(args.control_replay / "daily.csv"),
               "capacity_forecast_sha256": fingerprint(args.afrr_forecast / "intervals.csv"),
               "balancing_archive_sha256": fingerprint(args.afrr_market), "afrr": reserve.note, "day_ahead_forecast": audit,
               "cases": totals.to_dict("records"), "difference": differences.to_dict("records")})
    print(totals[[*labels, "net_eur", "capacity_eur"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "afrr-forecast", "afrr-market", "afrr-curves", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--afrr-activations", type=Path, help="Provider records if available, otherwise use public system activations")
    parser.add_argument("--pending-ida1", action="store_true", help="Also bid reserve against all possible pending IDA1 fills")
    parser.add_argument("--afrr-energy-limits", nargs=2, type=float, default=(-1000., 1000.), metavar=("MIN", "MAX"))
    parser.add_argument("--test-start", default="2026-11-13")
    parser.add_argument("--test-end", default="2026-11-23")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
