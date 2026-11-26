"""Compare after-cost cash when aFRR capacity is planned at day-ahead."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .activation_risk import REPEAT_FIELDS
from .day_ahead_horizon import CASH_LIMITED_CARRY, RESERVE_CARRY
from .dispatch import DELIVERY_SOC_COLUMNS
from .omie import atomic_write


def read_run(folder):
    report = json.loads((folder / "reserve_replay.json").read_text(encoding="utf-8"))
    cases = pd.read_csv(folder / "afrr_energy_rolling_cases.csv")
    cases = cases.loc[cases["date"].eq(cases["profile_date"])]
    cash = pd.read_csv(folder / "reserve_replay_daily.csv", usecols=["date", "simulated_capacity_eur"])
    rows = cases.merge(cash, on="date", validate="many_to_one")
    return report, rows[["date", "export_first", "fully_delivered", "missed_mwh", "rolling_profit_eur", "simulated_capacity_eur"]]


def compare(reference, candidate, benchmark=None):
    paired = reference.merge(candidate, on=["date", "export_first"], suffixes=("_reference", "_candidate"), validate="one_to_one")
    completed = paired.loc[paired["fully_delivered_reference"] & paired["fully_delivered_candidate"]]
    orders = completed.groupby("date")["export_first"].nunique()
    days = orders.index[orders.eq(2)]
    paired["matched"] = paired["date"].isin(days)
    if benchmark is not None:
        paired = paired.merge(benchmark[["date", "export_first", "hindsight_profit_eur", "hindsight_upper_eur"]],
                              on=["date", "export_first"], how="left", validate="one_to_one")
    checked = paired.loc[paired["matched"]]
    result = {"matched_days": sorted(days.tolist()), "reference_days": int(reference["date"].nunique()),
              "candidate_days": int(candidate["date"].nunique()), "paired_days": int(paired["date"].nunique()),
              "reference_failed_days": sorted(paired.loc[~paired["fully_delivered_reference"], "date"].unique()),
              "candidate_failed_days": sorted(paired.loc[~paired["fully_delivered_candidate"], "date"].unique()),
              "candidate_incomplete_cases": int((~paired["fully_delivered_candidate"]).sum()),
              "largest_candidate_shortfall_mwh": float(paired["missed_mwh_candidate"].max()) if len(paired) else None,
              "paired_cash_eur": {}, "net_change_eur": None, "capacity_change_eur": None, "worst_day_eur": {}}
    if checked.empty:
        return paired, result
    columns = ["rolling_profit_eur_reference", "rolling_profit_eur_candidate", "simulated_capacity_eur_reference", "simulated_capacity_eur_candidate"]
    totals = checked.groupby("export_first")[columns].sum()
    ranges = {name: [float(totals[name].min()), float(totals[name].max())] for name in columns}
    change = totals["rolling_profit_eur_candidate"] - totals["rolling_profit_eur_reference"]
    capacity = totals["simulated_capacity_eur_candidate"] - totals["simulated_capacity_eur_reference"]
    worst = checked[columns[:2]].min().to_dict()
    result.update(paired_cash_eur=ranges, net_change_eur=[float(change.min()), float(change.max())],
                  capacity_change_eur=[float(capacity.min()), float(capacity.max())], worst_day_eur=worst)
    if benchmark is not None:
        comparable = checked.loc[checked[["hindsight_profit_eur", "hindsight_upper_eur"]].notna().all(axis=1)]
        both_orders = comparable.groupby("date")["export_first"].nunique()
        checked = comparable.loc[comparable["date"].isin(both_orders.index[both_orders.eq(2)])]
    if benchmark is not None and not checked.empty:
        higher = checked[columns[:2]].max(axis=1)
        if (higher > checked["hindsight_upper_eur"] + .02).any():
            raise ValueError("The existing hindsight benchmark does not cover one of the matched reserve policies")
        values = checked.assign(feasible=np.maximum(higher, checked["hindsight_profit_eur"])).groupby("export_first").sum(numeric_only=True)
        result["hindsight_gap"] = {}
        result["hindsight_days"] = sorted(checked["date"].unique())
        for policy, name in zip(("reference", "candidate"), columns[:2], strict=True):
            if (values["feasible"] > 0).all() and (values["hindsight_upper_eur"] > 0).all():
                low = (1 - values[name] / values["feasible"]).min()
                high = (1 - values[name] / values["hindsight_upper_eur"]).max()
                result["hindsight_gap"][policy] = [float(low), float(high)]
    return paired, result


def verify_capacity_positions(paths, minutes):
    def schedule(root):
        data = pd.read_csv(root / "reserve_intervals.csv")
        rows = data.loc[data["duration_minutes"].eq(minutes)].set_index("delivery_utc").sort_index()
        fields = ["scheduled_mwh", *DELIVERY_SOC_COLUMNS, *REPEAT_FIELDS]
        return rows[[field for field in fields if field in rows]]

    reference, candidate = (schedule(path) for path in paths)
    if (not len(reference) or not reference.index.equals(candidate.index) or not reference.columns.equals(candidate.columns)
            or not np.allclose(reference.to_numpy(), candidate.to_numpy(), rtol=0, atol=1e-6)):
        raise ValueError("Both capacity forecast policies must use the same confirmed energy position, charge and call limits")


def award_forecast(candidate, offers, minutes):
    rows = pd.read_csv(offers / "reserve_intervals.csv")
    fields = ["expected_reserve_up_mw", "expected_reserve_down_mw", "expected_capacity_eur"]
    submitted = ["reserve_up_mw", "reserve_down_mw"]
    daily = rows.loc[rows["duration_minutes"].eq(minutes)].groupby("date")[fields + submitted].sum()
    replay = pd.read_csv(candidate / "reserve_replay_daily.csv").set_index("date")
    values = daily.loc[replay.index]
    if not np.allclose(values[submitted].sum(axis=1), replay["offered_mw_intervals"], rtol=0, atol=1e-7):
        raise ValueError("Use the offer ledger that produced the replayed capacity award forecasts")
    expected = float(values[fields[:2]].to_numpy().sum())
    awarded = float(replay["awarded_mw_intervals"].sum())
    offered = float(replay["offered_mw_intervals"].sum())
    return {"days": len(replay), "predicted_award_fraction": expected / offered if offered else None,
            "replayed_award_fraction": awarded / offered if offered else None,
            "predicted_capacity_eur": float(values["expected_capacity_eur"].sum()),
            "replayed_capacity_eur": float(replay["simulated_capacity_eur"].sum())}


def same_replay_conditions(reference, candidate):
    return (all(reference[key] == candidate[key] for key in ("activation_minutes", "recovery_quarters"))
            and reference["activation_replay"]["profile_source"] == candidate["activation_replay"]["profile_source"]
            and reference["energy_offer_sensitivity"]["limits"] == candidate["energy_offer_sensitivity"]["limits"]
            and reference["curve_award_replay"].get("award_rounding") == candidate["curve_award_replay"].get("award_rounding")
            and all(reference.get("continuous_replay", {}).get(key) == candidate.get("continuous_replay", {}).get(key)
                    for key in ("archive_sha256", "forecast_study_inputs_sha256")))


def activation_stress(reference, candidate):
    rows = [pd.read_csv(folder / "afrr_energy_rolling_cases.csv",
                        usecols=["date", "profile_date", "export_first", "fully_delivered"]) for folder in (reference, candidate)]
    paired = rows[0].merge(rows[1], on=["date", "profile_date", "export_first"], suffixes=("_reference", "_candidate"),
                           validate="one_to_one")
    return {"cases": len(paired), "reference_failures": int((~paired["fully_delivered_reference"]).sum()),
            "candidate_failures": int((~paired["fully_delivered_candidate"]).sum())}


def run(args):
    reference, before = read_run(args.reference)
    candidate, after = read_run(args.candidate)
    horizon = json.loads((args.replay / "overnight_replay.json").read_text(encoding="utf-8"))
    if not same_replay_conditions(reference, candidate):
        raise ValueError("Both reserve plans must use matching activation, offer limits and market data")
    endpoints = pd.read_csv(args.replay / "daily.csv")
    offers = args.compare_capacity_forecast or args.compare_call_guard
    if offers:
        verify_capacity_positions(offers, candidate["activation_minutes"])
        controls = reference.get("repeat_call_guard", {})
        updated = candidate.get("repeat_call_guard", {})
        if args.compare_call_guard:
            if (not controls or controls.get("combine_full_call") or updated != {**controls, "combine_full_call": True}
                    or any(reference.get(key) != candidate.get(key)
                           for key in ("capacity_payment_model", "capacity_gate_forecast", "capacity_book_scenarios"))):
                raise ValueError("The call guard experiment needs the same bidding model and a combined full-call candidate")
        elif ("capacity_gate_forecast" not in candidate or "capacity_book_scenarios" in reference
              or ("capacity_gate_forecast" in reference and "capacity_book_scenarios" not in candidate)
              or controls != updated):
            raise ValueError("Provide comparable capacity bidding policies with the same repeated-call rules")
        benchmark = None
        if args.common_hindsight:
            audit = json.loads((args.common_hindsight / "reserve_replay.json").read_text(encoding="utf-8"))
            joint = audit["joint_hindsight"]
            if (not joint.get("common_capacity_quote_forecasts") or not joint.get("repeat_call_protection")
                    or controls != audit.get("repeat_call_guard")
                    or not same_replay_conditions(audit, candidate)):
                raise ValueError("Supply a common quote benchmark using matching replay and repeated-call rules")
            benchmark = pd.read_csv(args.common_hindsight / "joint_hindsight.csv")
    else:
        positions = endpoints.pivot(index="date", columns="strategy", values=["opening_soc_mwh", "target_soc_mwh"])
        if not np.allclose(positions.xs(CASH_LIMITED_CARRY, axis=1, level="strategy"),
                           positions.xs(RESERVE_CARRY, axis=1, level="strategy"), atol=1e-6, rtol=0):
            raise ValueError("Day-ahead reserve planning must use the same charge endpoints as the reference")
        benchmark = pd.read_csv(args.reference / "joint_hindsight.csv")
    paired, report = compare(before, after, benchmark)
    test_period = endpoints["date"].sort_values()
    report.update(reserve_model=horizon["reserve_day_ahead_plan"], continuous=horizon["continuous"],
                  first=test_period.iloc[0], last=test_period.iloc[-1])
    if offers:
        report.update(capacity_gate_forecast=candidate["capacity_gate_forecast"],
                      capacity_payment_model=candidate["capacity_payment_model"],
                      first=report["reserve_model"]["forecast_start"], last=report["reserve_model"]["forecast_end"])
    if candidate["curve_award_replay"].get("award_rounding"):
        report["award_rounding"] = candidate["curve_award_replay"]["award_rounding"]
    if "capacity_book_scenarios" in candidate:
        report["capacity_book_scenarios"] = candidate["capacity_book_scenarios"]
        report["reference_capacity_payment_model"] = reference.get("capacity_payment_model", "Day-ahead median price")
        if offers:
            report["award_forecast"] = award_forecast(args.candidate, offers[1], candidate["activation_minutes"])
    if args.compare_call_guard:
        report["combined_call_comparison"] = True
        report["activation_stress"] = activation_stress(args.reference, args.candidate)
    atomic_write(args.output / "reserve_planning_cases.csv", paired.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "reserve_planning.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--compare-capacity-forecast", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "UPDATED_OFFERS"),
                             help="Compare the reserve gate forecast with the original on the same confirmed energy position")
    experiments.add_argument("--compare-call-guard", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "GUARDED_OFFERS"),
                             help="Compare the combined call guard on the same confirmed energy position and bidding model")
    parser.add_argument("--common-hindsight", type=Path, help="Use a shared capacity quote benchmark for both strategies")
    args = parser.parse_args()
    if args.common_hindsight and not (args.compare_capacity_forecast or args.compare_call_guard):
        parser.error("A shared quote benchmark needs a matched bidding or call guard comparison")
    run(args)


if __name__ == "__main__":
    main()
