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
    if benchmark is not None and checked["hindsight_upper_eur"].notna().all():
        higher = checked[columns[:2]].max(axis=1)
        if (higher > checked["hindsight_upper_eur"] + .02).any():
            raise ValueError("The existing hindsight benchmark does not cover one of the matched reserve policies")
        values = checked.assign(feasible=np.maximum(higher, checked["hindsight_profit_eur"])).groupby("export_first").sum(numeric_only=True)
        result["hindsight_gap"] = {}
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


def run(args):
    reference, before = read_run(args.reference)
    candidate, after = read_run(args.candidate)
    horizon = json.loads((args.replay / "overnight_replay.json").read_text(encoding="utf-8"))
    if (any(reference[key] != candidate[key] for key in ("activation_minutes", "recovery_quarters"))
            or reference["activation_replay"]["profile_source"] != candidate["activation_replay"]["profile_source"]
            or reference["energy_offer_sensitivity"]["limits"] != candidate["energy_offer_sensitivity"]["limits"]
            or reference["curve_award_replay"].get("award_rounding") != candidate["curve_award_replay"].get("award_rounding")
            or any(reference.get("continuous_replay", {}).get(key) != candidate.get("continuous_replay", {}).get(key)
                   for key in ("archive_sha256", "forecast_study_inputs_sha256"))):
        raise ValueError("Both reserve plans must use matching activation, offer limits and market data")
    endpoints = pd.read_csv(args.replay / "daily.csv")
    if args.compare_capacity_forecast:
        verify_capacity_positions(args.compare_capacity_forecast, candidate["activation_minutes"])
        if ("capacity_gate_forecast" in reference or "capacity_gate_forecast" not in candidate
                or reference.get("repeat_call_guard") != candidate.get("repeat_call_guard")):
            raise ValueError("Provide the original and updated capacity forecasts with the same repeated-call rules")
        benchmark = None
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
    if args.compare_capacity_forecast:
        report.update(capacity_gate_forecast=candidate["capacity_gate_forecast"],
                      capacity_payment_model=candidate["capacity_payment_model"],
                      first=report["reserve_model"]["forecast_start"], last=report["reserve_model"]["forecast_end"])
    if candidate["curve_award_replay"].get("award_rounding"):
        report["award_rounding"] = candidate["curve_award_replay"]["award_rounding"]
    atomic_write(args.output / "reserve_planning_cases.csv", paired.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "reserve_planning.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--compare-capacity-forecast", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "UPDATED_OFFERS"),
                        help="Compare the reserve gate forecast with the original on the same confirmed energy position")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
