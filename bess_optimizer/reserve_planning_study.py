"""Compare after-cost cash when aFRR capacity is planned at day-ahead."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .activation_risk import REPEAT_FIELDS
from .continuous_forecast_study import digest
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


def verify_capacity_positions(paths, minutes, *, tighter_quantile=False):
    def schedule(root):
        data = pd.read_csv(root / "reserve_intervals.csv")
        required = {"delivery_utc", "duration_minutes", "scheduled_mwh"}
        if tighter_quantile:
            required.update(REPEAT_FIELDS)
        if required.difference(data.columns):
            raise ValueError("Both offer ledgers must include the confirmed energy position and applicable call fractions")
        rows = data.loc[data["duration_minutes"].eq(minutes)].set_index("delivery_utc").sort_index()
        fields = ["scheduled_mwh", *DELIVERY_SOC_COLUMNS, *REPEAT_FIELDS]
        return rows[[field for field in fields if field in rows]]

    reference, candidate = (schedule(path) for path in paths)
    if not len(reference) or not reference.index.is_unique or not reference.index.equals(candidate.index):
        raise ValueError("Both policies must use the same delivery intervals")
    if tighter_quantile:
        fields = list(REPEAT_FIELDS)
        fractions = np.asarray([reference[fields].to_numpy(), candidate[fields].to_numpy()])
        if (not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1))
                or np.any(fractions[1] < fractions[0] - 1e-9)):
            raise ValueError("A higher repeat-call quantile must preserve or increase prior call fractions")
        reference, candidate = (positions.drop(columns=fields) for positions in (reference, candidate))
    if (not reference.columns.equals(candidate.columns)
            or not np.allclose(reference.to_numpy(), candidate.to_numpy(), rtol=0, atol=1e-6)):
        raise ValueError("Both policies must use the same confirmed energy position and charge, with other call limits held constant")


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
    return {"cases": len(paired), "reference_only_cases": len(rows[0]) - len(paired),
            "candidate_only_cases": len(rows[1]) - len(paired),
            "reference_failures": int((~paired["fully_delivered_reference"]).sum()),
            "candidate_failures": int((~paired["fully_delivered_candidate"]).sum())}


def run(args):
    reference, before = read_run(args.reference)
    candidate, after = read_run(args.candidate)
    horizon = json.loads((args.replay / "overnight_replay.json").read_text(encoding="utf-8"))
    if not same_replay_conditions(reference, candidate):
        raise ValueError("Both reserve plans must use matching activation, offer limits and market data")
    endpoints = pd.read_csv(args.replay / "daily.csv")
    guard_comparison = args.compare_call_guard or args.compare_efficiency or args.compare_repeat_quantile
    offers = args.compare_capacity_forecast or guard_comparison or args.compare_capacity_quotes or args.compare_solve_budget
    if offers:
        verify_capacity_positions(offers, candidate["activation_minutes"], tighter_quantile=bool(args.compare_repeat_quantile))
        controls = reference.get("repeat_call_guard", {})
        updated = candidate.get("repeat_call_guard", {})
        if guard_comparison:
            if args.compare_repeat_quantile:
                changed_guard, value = "quantile", updated.get("quantile", 0.)
                changed = 0 < controls.get("quantile", 0.) < value <= 1
            else:
                changed_guard = "mode_specific_efficiency" if args.compare_efficiency else "combine_full_call"
                value, changed = True, not controls.get(changed_guard)
            if (not controls or not changed or updated != {**controls, changed_guard: value}
                    or any(reference.get(key) != candidate.get(key)
                           for key in ("capacity_payment_model", "capacity_gate_forecast", "capacity_book_scenarios"))):
                raise ValueError("A guard experiment needs matching bidding models and only the tested guard change")
        elif args.compare_capacity_quotes:
            original_books = reference.get("capacity_book_scenarios", {}).copy()
            proposed_books = candidate.get("capacity_book_scenarios", {}).copy()
            if (not original_books.pop("bid_quantiles", None) or not proposed_books.pop("quote_search", None)
                    or controls != updated or original_books != proposed_books
                    or any(reference.get(key) != candidate.get(key) for key in ("capacity_payment_model", "capacity_gate_forecast"))):
                raise ValueError("Changing capacity quotes needs matching auction books, forecasts and activation protection")
        elif args.compare_solve_budget:
            screens = [json.loads((path / "reserve_screen.json").read_text(encoding="utf-8")) for path in offers]
            budgets = [screen.get("solve_budget") for screen in screens]
            budget_seconds = [info["seconds_per_solve"] if info else None for info in budgets]
            settings = ("solver", "max_up_mw", "max_down_mw", "allow_mode_switch", "terminal_margin_mwh", "train_end", "calibration_end")
            if (budget_seconds[1] is None or budget_seconds[0] == budget_seconds[1] or controls != updated
                    or any(screens[0][key] != screens[1][key] for key in settings)
                    or any(reference.get(key) != candidate.get(key)
                           for key in ("capacity_payment_model", "capacity_gate_forecast", "capacity_book_scenarios"))):
                raise ValueError("A solve budget comparison needs different budgets and matching bid rules and forecasts")
        elif ("capacity_gate_forecast" not in candidate or "capacity_book_scenarios" in reference
              or ("capacity_gate_forecast" in reference and "capacity_book_scenarios" not in candidate)
              or controls != updated):
            raise ValueError("Provide comparable capacity bidding policies with the same repeated-call rules")
        benchmark = None
        if args.common_hindsight:
            audit = json.loads((args.common_hindsight / "reserve_replay.json").read_text(encoding="utf-8"))
            joint = audit["joint_hindsight"]
            benchmark_guard = updated if args.compare_efficiency else controls
            if (not joint.get("common_capacity_quote_forecasts") or not joint.get("repeat_call_protection")
                    or benchmark_guard != audit.get("repeat_call_guard")
                    or not same_replay_conditions(audit, candidate)):
                raise ValueError("Supply a common quote benchmark using matching replay and repeated-call rules")
            if args.compare_capacity_quotes or args.compare_solve_budget:
                expected = {digest(path / "reserve_intervals.csv") for path in offers}
                if not expected.issubset(joint.get("common_capacity_offer_sha256", [])):
                    raise ValueError("The shared benchmark needs quotes from both submitted offer ledgers")
            benchmark = pd.read_csv(args.common_hindsight / "joint_hindsight.csv")
    else:
        positions = endpoints.pivot(index="date", columns="strategy", values=["opening_soc_mwh", "target_soc_mwh"])
        if not np.allclose(positions.xs(CASH_LIMITED_CARRY, axis=1, level="strategy"),
                           positions.xs(RESERVE_CARRY, axis=1, level="strategy"), atol=1e-6, rtol=0):
            raise ValueError("Day-ahead reserve planning must use the same charge endpoints as the reference")
        benchmark = pd.read_csv(args.reference / "joint_hindsight.csv")
    paired, report = compare(before, after, benchmark)
    test_period = endpoints["date"].sort_values()
    report.update(reserve_model=horizon["reserve_day_ahead_plan"], continuous="continuous_replay" in candidate,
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
    if guard_comparison:
        if args.compare_repeat_quantile:
            report["repeat_quantile_comparison"] = {"reference": controls["quantile"], "candidate": updated["quantile"]}
        else:
            report["mode_efficiency_comparison" if args.compare_efficiency else "combined_call_comparison"] = True
    if args.compare_capacity_quotes:
        report["capacity_quote_comparison"] = True
    if args.compare_solve_budget:
        daily = pd.read_csv(offers[1] / "reserve_daily.csv")
        audit = daily.loc[daily["duration_minutes"].eq(candidate["activation_minutes"])]
        report["solve_budget_comparison"] = {"reference_seconds": budget_seconds[0], "candidate_seconds": budget_seconds[1],
                                            "outcomes": audit["solver_status"].value_counts().to_dict(),
                                            "longest_planning_seconds": float(audit["planning_seconds"].max())}
    if guard_comparison or args.compare_capacity_quotes or args.compare_solve_budget:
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
    experiments.add_argument("--compare-efficiency", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "UPDATED_OFFERS"),
                             help="Compare mode-specific efficiency with a common activation profile and bidding model")
    experiments.add_argument("--compare-repeat-quantile", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "UPDATED_OFFERS"),
                             help="Compare a higher repeated-call quantile with all other inputs held constant")
    experiments.add_argument("--compare-capacity-quotes", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "UPDATED_OFFERS"),
                             help="Compare a search of historical book prices with the fixed forecast quantiles")
    experiments.add_argument("--compare-solve-budget", nargs=2, type=Path, metavar=("ORIGINAL_OFFERS", "TIMED_OFFERS"),
                             help="Measure what profit and delivery the reserve bidding solver retains with a time budget")
    parser.add_argument("--common-hindsight", type=Path, help="Use a shared capacity quote benchmark for both strategies")
    args = parser.parse_args()
    if args.common_hindsight and not (args.compare_capacity_forecast or args.compare_call_guard or args.compare_efficiency
                                     or args.compare_repeat_quantile or args.compare_capacity_quotes or args.compare_solve_budget):
        parser.error("A shared quote benchmark needs a matched bidding or call guard comparison")
    run(args)


if __name__ == "__main__":
    main()
