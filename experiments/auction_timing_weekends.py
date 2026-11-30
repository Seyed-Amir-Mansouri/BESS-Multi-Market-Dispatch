"""Test a calendar rule for choosing between matched day-ahead schedules."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import ADAPTIVE, DESIGN_END, PRIMARY_DATES, experiment_fingerprint, profit_targets, report_metrics


ANALOG = "timing_analog"
WEEKENDS = "timing_analog_weekends"
CHARGE_COLUMNS = ["opening_soc_mwh", "closing_soc_mwh"]


def weekend_schedule(daily):
    adaptive = daily.loc[daily["policy"].eq(ADAPTIVE)].set_index("date").sort_index()
    analog = daily.loc[daily["policy"].eq(ANALOG)].set_index("date").sort_index()
    if adaptive.empty or not adaptive.index.is_unique or not analog.index.equals(adaptive.index):
        raise ValueError("Both policies must cover the same complete delivery dates")
    np.testing.assert_allclose(adaptive[CHARGE_COLUMNS], analog[CHARGE_COLUMNS], atol=1e-6, rtol=0.)
    selected = pd.DatetimeIndex(pd.to_datetime(adaptive.index)).day_of_week >= 5
    result = pd.concat([adaptive.loc[~selected], analog.loc[selected]]).sort_index()
    return result.assign(policy=WEEKENDS).reset_index()


def evaluate(daily, bounds):
    policies = daily.loc[daily["policy"].isin(("current", ADAPTIVE, ANALOG))]
    ranked = pd.concat([policies, weekend_schedule(policies)], ignore_index=True)
    return ranked, report_metrics(ranked, bounds)


def local_fingerprint():
    normalized = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(normalized + experiment_fingerprint().encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--freeze", action="store_true", help="Freeze the weekend rule using development data")
    args = parser.parse_args()
    replay = read_json(args.replay / "timing_carry_comparison.json")
    daily = pd.read_csv(args.replay / "daily.csv")
    first, last = replay["dates"]
    if replay["submission_audit"] != "partial_fill_extrema":
        raise ValueError("The calendar rule needs independently audited executions")
    result, metrics = evaluate(daily, replay.get("perfect_foresight_eur"))
    if args.freeze:
        if last != DESIGN_END:
            raise ValueError("Freeze the rule on the development window")
        row = metrics[WEEKENDS]
        if row["positive_months_vs_adaptive"] < 2 or row["worst_days_change_vs_adaptive_eur"] < 0.:
            raise ValueError("The rule needs consistent development gains and downside performance")
        write_json(args.selection, {"policy": WEEKENDS, "development_dates": replay["dates"], "code_sha256": local_fingerprint(),
                                    "development_daily_sha256": fingerprint(args.replay / "daily.csv"),
                                    "development_gain_eur": row["gain_vs_adaptive_eur"],
                                    "development_worst_days_change_eur": row["worst_days_change_vs_adaptive_eur"]})
        return
    selection = read_json(args.selection)
    if (args.output is None or selection["code_sha256"] != local_fingerprint() or selection["policy"] != WEEKENDS
            or first <= selection["development_dates"][-1] or replay["experimental_code_sha256"] != experiment_fingerprint()):
        raise ValueError("Use a later replay from the same frozen policy and an output directory")
    targets = {WEEKENDS: profit_targets(metrics[WEEKENDS])} if (first, last) == PRIMARY_DATES else {}
    write_json(args.output / "timing_carry_comparison.json", {**replay, "calendar_rule": selection, "results": metrics, "targets": targets})
    atomic_write(args.output / "daily.csv", result.to_csv(index=False).encode())
    print(f"Calendar rule gain vs adaptive: {metrics[WEEKENDS]['gain_vs_adaptive_eur']:+.2f} EUR")


if __name__ == "__main__":
    main()
