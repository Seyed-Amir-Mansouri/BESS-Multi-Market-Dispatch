"""Compare incremental aFRR cash on matched overnight charge replay cases."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .omie import atomic_write


def read_results(path):
    report = json.loads((path / "reserve_replay.json").read_text(encoding="utf-8"))
    cases = pd.read_csv(path / "soc_feedback_cases.csv")
    control = pd.read_csv(path / "reserve_replay_daily.csv", usecols=["date", "control_energy_eur"])
    cases = cases.merge(control, on="date", validate="many_to_one")
    cases["reserve_margin_eur"] = cases["feedback_eur"] - cases["control_energy_eur"]
    return report, cases[["date", "profile_date", "export_first", "fully_delivered", "missed_mwh", "terminal_error_mwh",
                           "reserve_margin_eur"]]


def compare(reset, carry):
    keys = ["date", "profile_date", "export_first"]
    pairs = reset.merge(carry, on=keys, suffixes=("_reset", "_carry"), validate="one_to_one")
    both = pairs["fully_delivered_reset"] & pairs["fully_delivered_carry"]
    matched_orders = pairs.loc[both].groupby("date")["export_first"].nunique()
    paired_days = matched_orders.index[matched_orders.eq(2)]
    pairs["eligible_for_cash_comparison"] = both & pairs["date"].isin(paired_days)
    totals = pairs.loc[pairs["eligible_for_cash_comparison"]].groupby("export_first")[
        ["reserve_margin_eur_reset", "reserve_margin_eur_carry"]
    ].sum()
    totals["carry_delta_eur"] = totals["reserve_margin_eur_carry"] - totals["reserve_margin_eur_reset"]
    ranges = {key: [float(values.min()), float(values.max())] for key, values in totals.items()} if len(totals) else {}
    return pairs, {"common_days": int(pairs["date"].nunique()), "cash_comparison_days": int(len(paired_days)),
                   "common_cases": int(len(pairs)), "reset_failed_cases": int((~pairs["fully_delivered_reset"]).sum()),
                   "carry_failed_cases": int((~pairs["fully_delivered_carry"]).sum()), "cash_ranges_eur": ranges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reset", "carry", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--control-name", default="Daily reset", help="Display name for the reference reserve policy")
    args = parser.parse_args()
    if len({path.resolve() for path in (args.reset, args.carry, args.output)}) != 3:
        parser.error("Use separate reset, carry, and comparison directories")
    settings, reset = read_results(args.reset)
    tested, carry = read_results(args.carry)
    keys = ("activation_minutes", "recovery_quarters")
    trade_keys = ("archive_sha256", "volume_share", "quote_buffer_eur_mwh", "slippage_eur_mwh", "fee_eur_mwh",
                  "quote_policy", "forecast_study_inputs_sha256")
    if (any(settings[key] != tested[key] for key in keys)
            or any(settings.get("continuous_replay", {}).get(key) != tested.get("continuous_replay", {}).get(key)
                   for key in trade_keys)
            or settings["activation_replay"]["profile_source"] != tested["activation_replay"]["profile_source"]):
        raise ValueError("Compare cases with identical activation, recovery and execution assumptions")
    pairs, results = compare(reset, carry)
    result = {**results, "first": pairs["date"].min() if len(pairs) else None,
              "last": pairs["date"].max() if len(pairs) else None,
              "activation_minutes": settings["activation_minutes"],
              "profile_source": settings["activation_replay"]["profile_source"],
              "control_name": args.control_name}
    atomic_write(args.output / "overnight_reserve_cases.csv", pairs.to_csv(index=False).encode())
    atomic_write(args.output / "overnight_reserve.json", json.dumps(result, indent=2, allow_nan=False).encode())
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
