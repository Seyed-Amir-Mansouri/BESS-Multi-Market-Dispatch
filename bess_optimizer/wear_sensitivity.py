"""Compare old schedules and new bids at identical power-dependent wear rates."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import STACK_LABELS
from .day_ahead_study import summarize
from .dispatch import TradingCosts
from .market import Market
from .omie import atomic_write
from .rolling_continuous import RECENT
from .settlement import high_power_export, wear_charges


REFERENCE = "Original schedule at original wear rates"
REPRICED = "Original schedule at higher wear rates"
REOPTIMIZED = "Reoptimized at higher wear rates"


def load_schedule(path):
    report = json.loads((path / "overnight_replay.json").read_text(encoding="utf-8"))
    metadata = json.loads((path / "carry" / "run.json").read_text(encoding="utf-8"))
    data = pd.read_csv(path / "carry" / "dispatch.csv")
    strategy = RECENT if report["continuous"] else STACK_LABELS[-1]
    data = data.loc[data["strategy"].eq(strategy)].reset_index(drop=True)
    dates = pd.date_range(report["test_start"], report["test_end"])
    expected = pd.DatetimeIndex([time for day in dates for time in Market.DAY_AHEAD.periods(day.date())])
    timeline = pd.DatetimeIndex(pd.to_datetime(data["delivery_utc"], utc=True, format="mixed"))
    if len(dates) != report["days"] or not expected.equals(timeline):
        raise ValueError("Both comparisons require complete metered delivery ledgers")
    if not np.isclose(data["net_eur"].sum(), report["summary"][report["carry_policy"]]["profit_eur"], atol=.02, rtol=0):
        raise ValueError("The recorded dispatch must reconcile to the replay profit")
    return report, metadata, data


def compare(reference, candidate):
    base, baseline, old = reference
    tested, variant, new = candidate
    keys = ("test_start", "test_end", "continuous", "carry_policy", "starting_and_final_soc_mwh", "overnight_margin_fraction",
            "cash_risk_budget_eur")
    settings = ("train_end", "calibration_end", "scenarios", "forecast_mode", "battery", "auction_stack", "rolling_continuous",
                "market_input_sha256")
    if (any(base.get(key) != tested.get(key) for key in keys) or any(baseline.get(key) != variant.get(key) for key in settings)
            or not baseline.get("market_input_sha256")
            or not old[["delivery_utc", "duration_minutes", "price_eur_mwh"]].equals(new[["delivery_utc", "duration_minutes", "price_eur_mwh"]])):
        raise ValueError("Use matched asset settings, market inputs, costs and test dates")
    old_cost, stress = TradingCosts(**baseline["costs"]), TradingCosts(**variant["costs"])
    if (old_cost.high_power_wear_eur_mwh or not stress.high_power_wear_eur_mwh
            or replace(stress, high_power_wear_mw=old_cost.high_power_wear_mw, high_power_wear_eur_mwh=0.) != old_cost):
        raise ValueError("Only the high-power wear band can differ between these runs")
    hours = old["duration_minutes"].to_numpy() / 60
    output = []
    for label, rows, source_cost in ((REFERENCE, old, old_cost), (REPRICED, old, old_cost), (REOPTIMIZED, new, stress)):
        discharge = rows["exported_mwh"].to_numpy()
        recorded = rows["wear_eur"].to_numpy()
        if not np.allclose(recorded, wear_charges(discharge, hours, source_cost), atol=1e-6, rtol=0):
            raise ValueError("The reported wear does not match metered power and configured rates")
        high_power = high_power_export(discharge, hours, stress)
        surcharge = stress.high_power_wear_eur_mwh * high_power
        net = rows["net_eur"] - surcharge if label == REPRICED else rows["net_eur"]
        output.append(pd.DataFrame({"date": rows["date"], "strategy": label, "net_eur": net, "wear_mwh_above_threshold": high_power,
                                    "wear_eur": recorded + surcharge if label == REPRICED else recorded,
                                    "exported_mwh": discharge}))
    columns = ["net_eur", "wear_eur", "wear_mwh_above_threshold", "exported_mwh"]
    daily = pd.concat(output).groupby(["date", "strategy"], as_index=False)[columns].sum()
    summary = summarize(daily.assign(window="evaluation"), control=REPRICED)["evaluation"]
    for label, rows in daily.groupby("strategy"):
        summary[label].update({name: float(rows[name].sum()) for name in columns[1:]})
    return daily, {"first": base["test_start"], "last": base["test_end"], "days": base["days"], "continuous": base["continuous"],
                   "threshold_mw": stress.high_power_wear_mw, "surcharge_eur_mwh": stress.high_power_wear_eur_mwh,
                   "summary": summary, "market_input_sha256": baseline["market_input_sha256"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if len({p.resolve() for p in (args.reference, args.candidate, args.output)}) != 3:
        parser.error("Choose three separate directories")
    daily, report = compare(load_schedule(args.reference), load_schedule(args.candidate))
    report.update(reference=args.reference.name, candidate=args.candidate.name)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "wear_sensitivity.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
