"""Compare the saved one-day policy and rolling two-day policy on shared hindsight."""

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from experiments.annual_market_availability import BASELINE as OLD_BASELINE, ROOT as OLD_RESULTS
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.two_day_results import BASELINE, BLOCKS, INPUTS, ROOT, study_inputs


def matched_sources():
    old = json.loads((OLD_BASELINE / "run.json").read_text())
    new = json.loads((BASELINE / "run.json").read_text())
    for key in ("test_start", "test_end", "train_end", "calibration_end", "battery", "costs", "auction_assumptions",
                "forecast_mode", "scenarios", "risk_weight", "day_ahead_final_import_fee_eur_mwh"):
        if old.get(key) != new.get(key):
            raise ValueError(f"One-day and two-day settings differ: {key}")
    old_da = pd.read_csv(OLD_BASELINE / "dispatch.csv").query("strategy == 'Median forecast'").reset_index(drop=True)
    new_da = pd.read_csv(BASELINE / "dispatch.csv").query("strategy == 'Median forecast'").reset_index(drop=True)
    if not old_da.delivery_utc.equals(new_da.delivery_utc):
        raise ValueError("Both policies must cover the same delivery intervals")
    for field in ("price_eur_mwh", "q10", "q50", "q90"):
        if not np.allclose(old_da[field], new_da[field], atol=1e-8, rtol=0):
            raise ValueError("Both policies must use the same first-day prices and forecasts")
    asset = Battery(**old["battery"])
    if not np.allclose(old_da.groupby("date").soc_mwh.last(), asset.target_soc_mwh, atol=1e-6, rtol=0):
        raise ValueError("The saved one-day strategy must reset charge at each daily close")
    assembly = json.loads((INPUTS / "manifest.json").read_text())
    for market, digest in old["day_ahead_market_inputs_sha256"].items():
        if (assembly[market]["original_sha256"] != digest
                or assembly[market]["sha256"] != new["day_ahead_market_inputs_sha256"][market]):
            raise ValueError("The two-day archives must extend the same recorded one-day inputs")
    old_daily = pd.read_csv(OLD_RESULTS / "annual_daily.csv")
    current = pd.concat([pd.read_csv(ROOT / block / "daily.csv") for block in BLOCKS], ignore_index=True)
    current = current.loc[current["mode"].eq("all_markets")]
    keys = ["date", "export_first"]
    if (old_daily.duplicated(keys).any() or len(old_daily) != 730 or not old_daily.fully_delivered.all()
            or set(map(tuple, old_daily[keys].to_numpy())) != set(map(tuple, current[keys].to_numpy()))):
        raise ValueError("The saved one-day replay must cover both activation orders on all 365 dates")
    paired = old_daily.merge(current, on=keys, suffixes=("_old", "_new"), validate="one_to_one")
    for field in ("continuous_available", "afrr_available", "afrr_availability"):
        if not paired[f"{field}_old"].equals(paired[f"{field}_new"]):
            raise ValueError("Both policies must use identical daily market availability")
    old_inputs = json.loads((OLD_RESULTS / "inputs.json").read_text())
    inputs = json.loads((ROOT / "input_manifest.json").read_text())
    if old_inputs["baseline_sha256"] != fingerprint(OLD_BASELINE / "dispatch.csv"):
        raise ValueError("The saved one-day baseline changed")
    for key, path in (("trade_archive_sha256", OLD_RESULTS / "continuous.zip"),
                      ("activation_sha256", Path("runs/_verification/share_readiness_longest_joint/activation_inputs.csv"))):
        if old_inputs[key] != inputs[str(path)]:
            raise ValueError("The compared policies must share trade and activation archives")
    curves = {Path(path).stem[-10:]: digest for path, digest in inputs.items() if Path(path).name.startswith("afrr_curves_")}
    if curves != old_inputs["capacity_curve_sha256"]:
        raise ValueError("The compared policies must share public capacity curves")
    for block in BLOCKS:
        prior = json.loads((OLD_RESULTS / block / "run.json").read_text())
        for key in ("battery", "costs", "auction_assumptions", "train_end", "calibration_end"):
            if prior[key] != new[key]:
                raise ValueError(f"The saved one-day {block} replay used different {key}")
        if prior["market_inputs_sha256"] != old["day_ahead_market_inputs_sha256"]:
            raise ValueError("The saved one-day market replay used different input archives")
        if prior["capacity_forecast_sha256"] != inputs[str(OLD_RESULTS / "capacity_forecast/intervals.csv")]:
            raise ValueError("The compared policies must share the aFRR forecasts")
    manifest = {"one_day_baseline": fingerprint(OLD_BASELINE / "dispatch.csv"),
                "two_day_baseline": fingerprint(BASELINE / "dispatch.csv"),
                "one_day_market_results": fingerprint(OLD_RESULTS / "annual_daily.csv"),
                "two_day_market_results": {block: fingerprint(ROOT / block / "daily.csv") for block in BLOCKS},
                "policy_code": {name: fingerprint(Path("bess_optimizer") / name) for name in (
                    "auction_stack.py", "ida1.py", "rolling_continuous.py", "dispatch.py")}}
    return new, old_da, old_daily, manifest


def replay(args):
    settings, baseline, prior, manifest = matched_sources()
    output = ROOT / "one_day"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{args.block}.csv"
    contract = output / f"{args.block}.json"
    if contract.is_file() and json.loads(contract.read_text()) != manifest:
        raise ValueError("A saved comparison checkpoint used different inputs or policy code")
    if not contract.is_file():
        write_json(contract, manifest)
    records = pd.read_csv(path).to_dict("records") if path.is_file() else []
    done = {row["date"] for row in records}
    options = SimpleNamespace(baseline=BASELINE, start=args.start, end=args.end, seconds=8.)
    _, _, _, imbalance, _, asset, _, study, _, _, _, _ = study_inputs(options)
    baseline["delivery_utc"] = pd.to_datetime(baseline.delivery_utc, utc=True, format="mixed")
    baseline["date"] = pd.to_datetime(baseline.date)
    baseline = baseline.loc[baseline.date.between(args.start, args.end)].join(imbalance, on="delivery_utc", validate="one_to_one")
    saved = prior.loc[~prior.export_first].set_index("date")
    if not saved.index.is_unique:
        raise ValueError("The one-day comparison needs one saved case per date")
    for day, rows in baseline.groupby("date", sort=True):
        date = str(day.date())
        if date in done:
            continue
        old_case = saved.loc[date]
        if not old_case.continuous_available and not old_case.afrr_available:
            net = float(old_case.strategy_eur)
            source = "Verified saved auction-only day"
        else:
            rows = rows.reset_index(drop=True)
            timeline = pd.DatetimeIndex(rows.delivery_utc)
            recovery = len(timeline) - RECOVERY_QUARTERS if old_case.afrr_available else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            result = study.replay(day, rows, asset, recovery_start=recovery)
            verify_cash(result)
            if (abs(result.soc_mwh.iat[-1] - asset.target_soc_mwh) > 1e-6
                    or result.soc_mwh.min() < -1e-6 or result.soc_mwh.max() > asset.usable_mwh + 1e-6):
                raise RuntimeError(f"{date}: one-day auction replay failed its charge check")
            net = float(result.net_eur.sum())
            source = "Matched one-day auction replay"
        records.append({"date": date, "one_day_auctions_eur": net, "opening_soc_mwh": asset.initial_soc_mwh,
                        "closing_soc_mwh": asset.target_soc_mwh, "source": source})
        if len(records) % 7 == 0:
            write_checkpoint(path, records)
    write_checkpoint(path, records)
    print(f"One-day comparison saved: {args.block}, {len(records)} dates", flush=True)


def write_checkpoint(path, records):
    content = pd.DataFrame(records).to_csv(index=False).encode()
    for attempt in range(6):
        try:
            atomic_write(path, content)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.1 * 2 ** attempt)


def percentage_range(low, high):
    return f"{low:.1f}" if round(low, 1) == round(high, 1) else f"{low:.1f}-{high:.1f}"


def summarize():
    settings, old_da, old_all, manifest = matched_sources()
    expected = pd.date_range(settings["test_start"], settings["test_end"]).strftime("%Y-%m-%d").tolist()
    auctions = pd.concat([pd.read_csv(ROOT / "one_day" / f"{block}.csv") for block in BLOCKS], ignore_index=True)
    if auctions.date.duplicated().any() or sorted(auctions.date) != expected or not np.isfinite(auctions.one_day_auctions_eur).all():
        raise ValueError("The one-day comparison needs every annual auction date")
    profits = old_all.groupby("export_first").strategy_eur.sum()
    if profits.max() - profits.min() > .02:
        raise ValueError("Report one-day activation orders separately when their profits differ")
    one_day = [float(old_da.net_eur.sum()), float(auctions.one_day_auctions_eur.sum()), float(profits.iloc[0])]
    reference = pd.read_csv(ROOT / "summary.csv")
    current_report = json.loads((ROOT / "report.json").read_text())
    prior_floors = old_all.groupby("export_first").foresight_feasible_eur.sum()
    # A verified daily-reset hindsight schedule is also feasible when midnight
    # inventory is free. Reuse its profit floor; its restricted upper bound is
    # not a bound for the larger full-period problem.
    known_floors = [max(case["foresight_feasible_eur"], float(prior_floors.loc[case["export_first"]]))
                    for case in current_report["cases"] if case["mode"] == "all_markets"]
    reference.loc[reference.index[-1], "foresight_feasible_eur"] = min(known_floors)
    records = []
    for old_net, (_, row) in zip(one_day, reference.iterrows(), strict=True):
        if old_net > row.foresight_feasible_eur + .02:
            raise ValueError("The common hindsight floor excludes a verified strategy")
        old_low, old_high = 100 * old_net / row.foresight_upper_eur, 100 * old_net / row.foresight_feasible_eur
        new_low = 100 * row.strategy_eur / row.foresight_upper_eur
        new_high = 100 * row.strategy_eur / row.foresight_feasible_eur
        if row.foresight_feasible_eur > row.foresight_upper_eur + .02:
            raise ValueError("The common hindsight upper bound excludes a verified feasible schedule")
        records.append({"markets": row.markets, "one_day_eur": old_net, "two_day_eur": row.strategy_eur,
            "foresight_feasible_eur": row.foresight_feasible_eur, "foresight_upper_eur": row.foresight_upper_eur,
            "one_day_capture_percent": percentage_range(old_low, old_high),
            "two_day_capture_percent": percentage_range(new_low, new_high),
            "one_day_gap_percent": percentage_range(100 - old_high, 100 - old_low),
            "two_day_gap_percent": percentage_range(100 - new_high, 100 - new_low),
            "two_day_gain_eur": row.strategy_eur - old_net,
            "two_day_gain_percent": 100 * (row.strategy_eur / old_net - 1)})
    comparison = pd.DataFrame(records)
    atomic_write(ROOT / "comparison.csv", comparison.to_csv(index=False).encode())
    write_json(ROOT / "comparison.json", {"first": settings["test_start"], "last": settings["test_end"],
        "days": len(expected), "one_day_policy": "One delivery day with daily charge reset",
        "two_day_policy": "Two delivery days with overnight charge carry",
        "reference": "The same full-period perfect-foresight bounds for both strategies", "sources": manifest,
        "reference_floor": "Best verified feasible profit, including saved daily-reset hindsight schedules",
        "reference_upper": "Current linked full-period bounds with free overnight inventory",
        "shared_reference_report_sha256": fingerprint(ROOT / "report.json"),
        "comparison_code_sha256": fingerprint(Path(__file__)),
        "saved_one_day_foresight_floors": {str(order): float(value) for order, value in prior_floors.items()},
        "comparison": records})
    print(comparison.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("replay", "summarize"))
    parser.add_argument("--block", choices=BLOCKS, default="nov_dec")
    parser.add_argument("--start", default="2025-11-01")
    parser.add_argument("--end", default="2025-12-31")
    args = parser.parse_args()
    replay(args) if args.phase == "replay" else summarize()


if __name__ == "__main__":
    main()
