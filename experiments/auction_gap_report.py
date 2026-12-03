"""Assemble verified annual auction diagnostics and price interval reliability."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_gap_diagnostic import CASES, summarize
from experiments.two_day_results import BASELINE, BLOCKS, ROOT


LABELS = {
    "recovery_only": "Only final recovery knows future prices",
    "free_ida3": "DA, IDA1 and IDA2 fixed; IDA3 optimized",
    "free_ida2_ida3": "DA and IDA1 fixed; IDA2–3 optimized",
    "free_all_auctions": "DA fixed; IDA1–3 optimized",
    "partial_fill_ceiling": "DA fixed; necessary independent-fill limits retained",
    "free_day_ahead": "DA and IDA1–3 optimized; overnight targets fixed",
}


def assemble(root):
    frames, manifests = [], {}
    common = None
    checkpoints = sorted(root.glob("*/daily.csv"))
    if not checkpoints:
        raise ValueError("No verified diagnostic block checkpoints were found")
    for checkpoint in checkpoints:
        path = checkpoint.parent
        block = path.name
        manifest = json.loads((path / "manifest.json").read_text())
        frame = pd.read_csv(path / "daily.csv")
        comparable = {key: value for key, value in manifest.items() if key not in ("start", "end", "seconds")}
        if common is not None and comparable != common:
            raise ValueError("All diagnostic blocks must share settings, source code and input fingerprints")
        common = comparable
        dates = pd.DatetimeIndex(pd.to_datetime(frame.date))
        # A stopped block may supply a verified prefix. Independent follow-up
        # blocks can finish the year with longer solves on difficult dates.
        if (frame.empty or not dates.equals(pd.date_range(manifest["start"], frame.date.iloc[-1]))
                or frame.date.iloc[-1] > manifest["end"] or not frame.verified.eq(True).all()):
            raise ValueError(f"{block}: incomplete or unverified diagnostic block")
        manifests[block] = {"manifest_sha256": fingerprint(path / "manifest.json"),
                            "daily_sha256": fingerprint(path / "daily.csv"),
                            "dates": [frame.date.iloc[0], frame.date.iloc[-1]],
                            "seconds_per_solve": manifest["seconds"]}
        frames.append(frame)
    for name, digest in common["code"].items():
        if fingerprint(Path(name)) != digest:
            raise ValueError(f"Diagnostic source changed: {name}")
    daily = pd.concat(frames, ignore_index=True).sort_values("date").reset_index(drop=True)
    if not pd.DatetimeIndex(pd.to_datetime(daily.date)).equals(pd.date_range("2025-11-01", "2026-10-31")):
        raise ValueError("The annual diagnostic must cover all 365 unique delivery dates")
    if not np.allclose(daily.closing_soc_mwh.to_numpy()[:-1], daily.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0):
        raise ValueError("Diagnostic blocks do not preserve overnight charge")
    reference = pd.concat([pd.read_csv(ROOT / block / "daily.csv") for block in BLOCKS], ignore_index=True)
    expected = reference.loc[reference["mode"].eq("auctions"), "strategy_eur"].sum()
    if abs(daily.strategy_eur.sum() - expected) > .02:
        raise ValueError("The annual strategy profit differs from the original two-day replay")
    numeric = daily.drop(columns=["date", "verified"]).to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Diagnostic results contain non-finite quantities")
    for case in (*CASES, "free_day_ahead"):
        if (daily[f"{case}_feasible_eur"] > daily[f"{case}_upper_eur"] + .02).any():
            raise ValueError(f"Invalid feasible/upper bounds for {case}")
    atomic_write(root / "daily.csv", daily.to_csv(index=False).encode())
    summary, effects = summarize(daily, root)
    write_json(root / "manifest.json", {**common, "start": "2025-11-01", "end": "2026-10-31", "blocks": manifests,
                                       "report_code_sha256": fingerprint(Path(__file__))})
    return daily, summary, effects, common


def forecast_reliability(baseline, root):
    columns = ["date", "strategy", "price_eur_mwh", "q10", "q50", "q90"]
    data = pd.read_csv(baseline / "dispatch.csv", usecols=columns)
    data = data.loc[data.strategy.eq("Median forecast")].copy()
    data["month"] = data.date.str[:7]
    records = []
    for label, frame in [("All dates", data), *list(data.groupby("month", sort=True))]:
        records.append({"period": label, "quarters": len(frame),
                        "q10_q90_coverage_percent": 100 * frame.price_eur_mwh.between(frame.q10, frame.q90).mean(),
                        "median_mae_eur_mwh": (frame.price_eur_mwh - frame.q50).abs().mean(),
                        "median_bias_eur_mwh": (frame.q50 - frame.price_eur_mwh).mean(),
                        "mean_interval_width_eur_mwh": (frame.q90 - frame.q10).mean()})
    result = pd.DataFrame(records)
    atomic_write(root / "forecast_calibration.csv", result.to_csv(index=False).encode())
    return result


def money(value):
    return f"€{value:,.2f}"


def interval(low, high):
    return money(low) if high - low < .02 else f"{money(low)}–{money(high)}"


def run(args):
    daily, summary, effects, common = assemble(args.root)
    if fingerprint(args.baseline / "dispatch.csv") != common["baseline_sha256"]:
        raise ValueError("Select the exact day-ahead baseline used by the diagnostics")
    calibration = forecast_reliability(args.baseline, args.root)
    total = summary.iloc[0]
    control = total.strategy_eur
    lines = ["# Annual auction gap diagnostic", "", "Delivery dates: **1 November 2025–31 October 2026** (365 days).",
             "", "Status: complete. The published two-day strategy remains unchanged.", "",
             "The original DA + IDA1–3 strategy was replayed and reproduced at " + money(control) + " net profit.",
             "Every day retains its original opening and closing charge, fees, quote choices, liquidity caps and recovery window.",
             "Physical charge and feasible reference cash were independently reconstructed. Overnight handoffs include both DST changes.",
             "", "## Conditional diagnostics", "", "| Configuration | Diagnostic net profit | Potential gain over our strategy |",
             "|---|---:|---:|", f"| Our two-day strategy | {money(control)} | — |"]
    for case in ("recovery_only", "free_ida3", "free_ida2_ida3", "free_all_auctions", "partial_fill_ceiling", "free_day_ahead"):
        low, high = (total[f"{case}_{bound}_eur"] for bound in ("feasible", "upper"))
        lines.append(f"| {LABELS[case]} | {interval(low, high)} | {interval(max(0., low - control), max(0., high - control))} |")
    lines += ["", "Ranges span the best feasible model schedule and the solver upper bound. Restricted-model incumbents strengthen nested lower bounds.",
              "The independent-fill row describes a relaxation with necessary protection limits: its incumbent is not an executable robust policy.",
              "All hindsight cases know future auction prices, realizable fills and imbalance prices. Their gains are not forecast trading results.",
              "The final row keeps our overnight targets; the full-year linked perfect-foresight benchmark additionally optimizes overnight inventory.",
              "", "## Ordered contribution of unlocking decisions", "",
              "These are changes in total net profit in this particular unlocking order, not independent market profit optima.", "",
              "| Additional decision unlocked | Incremental potential value |", "|---|---:|"]
    for effect in effects:
        lines.append(f"| {LABELS[effect['unlocked']]} | {interval(effect['gain_lower_eur'], effect['gain_upper_eur'])} |")
    protected_gain = max(0., total.partial_fill_ceiling_upper_eur - control)
    unconstrained_gain = max(0., total.free_all_auctions_feasible_eur - control)
    lines += ["", "## Interpretation and next experiment", "",
              f"With DA fixed, unrestricted auction hindsight demonstrates at least {money(unconstrained_gain)} of additional modeled value. "
              f"With necessary independent-fill protections retained, the generous ceiling leaves at most {money(protected_gain)} above our strategy."]
    if protected_gain < unconstrained_gain / 2:
        lines += ["", "This points to treatment of uncertain fills and the cost of restoring charge as a major development target. "
                  "Improving price forecasts alone cannot recover the unrestricted auction gap under the existing protections. "
                  "Do not remove the protections to raise the reported capture percentage.", "",
                  "The next deployable experiment should compare the current 2 MWh terminal tolerance with a small, predeclared recovery budget. "
                  "Retain physical limits for independently filled orders and a reachable closing target; price the corrective energy, fees and loss risk. "
                  "Measure total profit, worst-day and worst-decile profit, monthly consistency, corrective MWh, turnover and solve time. "
                  "Historical selection must be followed by a genuinely unseen evaluation before changing the default."]
    else:
        lines += ["", "Start with gate-available spread forecasts and the existing continuation-value policies, "
                  "then compare their after-cost gains under unchanged independent-fill protection. "
                  "Use a genuinely unseen evaluation before changing the default."]
    coverage = calibration.iloc[0].q10_q90_coverage_percent
    lines += ["", "## Forecast reliability", "",
              f"The day-ahead Q10–Q90 interval covered **{coverage:.1f}%** of actual prices, against its nominal 80%. "
              "This is a price uncertainty diagnostic, not trading-profit accuracy. Monthly reliability is recorded in `forecast_calibration.csv`.",
              "", "## Monthly results", "", "| Month | Our strategy | DA fixed, auctions optimized | With necessary independent-fill limits |",
              "|---|---:|---:|---:|"]
    for row in summary.iloc[1:].itertuples():
        lines.append(f"| {row.period} | {money(row.strategy_eur)} | "
                     f"{interval(row.free_all_auctions_feasible_eur, row.free_all_auctions_upper_eur)} | "
                     f"{interval(row.partial_fill_ceiling_feasible_eur, row.partial_fill_ceiling_upper_eur)} |")
    lines += ["", "## Reproduction", "", "Each block has its own input/code manifest and verified checkpoint under `runs/auction_gap_diagnostic/`. "
              "A stopped March block was completed by separate follow-up blocks, including a longer solve on 15 March. "
              "The annual calendar was checked for gaps and overlaps before aggregation. All solve limits remain in the manifests. "
              "The annual `daily.csv`, `summary.csv`, `effects.csv` and `forecast_calibration.csv` retain full numeric precision. "
              "The summary and ordered effects are also saved as CSV files beside this document.", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -m experiments.auction_gap_report", "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, "\n".join(lines).encode("utf-8"))
    atomic_write(args.output.with_suffix(".csv"), summary.to_csv(index=False).encode())
    atomic_write(args.output.with_name(args.output.stem + "-effects.csv"), pd.DataFrame(effects).to_csv(index=False).encode())
    write_json(args.root / "report.json", {"dates": ["2025-11-01", "2026-10-31"], "days": len(daily),
        "strategy_eur": control, "effects": effects, "partial_fill_ceiling_gain_upper_eur": protected_gain,
        "unrestricted_auction_gain_lower_eur": unconstrained_gain, "q10_q90_coverage_percent": coverage,
        "default_changed": False, "report": str(args.output), "report_sha256": fingerprint(args.output)})
    print(args.output)
    print(json.dumps({"days": len(daily), "strategy_eur": control, "protected_remaining_ceiling_eur": protected_gain,
                      "unrestricted_remaining_floor_eur": unconstrained_gain}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/auction_gap_diagnostic"))
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--output", type=Path, default=Path("docs/auction-gap-diagnostic.md"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
