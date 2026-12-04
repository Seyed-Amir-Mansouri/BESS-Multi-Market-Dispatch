"""Report the one-day, two-day and calibrated policies against matched hindsight."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_prepare import PLAN, ROOT
from experiments.forecast_calibration_report import collect, monthly_and_market_cash
from experiments.lookahead_comparison import matched_sources
from experiments.recovery_budget_report import tail_mean
from experiments.two_day_results import BLOCKS, ROOT as HISTORICAL


def one_day_summer(joint, sources):
    blocks = []
    script = Path("experiments/forecast_calibration_one_day.py")
    for path in sorted((ROOT / "one_day_summer").glob("*/daily.csv")):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if manifest["sources"] != sources or manifest["code_sha256"] != fingerprint(script):
            raise ValueError("The matched one-day replay uses a different code or data version")
        if manifest["prepared_audit_sha256"] != fingerprint(ROOT / "prepared" / "audit.json"):
            raise ValueError("The matched one-day replay uses different boundary charge")
        blocks.append(pd.read_csv(path))
    if not blocks:
        raise ValueError("The matched one-day summer replay is missing")
    baseline = pd.concat(blocks, ignore_index=True).sort_values(["date", "export_first"])
    keys = ["date", "export_first"]
    control = joint.loc[joint.variant.eq("current")].sort_values(keys)
    if (baseline.duplicated(keys).any() or not baseline.verified.eq(True).all()
            or list(baseline[keys].itertuples(index=False, name=None)) != list(control[keys].itertuples(index=False, name=None))):
        raise ValueError("The one-day summer replay must contain every matched date and activation order")
    for order, rows in baseline.groupby("export_first"):
        fixed = control.loc[control.export_first.eq(order)]
        if (abs(rows.opening_soc_mwh.iat[0] - fixed.opening_soc_mwh.iat[0]) > 1e-6
                or abs(rows.closing_soc_mwh.iat[-1] - fixed.closing_soc_mwh.iat[-1]) > 1e-6
                or not np.allclose(rows.closing_soc_mwh.to_numpy()[:-1], rows.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0)):
            raise ValueError("The matched summer baseline broke charge boundaries or handoffs")
    cols = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    if not np.allclose(baseline[cols].sum(axis=1), baseline.net_eur, atol=.02, rtol=0):
        raise ValueError("The one-day market cash does not reconcile")
    return baseline


def reference(mode, order, dates, source):
    if mode == "day_ahead":
        row = pd.read_csv(HISTORICAL / "comparison.csv").query("markets == 'Day-ahead'").iloc[0]
        return row.foresight_feasible_eur, row.foresight_upper_eur
    folder = ROOT / "reference" / f"{mode}_{order}"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    contract = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = {str(path): fingerprint(path) for path in sorted((ROOT / mode).glob("*/daily.csv"))}
    if (report["dates"] != dates or report["days"] != len(source) or contract["replays"] != expected
            or abs(report["opening_mwh"] - source.opening_soc_mwh.iat[0]) > 1e-6
            or abs(report["closing_mwh"] - source.closing_soc_mwh.iat[-1]) > 1e-6):
        raise ValueError("The linked reference differs from the compared replay's coverage, records or charge boundary")
    return report["hindsight_feasible_eur"], report["hindsight_upper_eur"]


def comparison_rows(mode, dates, data):
    records = []
    for order, frame in data.groupby("export_first"):
        current = frame.loc[frame.variant.eq("current")].set_index("date").sort_index()
        lower, upper = reference(mode, order, dates, current)
        lower = max(lower, frame.groupby("variant").net_eur.sum().max())
        if lower > upper + .02:
            raise ValueError("A policy exceeded the matched hindsight upper bound")
        upper = max(lower, upper)
        for variant, rows in frame.groupby("variant"):
            rows = rows.set_index("date").sort_index()
            if not rows.index.equals(current.index):
                raise ValueError("A policy uses different delivery dates")
            paired = rows.net_eur - current.net_eur
            monthly = paired.groupby(paired.index.str[:7]).sum()
            net = rows.net_eur.sum()
            records.append({"scope": mode, "window_open": dates[0], "window_close": dates[1], "variant": variant,
                            "export_first": order, "days": len(rows), "net_eur": net, "gain_vs_two_day_eur": paired.sum(),
                            "gain_vs_two_day_percent": 100 * paired.sum() / current.net_eur.sum(),
                            "hindsight_feasible_eur": lower, "hindsight_upper_eur": upper,
                            "gap_min_eur": max(lower - net, 0.), "gap_max_eur": max(upper - net, 0.),
                            "capture_min_percent": 100 * net / upper, "capture_max_percent": min(100 * net / lower, 100.),
                            "better_months": monthly.gt(.01).sum(), "weaker_months": monthly.lt(-.01).sum(),
                            "worst_day_eur": rows.net_eur.min(), "worst_decile_eur": tail_mean(rows.net_eur),
                            "replay_seconds": rows.seconds.sum(min_count=1) if "seconds" in rows else np.nan})
    return records


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    annual_dates, summer_dates = plan["annual_dates"], plan["joint_validation_dates"]
    _, saved_da, _, sources = matched_sources()
    annual = collect("auctions", *annual_dates)
    joint = collect("all_markets", *summer_dates)
    joint = pd.concat([joint, one_day_summer(joint, sources)], ignore_index=True)
    one_day_auctions = pd.concat([pd.read_csv(HISTORICAL / "one_day" / f"{block}.csv") for block in BLOCKS])
    for block in BLOCKS:
        contract = json.loads((HISTORICAL / "one_day" / f"{block}.json").read_text(encoding="utf-8"))
        if contract != sources:
            raise ValueError("The annual one-day auction baseline uses a different comparison contract")
    one_day_auctions = one_day_auctions.rename(columns={"one_day_auctions_eur": "net_eur"})
    one_day_auctions = one_day_auctions.assign(variant="one_day", export_first=False)
    annual_comparison = pd.concat([annual, one_day_auctions], ignore_index=True)
    da = [saved_da.groupby("date", as_index=False).net_eur.sum().assign(variant="one_day", export_first=False)]
    for name in ("current", "recent"):
        ledger = pd.read_csv(ROOT / "prepared" / f"da_{name}_annual.csv")
        da.append(ledger.groupby("date", as_index=False).net_eur.sum().assign(
            variant="da_recent" if name == "recent" else name, export_first=False))
    result = pd.DataFrame([*comparison_rows("day_ahead", annual_dates, pd.concat(da, ignore_index=True)),
                           *comparison_rows("auctions", annual_dates, annual_comparison),
                           *comparison_rows("all_markets", summer_dates, joint)])
    _, markets = monthly_and_market_cash(pd.concat([annual, joint], ignore_index=True))
    output = Path("docs/pilot-performance.csv")
    atomic_write(output, result.to_csv(index=False).encode("utf-8"))
    atomic_write(output.with_name("pilot-performance-markets.csv"), markets.to_csv(index=False).encode("utf-8"))
    lines = ["# Historical pilot performance", "", "Each row uses the stated delivery window and shares opening and closing "
             "charge, asset limits, costs, and modeled market access with its comparison. Hindsight ranges span a verified "
             "feasible value and a solver upper bound. Activation orders are alternative replays.", "",
             "| Scope | Policy | Export first | Net EUR | Hindsight EUR | Gap EUR | Profit capture | Worst-decile daily EUR | Better / worse months | Replay seconds |",
             "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result.itertuples():
        runtime = f"{row.replay_seconds:,.1f}" if np.isfinite(row.replay_seconds) else "Unrecorded"
        lines.append(f"| {row.scope} | {row.variant} | {row.export_first} | {row.net_eur:,.2f} | "
                     f"{row.hindsight_feasible_eur:,.2f}–{row.hindsight_upper_eur:,.2f} | "
                     f"{row.gap_min_eur:,.2f}–{row.gap_max_eur:,.2f} | {row.capture_min_percent:.2f}–{row.capture_max_percent:.2f}% | "
                     f"{row.worst_decile_eur:,.2f} | {row.better_months} / {row.weaker_months} | {runtime} |")
    lines += ["", "Day-ahead and the four auctions cover 1 November 2025 through 31 October 2026. The "
              "combined comparison covers 1 July through 31 August 2026. Its one-day baseline uses the matched opening "
              "and closing charge on the boundary days and carries its usual fixed daily target on the interior days.", "",
              "The [calibration report](forecast-calibration-results.md) lists observed market coverage and forecast scores. "
              "[Market cash](pilot-performance-markets.csv) covers the registered auction and combined variants and the "
              "matched summer one-day baseline. The archived annual one-day auction replay supplies portfolio net cash.", "",
              "The [prospective evaluation](pilot-validation-plan.md) remains the policy review gate.", ""]
    atomic_write(output.with_suffix(".md"), "\n".join(lines).encode("utf-8"))
    print(result[["scope", "variant", "export_first", "net_eur", "capture_min_percent", "capture_max_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
