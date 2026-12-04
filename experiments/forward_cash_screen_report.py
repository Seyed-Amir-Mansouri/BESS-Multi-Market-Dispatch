"""Verify the cash-screen replay and report its profit and delivered cash downside."""

import json
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_report import collect, monthly_and_market_cash, performance_by_condition, summary
from experiments.forward_cash_screen_prepare import PLAN, ROOT, verify_prepared
from experiments.forward_horizon_report import collect_forward, historical_passes, liquidity_diagnostic, validate_candidates


def collect_screen(mode, baseline):
    verify_prepared()
    spec = json.loads(PLAN.read_text(encoding="utf-8"))
    frames = []
    for path in sorted((ROOT / mode).glob("*/daily.csv")):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if manifest["mode"] != mode or any(fingerprint(Path(file)) != digest for file, digest in manifest["sources"].items()):
            raise ValueError("The cash-screen replay has different sources or assumptions")
        rows = pd.read_csv(path)
        days = pd.DatetimeIndex(pd.to_datetime(rows.date.unique())).sort_values()
        if not days.equals(pd.date_range(*manifest["dates"])):
            raise ValueError("A cash-screen replay block is incomplete")
        frames.append(rows)
    if not frames:
        raise ValueError(f"The cash-screen {mode} replay has no checkpoints")
    return validate_candidates(pd.concat(frames, ignore_index=True), baseline, mode, (spec["variant"],))


def main():
    spec = json.loads(PLAN.read_text(encoding="utf-8"))
    annual, joint = spec["annual_dates"], spec["joint_validation_dates"]
    parts = []
    for mode, window in (("auctions", annual), ("all_markets", joint)):
        baseline = collect(mode, *window)
        forward = collect_forward(mode, baseline)
        parts.append(pd.concat([baseline.loc[baseline.variant.eq("current")], forward.loc[forward.variant.eq("forward_aligned")],
                                collect_screen(mode, baseline)], ignore_index=True))
    full = pd.concat(parts, ignore_index=True)
    result = pd.concat([summary(part) for part in parts], ignore_index=True)
    monthly, markets = monthly_and_market_cash(full)
    conditions = performance_by_condition(*parts)
    liquidity = liquidity_diagnostic(parts)
    outcomes = pd.read_csv(ROOT / "prepared/day_ahead.csv").set_index("period")
    reused = full.loc[full.variant.eq(spec["variant"]) & ~full.export_first].groupby("mode").reused_dispatch.count()
    passed = spec["variant"] in historical_passes(result)
    lines = ["# Cash screen for second-day forecast alignment", "",
             "The screen compares the planned first-day cash of the aligned and original forward-price schedules from the "
             "same charge. It uses the frozen price scenarios available at the gate and the existing EUR 500 budget for this "
             "battery. Realized prices enter settlement. Both delivery windows and market rules match the original replay.", "",
             f"The screen selected the original forward curve on {int(outcomes.at['annual', 'days_using_original_forward'])} "
             f"annual dates and {int(outcomes.at['summer', 'days_using_original_forward'])} summer dates. Exact schedule matches "
             f"reused {int(reused['auctions'])} audited auction days and {int(reused['all_markets'])} audited combined days. "
             "The reported replay seconds sum the measured replays for the chosen schedules, including the recorded donor runtime on reused dates.", "",
             "| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in result.itertuples():
        lines.append(f"| {row.mode} | {row.variant} | {row.export_first} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | "
                     f"{row.worst_decile_eur:,.2f} | {row.better_months} / {row.worse_months} | {row.seconds:,.1f} |")
    if passed:
        lines += ["", "The cash-screen policy passed the paired historical profit and delivered cash downside checks in both scopes."]
    else:
        lines += ["", "The cash-screen policy missed a paired historical profit or delivered cash downside check."]
    lines += ["", "See the [registered plan](forward-cash-screen-plan.json), [monthly results](forward-cash-screen-results-monthly.csv), "
              "[market cash](forward-cash-screen-results-markets.csv), [market conditions](forward-cash-screen-results-conditions.csv) "
              "and [inventory-marked diagnostic](forward-cash-screen-results-liquidity.csv). "
              "The [prospective evaluation](pilot-validation-plan.md) and owner approval remain required for promotion.", ""]
    output = Path("docs/forward-cash-screen-results.md")
    atomic_write(output, "\n".join(lines).encode("utf-8"))
    for suffix, data in (("", result), ("-monthly", monthly), ("-markets", markets), ("-conditions", conditions), ("-liquidity", liquidity)):
        atomic_write(output.with_name(f"{output.stem}{suffix}.csv"), data.to_csv(index=False).encode())
    print(result[["mode", "variant", "export_first", "net_eur", "gain_eur", "worst_decile_gain_eur"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
