"""Verify linked cash, exposure and downside for the second-day forecast candidates."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_report import collect, monthly_and_market_cash, performance_by_condition, summary
from experiments.forward_horizon_prepare import CALIBRATION, DIAGNOSTIC, PLAN, ROOT
from experiments.forward_horizon_replay import load_dispatch
from experiments.recovery_budget_report import tail_mean


def collect_forward(mode, baseline):
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    variants = tuple(plan["variants"])
    joint = mode == "all_markets"
    load_dispatch(variants, "summer" if joint else "annual")
    controls = {str(path): fingerprint(path) for path in sorted((CALIBRATION / mode).glob("*/daily.csv"))}
    frames = []
    for path in sorted((ROOT / mode).glob("*/daily.csv")):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["mode"] != mode or manifest["controls"] != controls
                or any(fingerprint(Path(file)) != digest for file, digest in manifest["sources"].items())):
            raise ValueError("A forward replay block uses different inputs or code")
        block = pd.read_csv(path)
        days = pd.DatetimeIndex(pd.to_datetime(block.date.unique())).sort_values()
        if not days.equals(pd.date_range(*manifest["dates"])):
            raise ValueError("A forward replay block is incomplete")
        frames.append(block)
    if not frames:
        raise ValueError(f"The forward {mode} replay has no checkpoints")
    return validate_candidates(pd.concat(frames, ignore_index=True), baseline, mode, variants)


def validate_candidates(data, baseline, mode, variants):
    joint = mode == "all_markets"
    if (data.duplicated(["date", "variant", "export_first"]).any() or set(data.variant) != set(variants)
            or not data.verified.eq(True).all() or not data["mode"].eq(mode).all()):
        raise ValueError("The replay must contain unique verified cases for the registered variants")
    cash = data[[f"cash_{market}" for market in MARKET_CASH_FIELDS]]
    if not np.isfinite(cash).all().all() or not np.allclose(cash.sum(axis=1), data.net_eur, atol=.02, rtol=0):
        raise ValueError("The forward replay market cash does not reconcile")
    control = baseline.loc[baseline.variant.eq("current")].set_index(["date", "export_first"]).sort_index()
    for _, rows in data.groupby("variant"):
        verified = rows.set_index(["date", "export_first"]).sort_index()
        if not verified.index.equals(control.index) or not np.allclose(verified.published_control_eur, control.net_eur, atol=.02, rtol=0):
            raise ValueError("The forward replay must pair every delivery date and activation order to the original control")
        if joint and (not verified.fully_delivered.eq(True).all() or not verified.afrr_available.equals(control.afrr_available)
                      or not verified.continuous_available.equals(control.continuous_available)):
            raise ValueError("The forward replay has changed market coverage or reserve delivery")
        for order, schedule in verified.groupby(level="export_first"):
            fixed = control.xs(order, level="export_first")
            opening, closing = schedule.opening_soc_mwh.to_numpy(), schedule.closing_soc_mwh.to_numpy()
            if (not np.allclose(opening[1:], closing[:-1], atol=1e-6, rtol=0)
                    or not np.allclose([opening[0], closing[-1]], [fixed.opening_soc_mwh.iat[0], fixed.closing_soc_mwh.iat[-1]],
                                       atol=1e-6, rtol=0)):
                raise ValueError("A forward variant broke a daily handoff or matched window charge")
    return data


def charge_changes(period, variants):
    plans = load_dispatch(("current", *variants, DIAGNOSTIC), period)
    target = pd.DataFrame({variant: {day: rows.target_soc_mwh.iat[-1] for day, rows in schedule.items()}
                           for variant, schedule in plans.items()}).sort_index()
    change = target.subtract(target["current"], axis=0).iloc[:-1]
    return [{"period": period, "variant": variant, "handoffs": len(values),
             "handoffs_changed": int(values.abs().gt(1e-6).sum()),
             "mean_absolute_change_mwh": float(values.abs().mean()),
             "mean_signed_change_mwh": float(values.mean())} for variant, values in change.items()]


def historical_passes(result):
    expected = {("auctions", False), ("all_markets", False), ("all_markets", True)}
    return [variant for variant, cases in result.loc[~result.variant.eq("current")].groupby("variant")
            if len(cases) == len(expected) and set(zip(cases["mode"], cases.export_first, strict=True)) == expected
            and cases.gain_eur.gt(.02).all() and cases.worst_decile_gain_eur.ge(-.02).all()]


def liquidity_diagnostic(parts):
    folder = ROOT / "prepared"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if fingerprint(folder / "gate_audit.csv") != manifest["files"]["gate_audit.csv"]:
        raise ValueError("The archived forward-curve level corrections changed")
    shift = pd.read_csv(folder / "gate_audit.csv").set_index("date").forward_aligned_shift
    da = load_dispatch(("current",), "annual")["current"]
    points = pd.Series({day.date().isoformat(): rows.q50.median() for day, rows in da.items()}).sort_index()
    settings = json.loads((CALIBRATION / "prepared/settings.json").read_text(encoding="utf-8"))
    efficiency = Battery(**settings["battery"]).discharge_efficiency
    costs = TradingCosts(**settings["costs"]).marginal_export_eur_mwh
    # For closing day D use the frozen forward median of its second delivery day.
    marks = ((points - shift) - costs) * efficiency
    closing_mark = marks.shift(-1).ffill()
    outcomes = []
    for data in parts:
        for (variant, order), rows in data.groupby(["variant", "export_first"], sort=True):
            rows = rows.set_index("date").sort_index()
            adjusted = rows.net_eur + rows.closing_soc_mwh * closing_mark.reindex(rows.index) - rows.opening_soc_mwh * marks.reindex(rows.index)
            if not np.isfinite(adjusted).all():
                raise ValueError("The diagnostic requires a common forward inventory mark on every delivery date")
            outcomes.append({"mode": rows["mode"].iat[0], "variant": variant, "export_first": order,
                             "cash_worst_decile_eur": tail_mean(rows.net_eur), "marked_worst_decile_eur": tail_mean(adjusted),
                             "window_inventory_value_eur": float(adjusted.sum() - rows.net_eur.sum())})
    return pd.DataFrame(outcomes)


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    parts = []
    for mode, window in (("auctions", "annual_dates"), ("all_markets", "joint_validation_dates")):
        baseline = collect(mode, *plan[window])
        parts.append(pd.concat([baseline.loc[baseline.variant.eq("current")], collect_forward(mode, baseline)], ignore_index=True))
    data = pd.concat(parts, ignore_index=True)
    result = pd.concat([summary(part) for part in parts], ignore_index=True)
    monthly, markets = monthly_and_market_cash(data)
    conditions = performance_by_condition(*parts)
    carry = pd.DataFrame([row for period in ("annual", "summer") for row in charge_changes(period, plan["variants"])])
    liquidity = liquidity_diagnostic(parts)
    folder = ROOT / "prepared"
    prepared = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if fingerprint(folder / "forecast_scores.csv") != prepared["files"]["forecast_scores.csv"]:
        raise ValueError("The forecast and DA diagnostic scores changed")
    da = pd.read_csv(folder / "forecast_scores.csv")
    da["gain_eur"] = da.net_eur - da.period.map(da.loc[da.variant.eq("current")].set_index("period").net_eur)
    qualified = historical_passes(result)
    others = " and ".join(qualified) if qualified else "None"
    lines = ["# Second-day forecast and carry comparison", "",
             "The first-day forecast, operating settings, execution and market coverage are identical to the frozen control. "
             "The optimizer commits the first day and carries charge into the next solve. Both strategies' outside "
             "window charges match the control. Both activation orders are modeled alternatives.", "",
             "## Forward forecast accuracy and DA-only dispatch", "",
             "The price error uses confirmed second-day auction outcomes. The realized-forward diagnostic supplies prices "
             "from after the decision. It measures the effect of replacing one input with future information while "
             "holding the first-day forecast fixed. It is excluded from trading candidate selection and the hindsight bounds.", "",
             "| Scope | Policy | Second-day MAE EUR/MWh | DA net EUR | Change EUR | Replay seconds |",
             "|---|---|---:|---:|---:|---:|"]
    for row in da.itertuples():
        error = "—" if row.variant == DIAGNOSTIC else f"{row.mae_eur_mwh:.2f}"
        lines.append(f"| {row.period} | {row.variant} | {error} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | {row.seconds:.1f} |")
    lines += ["", "[Charge handoffs](forward-horizon-results-carry.csv) report how often the overnight target changed "
              "and the size of the change in MWh. The last delivery day closes at the matched window charge."]
    lines += ["", "## Portfolio performance", "",
              "| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for row in result.itertuples():
        lines.append(f"| {row.mode} | {row.variant} | {row.export_first} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | "
                     f"{row.worst_decile_eur:,.2f} | {row.better_months} / {row.worse_months} | {row.seconds:,.1f} |")
    lines += ["", f"Variants passing both historical net-profit and worst-decile checks are **{others}**.", "",
              "The [liquidity diagnostic](forward-horizon-results-liquidity.csv) credits carried charge at the common frozen "
              "forward median less marginal export costs and adjusted for discharge efficiency. The final annual mark carries "
              "forward the previous available median. The diagnostic explains cash timing. Qualification uses the delivered cash tail.", "",
              "The [registered plan](forward-horizon-plan.json) keeps these comparisons on development windows. "
              "The [monthly results](forward-horizon-results-monthly.csv) and [market cash](forward-horizon-results-markets.csv) "
              "show the distribution of gains. The [market conditions](forward-horizon-results-conditions.csv) use realized "
              "day-ahead spreads and aFRR eligibility for post-replay analysis. The [prospective evaluation](pilot-validation-plan.md) and owner approval remain "
              "required for promotion.", ""]
    output = Path("docs/forward-horizon-results.md")
    atomic_write(output, "\n".join(lines).encode("utf-8"))
    for suffix, frame in (("", result), ("-forward", da), ("-monthly", monthly), ("-markets", markets),
                          ("-conditions", conditions), ("-carry", carry), ("-liquidity", liquidity)):
        atomic_write(output.with_name(f"{output.stem}{suffix}.csv"), frame.to_csv(index=False).encode())
    print(result[["mode", "variant", "export_first", "net_eur", "gain_eur", "worst_decile_gain_eur"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
