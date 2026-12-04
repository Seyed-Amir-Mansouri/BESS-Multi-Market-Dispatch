"""Report the one-day, two-day and calibrated policies against matched hindsight."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_prepare import PLAN, ROOT
from experiments.forecast_calibration_report import collect, monthly_and_market_cash
from experiments.forecast_coordination_report import collect_candidate
from experiments.lookahead_comparison import matched_sources
from experiments.recovery_budget_report import tail_mean
from experiments.two_day_results import INPUTS, ROOT as HISTORICAL


def one_day_replay(matched, sources, *, mode):
    blocks = []
    joint = mode == "all_markets"
    folder = ROOT / ("one_day_summer" if joint else "one_day_annual")
    script = Path("experiments/forecast_calibration_one_day.py" if joint else "experiments/forecast_calibration_one_day_auctions.py")
    for path in sorted(folder.glob("*/daily.csv")):
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        if manifest["sources"] != sources or manifest["code_sha256"] != fingerprint(script):
            raise ValueError("The matched one-day replay uses a different code or data version")
        if manifest["prepared_audit_sha256"] != fingerprint(ROOT / "prepared" / "audit.json"):
            raise ValueError("The matched one-day replay uses different boundary charge")
        for name, digest in manifest.get("published", {}).items():
            if fingerprint(Path(name)) != digest:
                raise ValueError(f"Published one-day result changed: {name}")
        block = pd.read_csv(path)
        if not block["mode"].eq(mode).all() or not block.variant.eq("one_day").all():
            raise ValueError("The one-day checkpoint contains a different market scope or policy")
        blocks.append(block)
    if not blocks:
        raise ValueError(f"The matched one-day replay is missing for {mode}")
    baseline = pd.concat(blocks, ignore_index=True).sort_values(["date", "export_first"])
    keys = ["date", "export_first"]
    control = matched.loc[matched.variant.eq("current")].sort_values(keys)
    if (baseline.duplicated(keys).any() or not baseline.verified.eq(True).all()
            or list(baseline[keys].itertuples(index=False, name=None)) != list(control[keys].itertuples(index=False, name=None))):
        raise ValueError("The one-day replay must contain every matched date and activation order")
    for order, rows in baseline.groupby("export_first"):
        fixed = control.loc[control.export_first.eq(order)]
        if (abs(rows.opening_soc_mwh.iat[0] - fixed.opening_soc_mwh.iat[0]) > 1e-6
                or abs(rows.closing_soc_mwh.iat[-1] - fixed.closing_soc_mwh.iat[-1]) > 1e-6
                or not np.allclose(rows.closing_soc_mwh.to_numpy()[:-1], rows.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0)):
            raise ValueError("The matched one-day baseline broke charge boundaries or handoffs")
        if joint:
            for market in ("continuous_available", "afrr_available"):
                if not np.array_equal(rows[market], fixed[market]):
                    raise ValueError("The one-day baseline has different verified market coverage")
    cols = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    if not np.isfinite(baseline[cols]).all().all() or not np.allclose(baseline[cols].sum(axis=1), baseline.net_eur, atol=.02, rtol=0):
        raise ValueError("The one-day market cash does not reconcile")
    return baseline


def reference(mode, order, dates, source):
    published = pd.read_csv(HISTORICAL / "comparison.csv").set_index("markets")
    if mode == "day_ahead":
        row = published.loc["Day-ahead"]
        return row.foresight_feasible_eur, row.foresight_upper_eur
    folder = ROOT / "reference" / f"{mode}_{order}"
    report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
    contract = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    expected = {str(path): fingerprint(path) for path in sorted((ROOT / mode).glob("*/daily.csv"))}
    if (report["dates"] != dates or report["days"] != len(source) or report["replays"] != expected
            or contract["code_sha256"] != fingerprint(Path("experiments/forecast_calibration_reference.py"))
            or abs(report["opening_mwh"] - source.opening_soc_mwh.iat[0]) > 1e-6
            or abs(report["closing_mwh"] - source.closing_soc_mwh.iat[-1]) > 1e-6):
        raise ValueError("The linked reference differs from the compared replay's coverage, records or charge boundary")
    lower = report["hindsight_feasible_eur"]
    if mode == "auctions":
        audited = published.loc["Day-ahead + IDA1-3"]
        if abs(audited.two_day_eur - source.net_eur.sum()) > .02:
            raise ValueError("The archived feasible auction schedule needs the same verified annual control")
        # The registered union contains every original quote. The archived feasible
        # schedule therefore remains a floor under the expanded reference.
        lower = max(lower, audited.foresight_feasible_eur)
    return lower, report["hindsight_upper_eur"]


def comparison_rows(mode, dates, data):
    records = []
    for order, frame in data.groupby("export_first"):
        current = frame.loc[frame.variant.eq("current")].set_index("date").sort_index()
        lower, upper = reference(mode, order, dates, current)
        lower = max(lower, frame.groupby("variant").net_eur.sum().max())
        if not np.isfinite([lower, upper]).all() or lower <= 0.:
            raise ValueError("Profit capture needs finite, positive hindsight references")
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


def auction_coverage(dates):
    source = pd.read_csv(INPUTS / "omie.csv", usecols=[
        "delivery_date", "delivery_utc", "market", "status", "price_eur_mwh", "volume_report_issued_at",
    ])
    source = source.loc[source.delivery_date.between(*dates)]
    published = pd.to_datetime(source.volume_report_issued_at, utc=True, format="mixed", errors="coerce").notna()
    source = source.loc[source.status.eq("cleared") & np.isfinite(source.price_eur_mwh) & published].copy()
    source["delivery_utc"] = pd.to_datetime(source.delivery_utc, utc=True, format="mixed")
    values = {}
    for market in (Market.DAY_AHEAD, Market.IDA1, Market.IDA2, Market.IDA3):
        label = "DA" if market == Market.DAY_AHEAD else market.value
        settled = source.loc[source.market.eq(label)].groupby("delivery_date").delivery_utc.apply(set).to_dict()
        observed = expected = full_dates = 0
        for date in pd.date_range(*dates):
            eligible = set(market.eligible_periods(date.date()).values())
            actual = settled.get(date.date().isoformat(), set())
            observed += len(actual & eligible)
            expected += len(eligible)
            full_dates += (actual & eligible) == eligible
        values[label] = observed, expected, full_dates
    return values


def reserve_attribution(data, dates):
    """Split the screened policy's paired cash change into energy and reserve effects."""
    cash_cols = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    energy_cols = [f"energy_only_{field}" for field in cash_cols]
    coverage = ["continuous_available", "afrr_available"]
    expected = pd.date_range(*dates).strftime("%Y-%m-%d")
    records = []
    for export_first, order in data.groupby("export_first"):
        control, screen = [order.loc[order.variant.eq(model)].set_index("date").sort_index()
                           for model in ("current", "forward_cash_screen")]
        if (not control.index.equals(expected) or not control.index.equals(screen.index)
                or not control[coverage].equals(screen[coverage]) or not control[coverage].isin([True, False]).all().all()):
            raise ValueError("Reserve attribution requires the same dates and market coverage in each paired replay")
        for policy in (control, screen):
            stored = policy.energy_only_net_eur.notna() if "energy_only_net_eur" in policy else pd.Series(False, index=policy.index)
            energy_cash = policy[energy_cols].sum(axis=1)
            if (not np.isfinite(policy[[*cash_cols, *energy_cols, "net_eur"]]).all().all()
                    or not np.allclose(policy[cash_cols].sum(axis=1), policy.net_eur, atol=.02, rtol=0)
                    or (stored.any() and not np.allclose(energy_cash.loc[stored], policy.loc[stored, "energy_only_net_eur"], atol=.02, rtol=0))):
                raise ValueError("Paired energy-only and combined market cash must reconcile")
        energy_change = screen[energy_cols].sum(axis=1) - control[energy_cols].sum(axis=1)
        combined = screen[cash_cols] - control[cash_cols]
        net = screen.net_eur - control.net_eur
        ineligible = control.afrr_available.eq(False)
        if not np.allclose(energy_change[ineligible], net[ineligible], atol=.02, rtol=0):
            raise ValueError("Combined net cash differed from energy-only cash on a date without reserve")
        for month in ("all", *sorted(set(expected.str[:7]))):
            month_mask = np.ones(len(control), dtype=bool) if month == "all" else control.index.str.startswith(month)
            for eligible in (False, True):
                use = control.afrr_available.eq(eligible) & month_mask
                if use.any():
                    change = float(net.loc[use].sum())
                    energy_delta = float(energy_change.loc[use].sum())
                    records.append({"month": month, "export_first": export_first, "afrr_available": eligible,
                                    "days": int(use.sum()), "control_net_eur": control.loc[use, "net_eur"].sum(),
                                    "challenger_net_eur": screen.loc[use, "net_eur"].sum(), "net_change_eur": change,
                                    "energy_only_change_eur": energy_delta, "reserve_effect_change_eur": change - energy_delta,
                                    **{f"change_{name}_eur": value for name, value in combined.loc[use].sum().items()}})
    if {row["export_first"] for row in records} != {False, True}:
        raise ValueError("Reserve attribution needs both modeled activation orders")
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-coordination", action="store_true", help="Include the verified charge-matched calibration")
    parser.add_argument("--include-forward", action="store_true", help="Include the verified second-day forecast candidates")
    parser.add_argument("--include-cash-screen", action="store_true", help="Include the verified cash-screen candidate")
    parser.add_argument("--da-timing", type=Path, help="Verified historical day-ahead dispatch timing report")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    annual_dates, summer_dates = plan["annual_dates"], plan["joint_validation_dates"]
    _, saved_da, _, sources = matched_sources()
    auctions = collect("auctions", *annual_dates)
    combined = collect("all_markets", *summer_dates)
    annual = pd.concat([auctions, one_day_replay(auctions, sources, mode="auctions")], ignore_index=True)
    joint = pd.concat([combined, one_day_replay(combined, sources, mode="all_markets")], ignore_index=True)
    coordinated = None
    if args.include_coordination:
        coordinated = collect_candidate("auctions", auctions)
        annual = pd.concat([annual, coordinated], ignore_index=True)
        joint = pd.concat([joint, collect_candidate("all_markets", combined)], ignore_index=True)
    forward = None
    if args.include_forward:
        from experiments.forward_horizon_report import collect_forward

        forward = collect_forward("auctions", auctions)
        annual = pd.concat([annual, forward], ignore_index=True)
        joint = pd.concat([joint, collect_forward("all_markets", combined)], ignore_index=True)
    screened = None
    if args.include_cash_screen:
        from experiments.forward_cash_screen_report import collect_screen

        screened = collect_screen("auctions", auctions)
        annual = pd.concat([annual, screened], ignore_index=True)
        joint = pd.concat([joint, collect_screen("all_markets", combined)], ignore_index=True)
    da = [saved_da.groupby("date", as_index=False).net_eur.sum().assign(variant="one_day", export_first=False)]
    for name in ("current", "recent"):
        ledger = pd.read_csv(ROOT / "prepared" / f"da_{name}_annual.csv")
        da.append(ledger.groupby("date", as_index=False).net_eur.sum().assign(
            variant="da_recent" if name == "recent" else name, export_first=False))
    for candidate in (coordinated, forward, screened):
        if candidate is not None:
            da.append(candidate[["date", "variant", "export_first", "day_ahead_only_eur"]].rename(columns={"day_ahead_only_eur": "net_eur"}))
    result = pd.DataFrame([*comparison_rows("day_ahead", annual_dates, pd.concat(da, ignore_index=True)),
                           *comparison_rows("auctions", annual_dates, annual),
                           *comparison_rows("all_markets", summer_dates, joint)])
    if forward is not None:
        from experiments.forward_horizon_prepare import ROOT as FORWARD_ROOT

        scores = pd.read_csv(FORWARD_ROOT / "prepared/forecast_scores.csv").query("period == 'annual'").set_index("variant")
        mask = result.scope.eq("day_ahead") & result.variant.isin(scores.index)
        result.loc[mask, "replay_seconds"] = result.loc[mask, "variant"].map(scores.seconds)
    if screened is not None:
        from experiments.forward_cash_screen_prepare import ROOT as SCREEN_ROOT

        scores = pd.read_csv(SCREEN_ROOT / "prepared/day_ahead.csv").set_index("period")
        mask = result.scope.eq("day_ahead") & result.variant.eq(screened.variant.iat[0])
        result.loc[mask, "replay_seconds"] = scores.at["annual", "seconds"]
    timings = None
    if args.da_timing:
        from experiments.pilot_da_timing import VARIANTS, read_timing

        mask = result.scope.eq("day_ahead") & result.variant.isin(VARIANTS)
        expected = result.loc[mask].set_index("variant").net_eur
        timings = read_timing(args.da_timing, expected, annual_dates)
        result.loc[mask, "replay_seconds"] = result.loc[mask, "variant"].map(timings.seconds)
    portfolio = pd.concat([annual, joint], ignore_index=True)
    _, markets = monthly_and_market_cash(portfolio)
    auction_counts = auction_coverage(annual_dates)
    attribution = reserve_attribution(joint, summer_dates) if screened is not None else None
    output = Path("docs/pilot-performance.csv")
    atomic_write(output, result.to_csv(index=False).encode("utf-8"))
    atomic_write(output.with_name("pilot-performance-markets.csv"), markets.to_csv(index=False).encode("utf-8"))
    atomic_write(ROOT / "portfolio_daily.csv", portfolio.to_csv(index=False).encode("utf-8"))
    lines = ["# Historical pilot performance", "", "Each row uses the stated delivery window and shares opening and closing "
             "charge, asset limits, costs, and modeled market access with its comparison. Hindsight ranges span a verified "
             "feasible value and a solver upper bound. The annual auction floor uses the stronger verified feasible "
             "schedule from the original quote set, which is included in the rebuilt reference. Activation orders are "
             "alternative replays.", "",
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
              "Daily downside and monthly changes measure delivered cash. Carrying stored energy can shift cash between "
              "days and months when policies set different overnight targets.", "",
              "Cleared products with publication timestamps in the annual market archive cover "
              + ", ".join(f"{observed:,} of {expected:,} {market} products ({full_dates} fully covered dates)"
                          for market, (observed, expected, full_dates) in auction_counts.items()) + ".", "",
              "The [calibration report](forecast-calibration-results.md) lists observed market coverage and forecast scores. "
              "[Market cash](pilot-performance-markets.csv) covers the registered auction and combined variants and both "
              "matched one-day baselines.", "",
              "The [prospective evaluation](pilot-validation-plan.md) remains the policy review gate.", ""]
    if timings is not None:
        lines += ["Day-ahead dispatch runtimes for the one-day baseline, two-day control, recent calibration and "
                  "charge-matched calibration come from single-threaded replays of the frozen forecasts. "
                  "Portfolio timings include market replay and checks. Some candidate dates use the recorded time "
                  "of an identical replayed schedule. The hindsight ranges report solver bounds and feasible cash.", ""]
        one_day = timings.loc["one_day"]
        if one_day.alternate_optimum_days:
            lines += [f"The timed one-day solve selected different schedules with the same daily forecast objective on "
                      f"{int(one_day.alternate_optimum_days)} dates. It settled EUR "
                      f"{one_day.timed_net_eur - one_day.net_eur:+,.2f} relative to the archived one-day net cash. "
                      "The performance rows and capture calculations use the verified archived one-day dispatch.", ""]
    if coordinated is not None:
        lines += ["The [charge-matched calibration](forecast-coordination-results.md) uses the original quote and execution "
                  "choices and shares each daily endpoint with the two-day control. The same linked reference covers "
                  "the full set of its feasible trades and the window charge.", ""]
    if forward is not None:
        lines += ["The [second-day forecast comparison](forward-horizon-results.md) keeps the first-day forecast and "
                  "market execution fixed. The rebuilt linked reference already contains the original market actions and "
                  "lets its own schedule select intermediate charge. The realized-forward diagnostic is shown only in "
                  "the second-day study.", ""]
    if screened is not None:
        lines += ["The [cash-screen follow-up](forward-cash-screen-results.md) chooses between the two forecast-based "
                  "schedules at the day-ahead gate. It keeps market permissions, physical limits and execution fixed, "
                  "so it shares the same linked opportunity reference.", ""]
        reference = attribution.query("month == 'all' and export_first == False").set_index("afrr_available")
        available, unavailable = reference.loc[True], reference.loc[False]
        lines += ["## Combined-market coverage and reserve attribution", "",
                  f"The summer replay had {joint.loc[joint.variant.eq('current') & ~joint.export_first, 'continuous_available'].sum()} "
                  f"dates with continuous trade tape coverage and {int(available.days)} dates that also supported "
                  "the modeled aFRR capacity and activation replay. Capacity sizing and activated battery energy "
                  "are modeled from the available market records.", "",
                  f"On aFRR-eligible dates, the screened policy changed net cash by EUR {available.net_change_eur:+,.2f}. "
                  f"The paired energy-only replay changed by EUR {available.energy_only_change_eur:+,.2f}. Adding "
                  f"the reserve workflow changed the comparison by another EUR {available.reserve_effect_change_eur:+,.2f}, "
                  f"including EUR {available['change_cash_aFRR capacity_eur']:+,.2f} in capacity cash and "
                  f"EUR {available['change_cash_aFRR energy_eur']:+,.2f} in activation cash. "
                  f"Net cash changed by EUR {unavailable.net_change_eur:+,.2f} on the {int(unavailable.days)} remaining dates.", "",
                  "The [attribution ledger](pilot-performance-reserve.csv) tracks both modeled activation orders, "
                  "monthly changes and every combined-market cash component. The comparison groups dates by observed "
                  "archive coverage. The historical screen used the same day-ahead information in both groups.", ""]
        atomic_write(output.with_name("pilot-performance-reserve.csv"), attribution.to_csv(index=False).encode("utf-8"))
    atomic_write(output.with_suffix(".md"), "\n".join(lines).encode("utf-8"))
    print(result[["scope", "variant", "export_first", "net_eur", "capture_min_percent", "capture_max_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
