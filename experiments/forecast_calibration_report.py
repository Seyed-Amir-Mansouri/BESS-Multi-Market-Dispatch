"""Summarize paired calibration replays after both windows finish."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.five_market_benchmark import MARKET_CASH_FIELDS
from bess_optimizer.omie import atomic_write
from experiments.forecast_calibration_prepare import ROOT, VARIANTS
from experiments.forecast_calibration_study import load_prepared
from experiments.recovery_budget_report import tail_mean


def collect(mode, first, last):
    frames, common = [], None
    for path in sorted((ROOT / mode).glob("*/daily.csv")):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        signature = {key: value for key, value in manifest.items() if key not in ("start", "end")}
        if common is not None and signature != common:
            raise ValueError("Calibration blocks do not share the same inputs and policy")
        common = signature
        for name, digest in manifest["code"].items():
            if fingerprint(Path(name)) != digest:
                raise ValueError(f"Replay source changed: {name}")
        for name, digest in manifest.get("references", {}).items():
            if fingerprint(Path(name)) != digest:
                raise ValueError(f"Published replay control changed: {name}")
        block = pd.read_csv(path)
        actual_days = pd.DatetimeIndex(pd.to_datetime(block.date.unique())).sort_values()
        if not actual_days.equals(pd.date_range(manifest["start"], manifest["end"])) or not block["mode"].eq(mode).all():
            raise ValueError(f"The checkpoint does not cover its registered dates and mode: {path.parent.name}")
        frames.append(block)
    if not frames:
        raise ValueError(f"The {mode} replays have not completed")
    data = pd.concat(frames, ignore_index=True).sort_values(["date", "variant", "export_first"])
    if (data.duplicated(["date", "variant", "export_first"]).any() or not data.verified.eq(True).all()
            or set(data.variant.unique()) != set(VARIANTS)
            or not np.isfinite(data[["net_eur", "opening_soc_mwh", "closing_soc_mwh"]]).all().all()):
        raise ValueError("Only unique verified registered variants may be reported")
    orders = (False,) if mode == "auctions" else (False, True)
    for (variant, order), rows in data.groupby(["variant", "export_first"]):
        if order not in orders or not pd.DatetimeIndex(pd.to_datetime(rows.date)).equals(pd.date_range(first, last)):
            raise ValueError(f"The {variant} calibration calendar is incomplete")
        if not np.allclose(rows.closing_soc_mwh.to_numpy()[:-1], rows.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0):
            raise ValueError("The calibration replay broke overnight charge handoffs")
    if data.groupby(["variant", "export_first"]).ngroups != len(VARIANTS) * len(orders):
        raise ValueError("A calibration activation-order case is missing")
    for (variant, order), rows in data.groupby(["variant", "export_first"]):
        control = data.loc[data.variant.eq("current") & data.export_first.eq(order)]
        if (abs(rows.opening_soc_mwh.iat[0] - control.opening_soc_mwh.iat[0]) > 1e-6
                or abs(rows.closing_soc_mwh.iat[-1] - control.closing_soc_mwh.iat[-1]) > 1e-6):
            raise ValueError(f"The {variant} window does not share the control's boundary inventory")
    control = data.loc[data.variant.eq("current")]
    if not np.allclose(control.net_eur, control.published_control_eur, atol=.02, rtol=0):
        raise ValueError("The replay did not reproduce each published control case")
    columns = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    if (not set(columns).issubset(data) or not np.isfinite(data[columns]).all().all()
            or not np.allclose(data[columns].sum(axis=1), data.net_eur, atol=.02, rtol=0)):
        raise ValueError("The calibration cash ledger does not reconcile")
    if mode == "all_markets":
        if not data.fully_delivered.eq(True).all():
            raise ValueError("A reserve case was not fully delivered")
        available = ["continuous_available", "afrr_available"]
        if not data.groupby("date")[available].nunique(dropna=False).eq(1).all().all():
            raise ValueError("Market coverage differs across matched cases")
        for market, field, eligible in (("aFRR capacity", "capacity_eur", "afrr_available"),
                                        ("aFRR energy", "activation_eur", "afrr_available"),
                                        ("Continuous", None, "continuous_available")):
            cash = data[f"cash_{market}"]
            if not np.allclose(cash.loc[~data[eligible]], 0., atol=.02, rtol=0):
                raise ValueError(f"{market} earned cash outside verified coverage")
            if field and not np.allclose(cash, data[field], atol=.02, rtol=0):
                raise ValueError(f"{market} did not match the settled cash")
    return data


def summary(data):
    output = []
    for order, frame in data.groupby("export_first", sort=True):
        control = frame.loc[frame.variant.eq("current")].set_index("date").sort_index()
        for variant, rows in frame.groupby("variant", sort=False):
            rows = rows.set_index("date").sort_index()
            gains = rows.net_eur - control.net_eur
            monthly = gains.groupby(gains.index.str[:7]).sum()
            worst_decile = tail_mean(rows.net_eur)
            output.append({"mode": rows["mode"].iat[0], "variant": variant, "export_first": bool(order),
                "days": len(rows), "net_eur": float(rows.net_eur.sum()), "gain_eur": float(gains.sum()),
                "gain_percent": 100 * float(gains.sum()) / float(control.net_eur.sum()),
                "worst_day_eur": float(rows.net_eur.min()), "worst_decile_eur": worst_decile,
                "worst_decile_gain_eur": worst_decile - tail_mean(control.net_eur),
                "losing_days": int(rows.net_eur.lt(0.).sum()), "weaker_days": int(gains.lt(-.01).sum()),
                "better_months": int(monthly.gt(.01).sum()), "worse_months": int(monthly.lt(-.01).sum()),
                "best_month": monthly.idxmax(), "best_month_gain_eur": float(monthly.max()),
                "weakest_month": monthly.idxmin(), "weakest_month_gain_eur": float(monthly.min()),
                "corrective_mwh": float(rows.corrective_mwh.sum()), "seconds": float(rows.seconds.sum()),
                "auction_turnover_mwh": float(rows.auction_turnover_mwh.sum()),
                "discharged_mwh": float(rows.discharged_mwh.sum()),
                "afrr_awarded_days": int(rows.reserve_status.eq("awarded").sum()) if "reserve_status" in rows else None,
                "published_control_eur": float(rows.published_control_eur.sum())})
    return pd.DataFrame(output)


def monthly_and_market_cash(data):
    keys = ["mode", "export_first", "variant"]
    columns = [f"cash_{market}" for market in MARKET_CASH_FIELDS]
    monthly = (data.assign(month=data.date.str[:7]).groupby([*keys, "month"], as_index=False)
               .agg(days=("date", "size"), net_eur=("net_eur", "sum"), worst_day_eur=("net_eur", "min"),
                    worst_decile_eur=("net_eur", tail_mean), corrective_mwh=("corrective_mwh", "sum"),
                    seconds=("seconds", "sum")))
    pairs = ["mode", "export_first", "month"]
    control = monthly.loc[monthly.variant.eq("current"), [*pairs, "net_eur"]].rename(columns={"net_eur": "control_eur"})
    monthly = monthly.merge(control, on=pairs, validate="many_to_one")
    monthly["gain_eur"] = monthly.net_eur - monthly.control_eur
    markets = data.groupby(keys, as_index=False)[[*columns, "net_eur"]].sum()
    return monthly, markets.rename(columns=dict(zip(columns, MARKET_CASH_FIELDS, strict=True)))


def performance_by_condition(annual, joint):
    prices = pd.read_csv(ROOT / "prepared" / "da_current_annual.csv", usecols=["date", "price_eur_mwh"])
    spreads = prices.groupby("date").price_eur_mwh.agg(["min", "max"])
    price_band = pd.cut(spreads["max"] - spreads["min"], [0., 50., 100., 200., np.inf], right=False,
                        labels=["Below 50", "50 to under 100", "100 to under 200", "200 or more"])
    # Realized prices label historical conditions after replay. They never enter a bidding decision.
    parts = []
    for data in (annual, joint):
        control = data.loc[data.variant.eq("current"), ["date", "export_first", "net_eur"]]
        paired = data.merge(control.rename(columns={"net_eur": "control_eur"}),
                            on=["date", "export_first"], validate="many_to_one")
        paired["gain_eur"] = paired.net_eur - paired.control_eur
        paired["day_ahead_spread"] = paired.date.map(price_band)
        if paired.day_ahead_spread.isna().any():
            raise ValueError("Every calibration date needs a finite realized day-ahead spread")
        parts.append(paired)
    settings = [(pd.concat(parts, ignore_index=True), "day_ahead_spread")]
    markets = parts[-1].assign(afrr_coverage=np.where(parts[-1].afrr_available, "Eligible", "Unavailable"))
    settings.append((markets, "afrr_coverage"))
    output = []
    for data, condition in settings:
        metrics = (data.groupby(["mode", "export_first", "variant", condition], observed=True, as_index=False)
                   .agg(days=("date", "size"), net_eur=("net_eur", "sum"), gain_eur=("gain_eur", "sum"),
                        worst_decile_eur=("net_eur", tail_mean), control_worst_decile_eur=("control_eur", tail_mean)))
        output.append(metrics.rename(columns={condition: "level"}).assign(condition=condition))
    return pd.concat(output, ignore_index=True)


def main():
    _, _, audit = load_prepared()
    annual = collect("auctions", "2025-11-01", "2026-10-31")
    joint = collect("all_markets", "2026-07-01", "2026-08-31")
    result = pd.concat([summary(annual), summary(joint)], ignore_index=True)
    monthly, markets = monthly_and_market_cash(pd.concat([annual, joint], ignore_index=True))
    conditions = performance_by_condition(annual, joint)
    coverage = joint.loc[joint.variant.eq("current") & ~joint.export_first]
    scores = pd.read_csv(ROOT / "prepared/forecast_scores.csv")
    lines = ["# Forecast calibration study", "", "Status: complete; historical development results only.", "",
        "All calibration comparisons use the original Gurobi backend and require the fixed-forecast control to reproduce. "
        "The fitted trees, two-day horizon, second-day point forecast, "
        "2 MWh recovery allowance, battery limits, fees and risk weight remain fixed. Short-window boundaries share the control's charge.", "",
        "Elapsed seconds include optimization, execution replay and verification. Each activation order reports the time for the shared replay.", "",
        "## Price forecasts", "", "| Market | Calibration | Median MAE EUR/MWh | Q10–Q90 coverage |", "|---|---|---:|---:|"]
    for row in scores.itertuples():
        lines.append(f"| {row.market} | {row.calibration} | {row.median_mae_eur_mwh:.2f} | {100 * row.q10_q90_coverage:.1f}% |")
    for mode, title, dates in (("auctions", "Annual DA + IDA1–3", "1 November 2025–31 October 2026"),
                               ("all_markets", "Combined-market validation", "1 July–31 August 2026")):
        lines += ["", f"## {title}", "", dates + ".", "",
                  "| Variant | Export first | Net EUR | Gain EUR | Gain % | Worst daily EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in result.loc[result["mode"].eq(mode)].itertuples():
            lines.append(f"| {row.variant} | {row.export_first} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | "
                         f"{row.gain_percent:+.4f}% | {row.worst_day_eur:,.2f} | {row.worst_decile_eur:,.2f} | "
                         f"{row.better_months} / {row.worse_months} | {row.seconds:,.1f} |")
    local = result.loc[result["mode"].eq("auctions") & result.variant.eq("current")].iloc[0]
    lines += ["", "## Coverage and settled market cash", "",
        f"In the combined window, {coverage.continuous_available.sum()} dates have verified continuous tapes and "
        f"{coverage.afrr_available.sum()} dates have verified aFRR eligibility. "
        f"Both inputs overlap on {(coverage.continuous_available & coverage.afrr_available).sum()} dates. "
        "The aFRR energy cash uses modeled dispatch and activation. Each order of activation is an alternative replay.", "",
        "[Market cash](forecast-calibration-results-markets.csv) includes the actual modeled protected energy positions, capacity receipts, "
        "activation receipts, imbalance and battery costs. [Monthly results](forecast-calibration-results-monthly.csv) report each paired difference. "
        "The summary CSV records the strongest and weakest months, corrective energy, discharge and auction turnover. "
        "[Market conditions](forecast-calibration-results-conditions.csv) groups outcomes by realized day-ahead spread in EUR/MWh "
        "and aFRR eligibility. The realized spread is a reporting measure used after the replay.", "",
        "## Published control and interpretation", "",
        f"Published annual auction control: EUR {local.published_control_eur:,.2f}. Local frozen control: EUR {local.net_eur:,.2f}. "
        f"Their difference is EUR {local.net_eur - local.published_control_eur:+,.2f}; it is not a forecast-calibration gain.", "",
        f"DA-only local fixed profit: EUR {audit['day_ahead_only_profit']['current']:,.2f}; "
        f"DA-only recent-calibration profit: EUR {audit['day_ahead_only_profit']['recent']:,.2f}.", "",
        "Price coverage measures uncertainty calibration, not profit accuracy. Revised auction quotes require a matched multimarket "
        "hindsight reference before reporting a new capture percentage. No default setting changes automatically from these development dates.", ""]
    path = Path("docs/forecast-calibration-results.md")
    atomic_write(path, "\n".join(lines).encode("utf-8"))
    atomic_write(path.with_suffix(".csv"), result.to_csv(index=False).encode())
    atomic_write(path.with_name(f"{path.stem}-monthly.csv"), monthly.to_csv(index=False).encode())
    atomic_write(path.with_name(f"{path.stem}-markets.csv"), markets.to_csv(index=False).encode())
    atomic_write(path.with_name(f"{path.stem}-conditions.csv"), conditions.to_csv(index=False).encode())
    atomic_write(ROOT / "summary.csv", result.to_csv(index=False).encode())
    print(result[["mode", "variant", "net_eur", "gain_eur", "gain_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
