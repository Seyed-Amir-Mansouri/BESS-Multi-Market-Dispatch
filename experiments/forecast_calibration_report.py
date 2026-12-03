"""Summarize paired local-solver calibration replays after both windows finish."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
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
        frames.append(pd.read_csv(path))
    if not frames:
        raise ValueError(f"The {mode} replays have not completed")
    data = pd.concat(frames, ignore_index=True).sort_values(["date", "variant", "export_first"])
    if (data.duplicated(["date", "variant", "export_first"]).any() or not data.verified.eq(True).all()
            or set(data.variant.unique()) != set(VARIANTS) or not np.isfinite(data.net_eur).all()):
        raise ValueError("Only unique verified registered variants may be reported")
    orders = (False,) if mode == "auctions" else (False, True)
    for (variant, order), rows in data.groupby(["variant", "export_first"]):
        if order not in orders or not pd.DatetimeIndex(pd.to_datetime(rows.date)).equals(pd.date_range(first, last)):
            raise ValueError(f"The {variant} calibration calendar is incomplete")
        if not np.allclose(rows.closing_soc_mwh.to_numpy()[:-1], rows.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0):
            raise ValueError("The calibration replay broke overnight charge handoffs")
    if data.groupby(["variant", "export_first"]).ngroups != len(VARIANTS) * len(orders):
        raise ValueError("A calibration activation-order case is missing")
    control = data.loc[data.variant.eq("current") & ~data.export_first]
    for variant, rows in data.loc[~data.export_first].groupby("variant"):
        if (abs(rows.opening_soc_mwh.iat[0] - control.opening_soc_mwh.iat[0]) > 1e-6
                or abs(rows.closing_soc_mwh.iat[-1] - control.closing_soc_mwh.iat[-1]) > 1e-6):
            raise ValueError(f"The {variant} window does not share the control's boundary inventory")
    prefix = "cash_" if mode == "auctions" else "energy_only_cash_"
    columns = [column for column in data if column.startswith(prefix)]
    net = data.net_eur if mode == "auctions" else data.energy_only_net_eur
    if not np.allclose(data[columns].sum(axis=1), net, atol=.02, rtol=0):
        raise ValueError("The calibration cash ledger does not reconcile")
    if mode == "all_markets" and not data.fully_delivered.eq(True).all():
        raise ValueError("A reserve case was not fully delivered")
    return data


def summary(data):
    output = []
    for order, frame in data.groupby("export_first", sort=True):
        control = frame.loc[frame.variant.eq("current")].set_index("date").sort_index()
        for variant, rows in frame.groupby("variant", sort=False):
            rows = rows.set_index("date").sort_index()
            gains = rows.net_eur - control.net_eur
            monthly = gains.groupby(gains.index.str[:7]).sum()
            output.append({"mode": rows["mode"].iat[0], "variant": variant, "export_first": bool(order),
                "days": len(rows), "net_eur": float(rows.net_eur.sum()), "gain_eur": float(gains.sum()),
                "gain_percent": 100 * float(gains.sum()) / float(control.net_eur.sum()),
                "worst_day_eur": float(rows.net_eur.min()), "worst_decile_eur": tail_mean(rows.net_eur),
                "better_months": int(monthly.gt(.01).sum()), "worse_months": int(monthly.lt(-.01).sum()),
                "corrective_mwh": float(rows.corrective_mwh.sum()), "seconds": float(rows.seconds.sum()),
                "published_control_eur": float(rows.published_control_eur.sum())})
    return pd.DataFrame(output)


def main():
    _, _, audit = load_prepared()
    annual = collect("auctions", "2025-11-01", "2026-10-31")
    joint = collect("all_markets", "2026-07-01", "2026-08-31")
    result = pd.concat([summary(annual), summary(joint)], ignore_index=True)
    scores = pd.read_csv(ROOT / "prepared/forecast_scores.csv")
    lines = ["# Forecast calibration study", "", "Status: complete; historical development results only.", "",
        "All calibration comparisons use the same local HiGHS backend. Published Gurobi results are reported separately; "
        "solver-related differences are not attributed to calibration. The fitted trees, two-day horizon, second-day point forecast, "
        "2 MWh recovery allowance, battery limits, fees and risk weight remain fixed. Short-window boundaries share the local control's charge.", "",
        "## Price forecasts", "", "| Market | Calibration | Median MAE EUR/MWh | Q10–Q90 coverage |", "|---|---|---:|---:|"]
    for row in scores.itertuples():
        lines.append(f"| {row.market} | {row.calibration} | {row.median_mae_eur_mwh:.2f} | {100 * row.q10_q90_coverage:.1f}% |")
    for mode, title, dates in (("auctions", "Annual DA + IDA1–3", "1 November 2025–31 October 2026"),
                               ("all_markets", "Combined-market validation", "1 July–31 August 2026")):
        lines += ["", f"## {title}", "", dates + ".", "",
                  "| Variant | Export first | Net EUR | Gain EUR | Gain % | Worst-decile daily EUR | Better / worse months |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for row in result.loc[result["mode"].eq(mode)].itertuples():
            lines.append(f"| {row.variant} | {row.export_first} | {row.net_eur:,.2f} | {row.gain_eur:+,.2f} | "
                         f"{row.gain_percent:+.4f}% | {row.worst_decile_eur:,.2f} | {row.better_months} / {row.worse_months} |")
    local = result.loc[result["mode"].eq("auctions") & result.variant.eq("current")].iloc[0]
    lines += ["", "## Published control and interpretation", "",
        f"Published annual auction control: EUR {local.published_control_eur:,.2f}. Local frozen control: EUR {local.net_eur:,.2f}. "
        f"Their difference is EUR {local.net_eur - local.published_control_eur:+,.2f}; it is not a forecast-calibration gain.", "",
        f"DA-only local fixed profit: EUR {audit['day_ahead_only_profit']['current']:,.2f}; "
        f"DA-only recent-calibration profit: EUR {audit['day_ahead_only_profit']['recent']:,.2f}.", "",
        "Price coverage measures uncertainty calibration, not profit accuracy. Revised auction quotes require a matched multimarket "
        "hindsight reference before reporting a new capture percentage. No default setting changes automatically from these development dates.", ""]
    path = Path("docs/forecast-calibration-results.md")
    atomic_write(path, "\n".join(lines).encode("utf-8"))
    atomic_write(path.with_suffix(".csv"), result.to_csv(index=False).encode())
    atomic_write(ROOT / "summary.csv", result.to_csv(index=False).encode())
    print(result[["mode", "variant", "net_eur", "gain_eur", "gain_percent"]].to_string(index=False))


if __name__ == "__main__":
    main()
