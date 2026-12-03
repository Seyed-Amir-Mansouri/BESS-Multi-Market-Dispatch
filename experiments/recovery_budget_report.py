"""Report actual recovery-budget profit, downside and combined-market validation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.recovery_budget_study import BUDGETS, PLAN


def tail_mean(values):
    values = np.sort(np.asarray(values, dtype=float))
    weights = np.clip(len(values) * .1 - np.arange(len(values)), 0., 1.)
    return float(weights @ values / weights.sum())


def collect(root, mode, first, last):
    frames, manifests = [], {}
    common = None
    for path in sorted((root / mode).glob("*/daily.csv")):
        manifest_path = path.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        comparable = {key: value for key, value in manifest.items() if key not in ("start", "end")}
        if common is not None and common != comparable:
            raise ValueError("Study blocks use different policies, inputs or code")
        common = comparable
        data = pd.read_csv(path)
        if not data.verified.eq(True).all() or data.duplicated(["date", "budget_mwh", "export_first"]).any():
            raise ValueError("Only unique verified checkpoints may be reported")
        if (data.date.min() != manifest["start"] or data.date.max() > manifest["end"]
                or manifest["mode"] != mode):
            raise ValueError("Checkpoint dates do not match their source manifest")
        frames.append(data)
        manifests[path.parent.name] = {"daily_sha256": fingerprint(path), "manifest_sha256": fingerprint(manifest_path)}
    if not frames:
        raise ValueError(f"No completed {mode} checkpoints")
    for name, digest in common["code"].items():
        if fingerprint(Path(name)) != digest:
            raise ValueError(f"Study source changed: {name}")
    if fingerprint(PLAN) != common["plan_sha256"]:
        raise ValueError("The registered policy changed after replay")
    data = pd.concat(frames, ignore_index=True).sort_values(["date", "budget_mwh", "export_first"])
    if data.duplicated(["date", "budget_mwh", "export_first"]).any():
        raise ValueError("Overlapping study blocks would double-count profit")
    orders = (False,) if mode == "auctions" else (False, True)
    if (set(data.budget_mwh.unique()) != set(BUDGETS)
            or set(data.export_first.unique()) != set(orders) or not data["mode"].eq(mode).all()
            or not np.isfinite(data.net_eur).all()):
        raise ValueError("The checkpoint contains an unregistered or invalid case")
    for budget in BUDGETS:
        for order in orders:
            frame = data.loc[data.budget_mwh.eq(budget) & data.export_first.eq(order)]
            if not pd.DatetimeIndex(pd.to_datetime(frame.date)).equals(pd.date_range(first, last)):
                raise ValueError(f"Incomplete calendar for budget {budget}, activation order {order}")
            if not np.allclose(frame.closing_soc_mwh.to_numpy()[:-1], frame.opening_soc_mwh.to_numpy()[1:], atol=1e-6, rtol=0):
                raise ValueError("Study blocks broke overnight charge handoffs")
    cash_columns = [column for column in data if column.startswith("cash_" if mode == "auctions" else "energy_only_cash_")]
    net = data.net_eur if mode == "auctions" else data.energy_only_net_eur
    if not np.allclose(data[cash_columns].sum(axis=1), net, atol=.02, rtol=0):
        raise ValueError("Reported energy cash does not reconcile")
    if mode == "all_markets" and not data.fully_delivered.eq(True).all():
        raise ValueError("Not every reserve case was fully delivered")
    if mode == "auctions":
        for field in ("cash_DA", "cash_IDA1"):
            spread = data.groupby("date")[field].agg(lambda values: values.max() - values.min())
            if spread.gt(.000001).any():
                raise ValueError("The candidate changed fixed DA or IDA1 cash")
    atomic_write(root / f"{mode}_daily.csv", data.to_csv(index=False).encode())
    return data, {**common, "blocks": manifests}


def summarize(data):
    rows, monthly = [], []
    for order, frame in data.groupby("export_first", sort=True):
        control = frame.loc[frame.budget_mwh.eq(2.)].set_index("date")
        for budget, case in frame.groupby("budget_mwh", sort=True):
            case = case.set_index("date").sort_index()
            if not case.index.equals(control.index):
                raise ValueError("Candidate and control dates differ")
            gain = case.net_eur - control.net_eur
            month_gain = gain.groupby(gain.index.str[:7]).sum()
            net = float(case.net_eur.sum())
            base = float(control.net_eur.sum())
            total_gain = net - base
            if abs(total_gain) < .005:
                total_gain = 0.
            rows.append({"mode": case["mode"].iat[0], "budget_mwh": budget, "export_first": bool(order),
                "days": len(case), "net_eur": net, "gain_eur": total_gain,
                "gain_percent": 100 * total_gain / base, "worst_day_eur": float(case.net_eur.min()),
                "worst_decile_eur": tail_mean(case.net_eur), "losing_days": int(case.net_eur.lt(0).sum()),
                "profitable_months_vs_control": int(month_gain.gt(.01).sum()),
                "worse_months_vs_control": int(month_gain.lt(-.01).sum()),
                "better_days_vs_control": int(gain.gt(.01).sum()), "worse_days_vs_control": int(gain.lt(-.01).sum()),
                "corrective_mwh": float(case.corrective_mwh.sum()),
                "discharged_mwh": float(case.discharged_mwh.sum()),
                "auction_turnover_mwh": float(case.auction_turnover_mwh.sum()),
                "seconds": float(case.seconds.sum()),
                "largest_daily_gain_eur": float(gain.max()), "largest_daily_loss_eur": float(gain.min())})
            for month, values in case.groupby(case.index.str[:7], sort=True):
                monthly.append({"mode": case["mode"].iat[0], "export_first": bool(order), "budget_mwh": budget,
                                "month": month, "net_eur": float(values.net_eur.sum()),
                                "gain_eur": float(month_gain[month])})
    return pd.DataFrame(rows), pd.DataFrame(monthly)


def money(value):
    return f"€{value:,.2f}"


def run(args):
    annual, annual_manifest = collect(args.root, "auctions", "2025-11-01", "2026-10-31")
    joint, joint_manifest = collect(args.root, "all_markets", "2026-07-01", "2026-08-31")
    for key in ("baseline_sha256", "inputs", "plan_sha256", "code", "budgets"):
        if annual_manifest[key] != joint_manifest[key]:
            raise ValueError("Annual and combined-market tests do not share the same policy and source inputs")
    summary, monthly = summarize(annual)
    combined, combined_monthly = summarize(joint)
    all_summary = pd.concat([summary, combined], ignore_index=True)
    all_monthly = pd.concat([monthly, combined_monthly], ignore_index=True)
    atomic_write(args.root / "summary.csv", all_summary.to_csv(index=False).encode())
    atomic_write(args.root / "monthly.csv", all_monthly.to_csv(index=False).encode())
    current = summary.loc[summary.budget_mwh.eq(2.)].iloc[0]
    candidates = summary.loc[summary.budget_mwh.ne(2.)]
    best = candidates.sort_values("gain_eur", ascending=False).iloc[0]
    paired = combined.loc[combined.budget_mwh.eq(best.budget_mwh)]
    cash = annual.groupby("budget_mwh")[[column for column in annual if column.startswith("cash_")]].sum()
    cash_rows = [{"market": market, "control_eur": float(cash.loc[2., f"cash_{market}"]),
                  "four_mwh_change_eur": float(cash.loc[4., f"cash_{market}"] - cash.loc[2., f"cash_{market}"]),
                  "six_mwh_change_eur": float(cash.loc[6., f"cash_{market}"] - cash.loc[2., f"cash_{market}"])}
                 for market in ("DA", "IDA1", "IDA2", "IDA3", "Imbalance", "Battery costs")]
    lines = ["# Recovery budget study", "", "Status: complete. These are actual forecast-driven trading replays, not hindsight diagnostics.", "",
        "The two-day DA schedule, overnight charge targets, forecasts, quote prices, liquidity caps, fees and risk weight were held fixed. "
        "IDA1 retains its 2 MWh protection. The 4 and 6 MWh variants expand the recovery budget for later unreserved trading; "
        "awarded reserve retains its original protection and activation checks. Closing charge is restored every day.", "",
        "## Full-year DA + IDA1–3", "", "Delivery dates: 1 November 2025–31 October 2026; 365 days.", "",
        "| Late recovery budget | Net profit | Gain vs current | Gain % | Worst day | Worst-decile daily average | Better / worse months |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.budget_mwh:g} MWh | {money(row.net_eur)} | {money(row.gain_eur)} | {row.gain_percent:+.4f}% | "
                     f"{money(row.worst_day_eur)} | {money(row.worst_decile_eur)} | {row.profitable_months_vs_control} / {row.worse_months_vs_control} |")
    old = pd.read_csv("runs/two_day_results/comparison.csv")
    old_auctions = old.loc[old.markets.eq("Day-ahead + IDA1-3")].iloc[0]
    if abs(current.net_eur - old_auctions.two_day_eur) > .02:
        raise ValueError("The annual control differs from the previously reported two-day model")
    lines += ["", "## Comparison with the earlier one-day and two-day models", "",
              "| Model | Annual DA + IDA1–3 net profit | Difference vs previous two-day model |", "|---|---:|---:|",
              f"| Previous one-day model | {money(old_auctions.one_day_eur)} | {money(old_auctions.one_day_eur - current.net_eur)} |",
              f"| Previous two-day model, 2 MWh budget | {money(current.net_eur)} | — |"]
    for row in candidates.itertuples():
        lines.append(f"| Two-day candidate, {row.budget_mwh:g} MWh late budget | {money(row.net_eur)} | {money(row.gain_eur)} |")
    lines += ["", "The previous perfect-foresight benchmark used a 2 MWh stage tolerance. "
              "A broader policy requires a newly matched reference before claiming an improved perfect-foresight capture percentage. "
              "The profit changes above are direct paired policy comparisons and include actual modeled recovery costs.", "",
              "## Annual cash changes by market", "",
              "These are changes in cash attribution within the complete strategy, not independent market performance percentages.", "",
              "| Market or cost | Current cash | Change with 4 MWh | Change with 6 MWh |", "|---|---:|---:|---:|"]
    for row in cash_rows:
        lines.append(f"| {row['market']} | {money(row['control_eur'])} | {money(row['four_mwh_change_eur'])} | {money(row['six_mwh_change_eur'])} |")
    available = joint.loc[joint.budget_mwh.eq(2.) & ~joint.export_first]
    lines += ["",
              "## Combined-market validation", "", "Delivery dates: 1 July–31 August 2026; 62 days. "
              "DA, IDA1–3, continuous and aFRR participate on the same verified dates as the control. "
              f"Continuous is available on {int(available.continuous_available.sum())} dates and aFRR on {int(available.afrr_available.sum())}. "
              "Both within-quarter activation orders are reported separately.", "",
              "| Budget | Export-first activation | Net profit | Gain vs current | Gain % | Worst-decile daily average | Better / worse days |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for row in combined.itertuples():
        lines.append(f"| {row.budget_mwh:g} MWh | {row.export_first} | {money(row.net_eur)} | {money(row.gain_eur)} | "
                     f"{row.gain_percent:+.4f}% | {money(row.worst_decile_eur)} | {row.better_days_vs_control} / {row.worse_days_vs_control} |")
    pivot = joint.loc[~joint.export_first].pivot(index="date", columns="budget_mwh", values="net_eur")
    joint_gain = pivot[best.budget_mwh] - pivot[2.]
    changed = joint_gain.loc[joint_gain.abs().gt(.01)]
    eligibility = available.set_index("date").afrr_available
    lines += ["", f"The strongest annual candidate changed combined-market profit on {len(changed)} of 62 dates. "
              f"Its net change on aFRR-eligible dates was {money(float(joint_gain.loc[eligibility].sum()))}."]
    if len(changed) <= 5 and len(changed):
        lines += ["", "Dates with a material net change: " + "; ".join(f"{date}: {money(value)}" for date, value in changed.items()) + "."]
    lines += ["", "## Recovery and turnover", "",
              "| Annual auction variant | Corrective energy | Discharged energy | Auction turnover | Replay and audit seconds |",
              "|---|---:|---:|---:|---:|"]
    for row in summary.itertuples():
        lines.append(f"| {row.budget_mwh:g} MWh | {row.corrective_mwh:,.2f} MWh | {row.discharged_mwh:,.2f} MWh | "
                     f"{row.auction_turnover_mwh:,.2f} MWh | {row.seconds:,.1f} |")
    lines += ["", "The combined-market energy-path corrective MWh and turnover exclude activation-induced recovery. "
              "Their field names and metric scope distinguish these from the separately verified reserve-inclusive net profit. "
              "Candidate timing includes the extra constrained IDA1 solve used to keep its original policy fixed. "
              "Timing is measured under concurrent historical replay and is not a production latency estimate.", "",
              "## Decision", "", f"The strongest annual candidate was {best.budget_mwh:g} MWh, with a paired change of "
              f"{money(best.gain_eur)} ({best.gain_percent:+.4f}%). Its combined-market changes were "
              f"{money(paired.gain_eur.min())} to {money(paired.gain_eur.max())} across the two activation orders."]
    if best.gain_eur <= .01 or paired.gain_eur.min() <= .01 or best.worse_months_vs_control > best.profitable_months_vs_control:
        decision = "The recovery-budget hypothesis did not establish a consistent improvement. Keep the 2 MWh default."
    else:
        decision = "The candidate improved these historical tests, but these development dates do not establish an unseen-period improvement. Keep the 2 MWh default pending that evaluation."
    lines += ["", decision, "", "The next development target is forecast calibration and the economic value of accepted fills. "
              "The previous diagnostic found only 54.5% coverage for the nominal 80% DA price interval. "
              "Recalibration must use information published before each decision and be judged by net profit and downside, not price error alone.", "",
              "## Reproduction", "", "The registered policy is `docs/recovery-budget-plan.json`. "
              "Each replay block has an input/code manifest and complete-date checkpoints under `runs/recovery_budget_study/`. "
              "Annual and combined-market calendars, charge handoffs, energy cash and reserve delivery are verified before aggregation.", "",
              "```powershell", ".\\.venv\\Scripts\\python.exe -m experiments.recovery_budget_report", "```", ""]
    lines += ["For a fresh replay in a separate output directory:", "", "```powershell",
              ".\\.venv\\Scripts\\python.exe -m experiments.recovery_budget_study --output runs/recovery_budget_reproduction/auctions/annual --resume",
              ".\\.venv\\Scripts\\python.exe -m experiments.recovery_budget_study --mode all_markets --start 2026-07-01 --end 2026-08-31 --output runs/recovery_budget_reproduction/all_markets/summer --resume",
              ".\\.venv\\Scripts\\python.exe -m experiments.recovery_budget_report --root runs/recovery_budget_reproduction --output docs/recovery-budget-reproduction.md",
              "```", ""]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write(args.output, "\n".join(lines).encode("utf-8"))
    atomic_write(args.output.with_suffix(".csv"), all_summary.to_csv(index=False).encode())
    atomic_write(args.output.with_name(args.output.stem + "-monthly.csv"), all_monthly.to_csv(index=False).encode())
    atomic_write(args.output.with_name(args.output.stem + "-markets.csv"), pd.DataFrame(cash_rows).to_csv(index=False).encode())
    write_json(args.root / "report.json", {"annual_days": 365, "joint_days": 62, "default_changed": False,
        "best_annual_budget_mwh": float(best.budget_mwh), "best_annual_gain_eur": float(best.gain_eur),
        "best_annual_gain_percent": float(best.gain_percent), "joint_gain_eur": paired.gain_eur.to_list(),
        "decision": decision, "annual_manifest": annual_manifest, "joint_manifest": joint_manifest,
        "report_sha256": fingerprint(args.output)})
    print(all_summary[["mode", "budget_mwh", "export_first", "net_eur", "gain_eur", "gain_percent"]].to_string(index=False))
    print(decision)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/recovery_budget_study"))
    parser.add_argument("--output", type=Path, default=Path("docs/recovery-budget-results.md"))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
