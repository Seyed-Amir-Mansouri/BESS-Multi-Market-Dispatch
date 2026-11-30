"""Freeze auction rules on development dates and score them against linked hindsight."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_evening_rule_study import CONTROL
from .auction_gate_diagnosis import load_control
from .intraday_rule_study import MARKETS
from .omie import atomic_write


def read_results(folders):
    audits = [json.loads((folder / "study.json").read_text(encoding="utf-8")) for folder in folders]
    days = [day for audit in audits for day in audit.pop("dates")]
    if (not days or days != pd.date_range(days[0], days[-1]).strftime("%Y-%m-%d").tolist()
            or any(audit != audits[0] for audit in audits)):
        raise ValueError("Supply contiguous replay folders in chronological order with matching settings")
    audit = audits[0]
    data = pd.concat([pd.read_csv(folder / "daily.csv") for folder in folders], ignore_index=True)
    expected = pd.MultiIndex.from_product([days, audit["rules"]], names=["date", "policy"])
    if not data.set_index(["date", "policy"]).index.equals(expected) or not np.isfinite(data.select_dtypes("number")).all().all():
        raise ValueError("The paired ledger must contain exactly one finite observation per day and policy")
    return days, audit, data


def summarize(data, benchmark=None):
    base = data.loc[data["policy"].eq(CONTROL)].set_index("date")
    weights = np.clip(.1 * len(base) - np.arange(len(base)), 0, 1)
    results = {}
    for name, rows in data.groupby("policy", sort=False):
        rows = rows.set_index("date")
        gain = rows["net_eur"] - base["net_eur"]
        monthly = gain.groupby(gain.index.str[:7]).sum()
        net = rows["net_eur"].sum()
        results[name] = {"net_profit_eur": float(net), "gain_eur": float(gain.sum()),
                         "worst_10pct_cash_eur": float(weights @ np.sort(rows["net_eur"]) / weights.sum()),
                         "worst_10pct_inventory_adjusted_eur": float(weights @ np.sort(rows["net_with_inventory_eur"]) / weights.sum()),
                         "monthly_gain_eur": monthly.to_dict(), "positive_months": int(monthly.gt(.02).sum()),
                         "better_days": int(gain.gt(.02).sum()), "worse_days": int(gain.lt(-.02).sum()),
                         **rows[["ida2_filled_mwh", "ida3_filled_mwh", "recovery_mwh"]].sum().to_dict()}
        if benchmark is not None:
            results[name]["gap_percent"] = [100 * (1 - net / bound) for bound in benchmark]
    return results


def select(args):
    days, audit, data = read_results(args.development)
    results = summarize(data)
    rules = audit["rules"]
    chosen = {}
    for market in MARKETS:
        eligible = [name for name, levels in rules.items() if set(levels) == {market}]
        if eligible:
            best = max(eligible, key=lambda name: (results[name]["gain_eur"], results[name]["worst_10pct_cash_eur"]))
            chosen[best] = rules[best]
    if not chosen:
        raise ValueError("Development requires at least one single-market rule")
    primary = max(chosen, key=lambda name: results[name]["gain_eur"])
    if results[primary]["gain_eur"] <= .02:
        primary = CONTROL
    if len(chosen) == 2:
        chosen["combined"] = {market: config for rule in chosen.values() for market, config in rule.items()}
    report = {"dates": [days[0], days[-1]], "days": len(days), "primary": primary,
              "frozen_rules": chosen, "results": results, **audit}
    atomic_write(args.output / "frozen_rules.json", json.dumps(chosen, indent=2, allow_nan=False).encode())
    atomic_write(args.output / "selection.json", json.dumps(report, indent=2, allow_nan=False).encode())


def benchmark_bounds(path, settings, audit, base, control, policies):
    settings = settings.get("benchmark_audit", [settings])
    declared_days = [day for item in settings
                     for day in pd.date_range(item["first"], item["last"]).strftime("%Y-%m-%d")]
    blocks = pd.read_csv(path)
    if (declared_days != base.index.tolist() or any(item["market_inputs_sha256"] != audit["market_inputs_sha256"]
            or item["bounds_mwh"] != audit["overnight_bounds_mwh"] for item in settings)):
        raise ValueError("Hindsight must use the same archive, charge bounds and dates")
    closing = blocks[["closing_soc_mwh", "closing_mark_eur_mwh"]].to_numpy()[:-1]
    opening = blocks[["opening_soc_mwh", "opening_mark_eur_mwh"]].to_numpy()[1:]
    if not np.isfinite([closing, opening]).all() or not np.allclose(closing, opening, atol=1e-6, rtol=0):
        raise ValueError("Hindsight blocks must carry the same charge and cancel inventory prices at every cut")
    days = []
    for block in blocks.itertuples(index=False):
        days.extend(pd.date_range(block.first, block.last).strftime("%Y-%m-%d"))
        window = base.loc[block.first:block.last]
        start, stop = pd.Timestamp(block.first), pd.Timestamp(block.last)
        if (not len(window) or abs(window["net_eur"].sum() - block.strategy_eur) > .02
                or abs(control.at[start, "opening_soc_mwh"] - block.opening_soc_mwh) > 1e-6
                or abs(control.at[stop, "closing_soc_mwh"] - block.closing_soc_mwh) > 1e-6):
            raise ValueError("Hindsight must use the verified control's charge at each block boundary")
        prices = [block.opening_mark_eur_mwh, block.closing_mark_eur_mwh]
        opening, closing = np.nan_to_num(prices, nan=0.)
        mark = closing * block.closing_soc_mwh - opening * block.opening_soc_mwh
        earned = policies.loc[block.first:block.last].sum()
        if (earned + mark > block.priced_upper_eur + .02).any():
            raise ValueError(f"The priced hindsight bound excludes a policy in the block starting {block.first}")
    if days != base.index.tolist():
        raise ValueError("Hindsight blocks must cover exactly the matched evaluation dates")
    low, high = (float(blocks[key].sum()) for key in ("hindsight_feasible_eur", "priced_upper_eur"))
    if not 0 < low <= high + .02:
        raise ValueError("Hindsight bounds must form a positive, ordered range")
    return [low, high]


def score(args):
    days, audit, data = read_results(args.evaluation)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if (selection["dates"][-1] >= days[0] or audit["rules"] != {CONTROL: {}, **selection["frozen_rules"]}
            or any(audit[key] != selection[key] for key in ("markets", "overnight_bounds_mwh"))):
        raise ValueError("Evaluate the frozen rules on strictly later dates with the same market and charge limits")
    control, _ = load_control(args.control)
    base = data.loc[data["policy"].eq(CONTROL)].set_index("date")
    known = control.loc[base.index, ["net_eur", "net_with_inventory_eur"]]
    np.testing.assert_allclose(base[known.columns], known, atol=.02, rtol=0)
    settings = json.loads(args.benchmark_settings.read_text(encoding="utf-8"))
    policies = data.pivot(index="date", columns="policy", values="net_eur")
    benchmark = benchmark_bounds(args.benchmark_blocks, settings, audit, base, control, policies)
    results = summarize(data, benchmark)
    if any(row["net_profit_eur"] > benchmark[1] + .02 for row in results.values()):
        raise ValueError("The benchmark excludes at least one evaluated policy")
    report = {"dates": [days[0], days[-1]], "days": len(days), "primary": selection["primary"],
              "development_dates": selection["dates"],
              "perfect_foresight_eur": benchmark, "results": results, **audit}
    atomic_write(args.output / "auction_rule_comparison.json", json.dumps(report, indent=2, allow_nan=False).encode())
    atomic_write(args.output / "evaluation_daily.csv", data.to_csv(index=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    choose, compare = sub.add_parser("select"), sub.add_parser("score")
    choose.add_argument("--development", type=Path, nargs="+", required=True)
    compare.add_argument("--evaluation", type=Path, nargs="+", required=True)
    for key in ("selection", "control", "benchmark-blocks", "benchmark-settings"):
        compare.add_argument(f"--{key}", type=Path, required=True)
    for command in (choose, compare):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    (select if args.mode == "select" else score)(args)


if __name__ == "__main__":
    main()
