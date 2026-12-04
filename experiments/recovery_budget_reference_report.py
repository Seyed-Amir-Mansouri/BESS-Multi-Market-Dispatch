"""Summarize complete registered recovery-budget hindsight comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.omie import atomic_write
from experiments.recovery_budget_reference import registered_replay
from experiments.recovery_budget_report import tail_mean
from experiments.recovery_budget_study import BUDGETS, PLAN


def load_blocks(root):
    scopes = {}
    for path in sorted(root.glob("*/report.json")):
        report = json.loads(path.read_bytes())
        manifest_path = path.with_name("manifest.json")
        daily_path = path.with_name("daily.csv")
        for artifact, key in ((manifest_path, "manifest_sha256"), (daily_path, "daily_sha256")):
            if fingerprint(artifact) != report[key]:
                raise ValueError(f"Reference artifact differs from its report: {artifact}")
        manifest = json.loads(manifest_path.read_bytes())
        if any(manifest[key] != report[key] for key in ("mode", "export_first", "dates")):
            raise ValueError(f"Reference block and report disagree: {path}")
        dates = pd.date_range(*manifest["dates"]).strftime("%Y-%m-%d")
        rows = pd.read_csv(daily_path).set_index(["date", "budget_mwh"]).sort_index()
        expected = pd.MultiIndex.from_product([dates, BUDGETS], names=rows.index.names)
        if not rows.index.equals(expected) or report["days"] != len(dates):
            raise ValueError(f"Incomplete or repeated dates in reference block: {path}")
        signature = {key: value for key, value in manifest.items() if key != "dates"}
        scopes.setdefault((manifest["mode"], manifest["export_first"]), []).append((signature, rows))
    return scopes


def summarize(dates, order, mode, blocks, replay):
    signature = blocks[0][0]
    if any(source != signature for source, _ in blocks):
        raise ValueError("Compare blocks with the same model, solve limit and verified input files")
    rows = pd.concat([frame for _, frame in blocks], verify_integrity=True).sort_index()
    replay = replay.loc[replay.export_first.eq(order)].set_index(["date", "budget_mwh"])
    numeric = ["strategy_eur", "hindsight_feasible_eur", "hindsight_upper_eur", "opening_soc_mwh",
               "closing_soc_mwh", "solve_seconds", "shared_daily_build_seconds"]
    if (not rows.index.equals(replay.index) or not np.isfinite(rows[numeric].to_numpy()).all()
            or not np.allclose(rows.strategy_eur, replay.net_eur, atol=.02, rtol=0)
            or not np.allclose(rows.opening_soc_mwh, replay.opening_soc_mwh, atol=1e-6, rtol=0)
            or not np.allclose(rows.closing_soc_mwh, replay.closing_soc_mwh, atol=1e-6, rtol=0)):
        raise ValueError("The reference must cover the exact replay calendar, net cash and charge targets")
    upper = rows.hindsight_upper_eur.unstack().iloc[:, ::-1].cummin(axis=1).iloc[:, ::-1]
    feasible = rows.hindsight_feasible_eur.unstack()
    if (upper < feasible - .02).any(axis=None) or not (feasible.diff(axis=1).iloc[:, 1:] >= -.02).all(axis=None):
        raise ValueError("The nested action sets have inconsistent hindsight bounds")
    control = rows.xs(2., level="budget_mwh").strategy_eur
    result = []
    for budget in BUDGETS:
        frame = rows.xs(budget, level="budget_mwh")
        profit, floor = frame.strategy_eur.sum(), feasible[budget].sum()
        ceiling = np.maximum(upper[budget], feasible[budget]).sum()
        if not 0 < profit <= floor + .02 or ceiling < floor:
            raise ValueError("The reference must cover the verified strategy profit")
        monthly = (frame.strategy_eur - control).groupby(frame.index.str[:7]).sum()
        result.append({"mode": mode, "export_first": order, "budget_mwh": budget, "first_date": dates[0],
                       "last_date": dates[1], "days": len(frame), "reserve_eligible_days": int(frame.afrr_available.sum()),
                       "strategy_eur": profit, "gain_vs_control_eur": profit - control.sum(),
                       "hindsight_floor_eur": floor, "hindsight_ceiling_eur": ceiling,
                       "gap_low_eur": max(0., floor - profit), "gap_high_eur": ceiling - profit,
                       "capture_low_pct": 100 * profit / ceiling, "capture_high_pct": 100 * profit / floor,
                       "better_months": int(monthly.gt(.01).sum()), "worse_months": int(monthly.lt(-.01).sum()),
                       "worst_day_eur": frame.strategy_eur.min(), "worst_decile_eur": tail_mean(frame.strategy_eur),
                       "losing_days": int(frame.strategy_eur.lt(0.).sum()),
                       "replay_seconds": replay.xs(budget, level="budget_mwh").seconds.sum(),
                       "reference_solve_seconds": frame.solve_seconds.sum(),
                       "reference_shared_build_seconds": frame.shared_daily_build_seconds.sum(),
                       "solver_limit_seconds_per_branch": signature["seconds"]})
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blocks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    plan = json.loads(PLAN.read_bytes())
    scopes = load_blocks(args.blocks)
    expected_orders = {"auctions": (False,), "all_markets": (False, True)}
    if set(scopes) != {(mode, order) for mode, orders in expected_orders.items() for order in orders}:
        raise ValueError("Expected the annual auctions and both combined-market activation orders")
    result = []
    for mode, orders in expected_orders.items():
        dates = plan["annual_dates" if mode == "auctions" else "joint_validation_dates"]
        replay, evidence = registered_replay(mode, dates)
        for order in orders:
            blocks = scopes[(mode, order)]
            if any(signature["replay"] != evidence["blocks"] or signature["market_inputs"] != evidence["inputs"]
                   for signature, _ in blocks):
                raise ValueError("Reference and policy cash must use the same verified replay inputs")
            result.extend(summarize(dates, order, mode, blocks, replay))
    atomic_write(args.output, pd.DataFrame(result).to_csv(index=False, float_format="%.6f", lineterminator="\n").encode())


if __name__ == "__main__":
    main()
