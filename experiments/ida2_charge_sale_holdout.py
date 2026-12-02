"""Validate the frozen IDA2 rule that preserves likely sales against scheduled imports."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths, recovery_index
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import policy_fingerprint, write_json
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_limit_review import LIKELY, PROTECT_FILL_PROBABILITY, SIZE, bid_options, charge_sales
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states


DEVELOPMENT = (START, DESIGN_END)
STRESS_WINDOWS = (("2026-11-01", "2026-11-23"), ("2026-11-24", "2026-11-29"))
FILL_SEED, BUYBACK_SEED = 173, 643


def settings(solver):
    source = Path(__file__)
    dependencies = (source, *(source.with_name(name) for name in (
        "ida2_limit_review.py", "ida2_replacement_repricing.py", "ida2_recourse.py", "ida2_recovery_risk.py",
        "ida2_recovery_search.py", "ida2_buyback_guard.py", "ida2_paired_cycles.py", "ida2_curve_replay.py",
        "ida2_dispatch_study.py", "auction_timing_carry.py", "auction_timing_confidence.py",
    )))
    code = "\0".join(path.read_text(encoding="utf-8") for path in dependencies)
    return {"development_dates": list(DEVELOPMENT), "policy": LIKELY, "solver": solver,
            "paths": PATHS, "seeds": [FILL_SEED, BUYBACK_SEED], "protection_probability": PROTECT_FILL_PROBABILITY,
            "minimum_gain_eur": MIN_GAIN_EUR, "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH,
            "code_sha256": sha256((code + "\0" + policy_fingerprint()).encode()).hexdigest()}


def review_orders(study, timeline, position, battery, original, stage, later, draws, pool):
    offered, limits = original
    recovery = recovery_index(timeline)
    if not np.any(offered):
        return original, {"projected_gain_eur": 0., "protected_sales": 0, "changed_quarters": 0}
    eligible = np.arange(len(timeline))
    fills, _ = project_joint_fills(ROOT, eligible, offered, limits, draws[ROOT], study.costs, study.auction)
    protected = charge_sales(offered, position, recovery) & (np.mean(fills > 0., axis=0) >= PROTECT_FILL_PROBABILITY)
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()[None, recovery:]
    rates = anchor - premium[1], anchor + premium[0]
    context = SimpleNamespace(position=position, timeline=timeline)
    cache = {}

    def project(order, quote):
        state = half_response_states(study, context, battery, stage, later, draws, pool, recovery, order, quote, cache)
        return half_response_paths(*state, *rates), np.abs(state[3]).sum(axis=1).mean()

    original_cash, original_recovery = project(*original)
    best, best_score = original, MIN_GAIN_EUR
    for kind, _, proposal, quote in bid_options(offered, limits, stage[1], study.auction):
        if kind != SIZE or np.any(proposal[protected] < offered[protected] - 1e-8):
            continue
        cash, volume = project(proposal, quote)
        if volume > original_recovery + MAX_EXTRA_RECOVERY_MWH + 1e-8:
            continue
        gain = risk_adjusted_gain(cash - original_cash, np.ones(1), study.settings["risk_weight"])
        if gain > best_score:
            best, best_score = (proposal, quote), gain
    count = int(np.count_nonzero(best[0] != offered))
    return best, {"projected_gain_eur": best_score if count else 0., "protected_sales": int(protected.sum()), "changed_quarters": count}


def development_check(args, study, daily, metrics):
    reference = args.development_reference
    report = read_json(reference / "summary.json")
    if (report["dates"] != list(DEVELOPMENT) or not report["protect_charge_sales"]
            or report["fixed_replay_sha256"] != fingerprint(args.control_replay / "daily.csv")
            or any(report[key] != value for key, value in study.contract.items())):
        raise ValueError("The archived development comparison must use the same reference and market inputs")
    choices = pd.read_csv(reference / "choices.csv").query("information == @LIKELY").set_index("date")["settled_gain_eur"]
    paired = daily.pivot(index="date", columns="policy", values="net_eur")
    np.testing.assert_allclose(paired[LIKELY] - paired[CONTROL], choices.reindex(paired.index, fill_value=0.), atol=.002, rtol=0.)
    if any(v <= .02 for v in metrics["monthly_gain_vs_fixed_eur"].values()) or metrics["worst_days_change_vs_fixed_eur"] < 0.:
        raise ValueError("Advance only after gains in both development months and stable downside")


def run(args):
    window = args.start, args.end
    development = window == DEVELOPMENT
    frozen = settings(args.solver)
    if development:
        if args.development_reference is None:
            raise ValueError("Supply the archived development comparison before freezing the policy")
    elif (window not in (PRIMARY_DATES, *STRESS_WINDOWS) or args.benchmark is None or read_json(args.selection)["settings"] != frozen):
        raise ValueError("Supply the frozen policy and matched benchmark for a registered evaluation window")
    study = load_study(args)
    control = read_control(study, args.control_replay)
    history, forwards, history_audit = recourse_inputs(replace(study, dates=pd.date_range(START, study.dates[-1])))
    decisions = []

    def options(_policy, day, _i, stage):
        later = forwards.get(day)
        fallback = {"auction_scenario_policy": auction_paths}
        if stage[2] is None or later is None or later[2] is None:
            return fallback
        gate = stage[0]["gate"].iat[0]
        if not later[0]["gate"].eq(gate).all() or "ida2_known_spread" in later[0]:
            raise ValueError("The IDA3 forecast must be available before IDA2")
        stages = {ROOT: stage, LATER: later}
        draws = draw_paths(history, stages, ROOT, PATHS, seed_offset=FILL_SEED)
        if draws is None:
            return fallback
        pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=BUYBACK_SEED)[LATER]
        row = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=row["opening_soc_mwh"], terminal_soc_mwh=row["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            order, audit = review_orders(study, delivery, position, battery, (offered, limits), stage, later, draws, pool)
            decisions.append({"date": day.date().isoformat(), **audit})
            return order

        return {**fallback, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, control, (LIKELY,), options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    if development:
        development_check(args, study, daily, metrics[LIKELY])
        write_json(args.selection, {"settings": frozen, "development": metrics[LIKELY],
                                   "development_choices_sha256": fingerprint(args.development_reference / "choices.csv")})
    write_json(args.output / "replay.json", {**study.contract, "dates": list(window), "days": len(study.dates),
               "results": metrics, "selection": frozen, "perfect_foresight_eur": bounds,
               "targets": target_checks(metrics[LIKELY]) if window == PRIMARY_DATES else {},
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"),
               "forecast_audit": {**audit, "joint_history": history_audit}})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    result = metrics[LIKELY]
    print(f"Gain vs fixed: {result['gain_vs_fixed_eur']:+.2f} EUR; weakest days: {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "selection", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("development-reference", "benchmark", *MARKET_INPUT_DEFAULTS):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
