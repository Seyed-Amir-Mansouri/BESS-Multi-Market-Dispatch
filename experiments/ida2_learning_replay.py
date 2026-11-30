"""Replay bid-level IDA2 learning under the fixed four-auction reference."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_bid_trim import TRIM_RULES, trim_hooks, trim_models
from experiments.ida2_dispatch_study import check_earlier_auctions, code_fingerprint as reference_fingerprint, day_plan
from experiments.ida2_market_prints import PRINT_RULES, earlier_prints, print_hooks
from experiments.ida2_oracle_priority import ORACLE_RULES, fitted_rankers, oracle_hooks
from experiments.ida2_pair_learning import PAIR_PRIORITY_RULES, paired_hooks, paired_values


POLICIES = (*TRIM_RULES, *ORACLE_RULES, *PAIR_PRIORITY_RULES, *PRINT_RULES)


def code_fingerprint():
    source = Path(__file__)
    filenames = ("ida2_bid_trim.py", "ida2_oracle_priority.py", "ida2_pair_learning.py", "ida2_robust_bound.py", "ida2_market_prints.py")
    paths = (source, *(source.with_name(name) for name in filenames))
    code = b"".join(path.read_text(encoding="utf-8").encode() for path in paths)
    return sha256(code + reference_fingerprint().encode()).hexdigest()


def run(args):
    if not args.start <= args.end <= HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep development and historical replays outside the independent validation window")
    policies = set(args.policies)
    if policies.intersection(ORACLE_RULES) and not args.hindsight_examples:
        raise ValueError("Provide the earlier hindsight example files")
    if policies.intersection(TRIM_RULES) and not args.trim_examples:
        raise ValueError("Provide the earlier bid reduction example files")
    if policies.intersection(PRINT_RULES) and not args.print_archives:
        raise ValueError("Provide timestamped trade archives for the earlier price signal")
    training = {"hindsight": [fingerprint(path) for path in args.hindsight_examples],
                "trim": [fingerprint(path) for path in args.trim_examples],
                "prints": [fingerprint(path) for path in args.print_archives]}
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != args.policies
                or selection.get("training_sha256") != training or not args.benchmark
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END):
            raise ValueError("Use the frozen development policies, training examples and linked benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    if policies.intersection(ORACLE_RULES):
        rankers = fitted_rankers(study, args.hindsight_examples)
        audits["hindsight_priority"] = rankers[2]
    if policies.intersection(TRIM_RULES):
        trim = trim_models(study, args.trim_examples)
        audits["bid_reduction_fits"] = trim[2]
        audits["bid_reduction_decisions"] = []
    if policies.intersection(PAIR_PRIORITY_RULES):
        paired, audits["pair_models"] = paired_values(study)
    if policies.intersection(PRINT_RULES):
        prints, audits["earlier_price_signals"] = earlier_prints(study, args.print_archives)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for day in study.dates:
        date = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        timeline = pd.DatetimeIndex(schedule["delivery_utc"])
        baseline = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        if abs(baseline["net_eur"].sum() - fixed.at[date, "net_eur"]) > .02:
            raise ValueError(f"{date}: learned bid baseline differs from fixed 25% settlement")
        opportunities = market_opportunities(study, day, schedule, battery)
        verify_auction_execution(study, day, schedule, baseline, battery, opportunities)
        snapshot = None
        if study.costs.tax_fraction_for(Market.IDA1) == 0.:
            snapshot = baseline.assign(scheduled_mwh=schedule["exported_mwh"] - schedule["imported_mwh"] + baseline["ida1_filled_mwh"])
        for policy in args.policies:
            if policy in ORACLE_RULES:
                options = oracle_hooks(policy, study, day, battery, rankers)
            elif policy in TRIM_RULES:
                note = {"date": date, "policy": policy}
                options = trim_hooks(policy, study, day, trim, note)
                audits["bid_reduction_decisions"].append(note)
            elif policy in PRINT_RULES:
                options = print_hooks(policy, study, day, prints)
            else:
                options = paired_hooks(policy, day, timeline, paired)
            replay = study.replay(day, schedule, battery, ida1_snapshot=snapshot, **options)
            check_earlier_auctions(baseline, replay)
            execution = verify_auction_execution(study, day, schedule, replay, battery, opportunities)
            profit = float(replay["net_eur"].sum())
            records.append({"date": date, "policy": policy, "net_eur": profit,
                            "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": replay["soc_mwh"].iat[-1],
                            "recovery_mwh": float(replay["deviation_mwh"].abs().sum()), **execution,
                            **{f"{market.lower()}_filled_mwh": float(replay[f"{market.lower()}_filled_mwh"].abs().sum()) for market in AUCTIONS}})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Checked learned IDA2 bids through {date}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    results = score(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", audits)
    report = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates), "solver": study.solver[0],
              "code_sha256": code_fingerprint(), "training_sha256": training, "submission_audit": "partial_fill_extrema",
              "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"), "selection": selection,
              "perfect_foresight_eur": bounds, "results": results, "targets": {policy: target_checks(results[policy])
              for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}}
    write_json(args.output / "ida2_learning_comparison.json", report)
    for policy in args.policies:
        row = results[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--benchmark", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", required=True)
    parser.add_argument("--hindsight-examples", type=Path, nargs="*", default=[])
    parser.add_argument("--trim-examples", type=Path, nargs="*", default=[])
    parser.add_argument("--print-archives", type=Path, nargs="*", default=[])
    run(parser.parse_args())


if __name__ == "__main__":
    main()
