"""Diagnose IDA2 and replay market-specific bidding rules on the matched four-auction strategy."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from bess_optimizer.auction_gate_diagnosis import gate_features, realized_inputs, reveal_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import scheduled_dispatch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, analog_timing, day_dispatch, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks


RULES = {"quarter_width": (.25, 0.), "half_width": (.5, 0.), "full_width": (1., 0.),
         "quarter_width_margin": (.25, 3.), "median_margin": (0., 3.)}
PROBES = ("skip_ida2", "known_execution", "known_ida2")


def code_fingerprint():
    return sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()


def day_plan(study, day, forecast, history, costs):
    schedule, battery = study.plan(day)
    hours = schedule["duration_minutes"].to_numpy() / 60.
    clock = pd.DatetimeIndex(schedule["delivery_utc"]).tz_convert(MADRID)
    quarter = np.asarray(clock.hour * 4 + clock.minute // 15)
    paths, _ = analog_timing(day, quarter, forecast[-1][1], history)
    net = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    reference = scheduled_dispatch(net, hours, battery, study.solver)
    dispatch = day_dispatch(study, schedule, battery, costs, hours, paths, reference)
    return schedule.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh), battery


def ida2_paths(market, timeline, position, anchor, estimates, volume, paths, *, width):
    existing = auction_paths(market, timeline, position, anchor, estimates, volume, paths)
    if market != Market.IDA2 or width == 0.:
        return existing
    median = estimates[:, 4]
    return median + width * (paths - median)


def rule_hooks(name):
    width, margin = RULES[name]

    def paths(*args):
        return ida2_paths(*args, width=width)

    def economics(market, inputs, risk):
        if market == Market.IDA2:
            inputs = replace(inputs, minimum_margin_eur_mwh=margin)
        return inputs, risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}


def diagnostic_hooks(probe, stage, timeline, opportunities, auction):
    found = realized_inputs(stage, opportunities, timeline, auction)
    realized, _, executable, known = found
    location = timeline.get_indexer(stage[0].index)

    def paths(market, times, position, anchor, estimates, depth, scenarios):
        if market == Market.IDA2 and probe == "known_ida2":
            return realized[:, location]
        return auction_paths(market, times, position, anchor, estimates, depth, scenarios)

    def economics(market, inputs, risk):
        if market != Market.IDA2:
            return inputs, risk
        if probe == "skip_ida2":
            empty = np.zeros(len(timeline))
            return replace(inputs, buy_cap=empty, sell_cap=empty), risk
        if probe == "known_execution":
            return reveal_execution(inputs, realized[0, location], location, known, executable, auction), risk
        return replace(inputs, buy_cap=np.minimum(inputs.buy_cap, executable[0]),
                       sell_cap=np.minimum(inputs.sell_cap, executable[1])), risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}


def check_earlier_auctions(original, alternative):
    fields = ("da_trade_eur", "ida1_bid_mw", "ida1_limit_eur_mwh", "ida1_filled_mwh", "ida1_trade_eur", "ida1_fee_eur")
    np.testing.assert_allclose(original[list(fields)], alternative[list(fields)], atol=1e-8, rtol=0., equal_nan=True)


def counterfactual_rows(study, day, schedule, battery, original, opportunities):
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    stage = study.stages[Market.IDA2][day]
    bids = original["ida2_bid_mw"].to_numpy()
    fills = original["ida2_filled_mwh"].to_numpy()
    opening = (schedule["exported_mwh"] - schedule["imported_mwh"] + original["ida1_filled_mwh"]).to_numpy()
    ida3_start = timeline.get_indexer(study.stages[Market.IDA3][day][0].index)[0]
    marks = {"date": day.strftime("%Y-%m-%d")}
    if stage[2] is None:
        features = pd.DataFrame()
    else:
        features = gate_features(Market.IDA2, day, stage, timeline, opening, original, battery, (np.nan, np.nan), study.auction)
        indices = timeline.get_indexer(stage[0].index)
        features["actual_fill_mwh"] = fills[indices]
        marks["submitted_quarters"] = int(np.count_nonzero(bids))
        marks["unfilled_quarters"] = int(np.sum((bids != 0.) & (fills == 0.)))
        for side in ("buy", "sell"):
            features[f"realized_{side}_capacity_mwh"] = [getattr(opportunities[Market.IDA2].get(i), f"{side}_mwh", 0.) for i in indices]
    original_profit = auction_profit_breakdown(schedule, original, battery)
    start_soc = battery.initial_soc_mwh + charge_change(opening + fills, battery)[:ida3_start].sum()
    records = []
    for probe in PROBES:
        hooks = diagnostic_hooks(probe, stage, timeline, opportunities[Market.IDA2], study.auction)
        result = study.replay(day, schedule, battery, **hooks)
        check_earlier_auctions(original, result)
        verify_auction_execution(study, day, schedule, result, battery, opportunities)
        cash = auction_profit_breakdown(schedule, result, battery)
        after = result["ida2_filled_mwh"].to_numpy()
        replaced = (fills == 0.) & (after != 0.)
        soc = battery.initial_soc_mwh + charge_change(opening + after, battery)[:ida3_start].sum()
        records.append({**marks, "probe": probe, "original_net_eur": original_profit["net_eur"].sum(),
                        "ida3_entry_soc_mwh": start_soc, "ida3_entry_soc_change_mwh": soc - start_soc,
                        "new_fills_no_bid": int(np.sum(replaced & (bids == 0.))),
                        "new_fills_previous_bid": int(np.sum(replaced & (bids != 0.))),
                        "original_ida2_filled_mwh": np.abs(fills).sum(), "probe_ida2_filled_mwh": np.abs(after).sum(),
                        "ida3_fill_change_mwh": result["ida3_filled_mwh"].abs().sum() - original["ida3_filled_mwh"].abs().sum(),
                        **{f"delta_{field}": (cash[field] - original_profit[field]).sum()
                           for field in ("ida2_eur", "ida3_eur", "imbalance_eur", "delivery_cost_eur", "net_eur")}})
        if not features.empty:
            features[f"{probe}_fill_mwh"] = after[indices]
    return records, features


def run(args):
    if not args.start <= args.end <= HISTORICAL_END or args.start <= DESIGN_END < args.end:
        raise ValueError("Keep development and historical replays separate from the independent window")
    selection = None
    if args.start > DESIGN_END:
        selection = read_json(args.selection) if args.selection else {}
        if (selection.get("code_sha256") != code_fingerprint() or selection.get("policies") != args.policies
                or selection.get("development_dates", [None, None])[-1] != DESIGN_END or not args.benchmark or args.diagnose):
            raise ValueError("Use the development selection and linked benchmark in historical evaluation")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed_rows = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, diagnostic, features = [], [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        verify_auction_execution(study, day, schedule, original, battery, opportunities)
        if abs(original["net_eur"].sum() - fixed_rows.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: cannot reproduce the fixed 25% forecast's settled cash")
        if args.diagnose:
            rows, gate = counterfactual_rows(study, day, schedule, battery, original, opportunities)
            diagnostic.extend(rows)
            if not gate.empty:
                features.append(gate)
        for policy in args.policies:
            result = study.replay(day, schedule, battery, **rule_hooks(policy))
            check_earlier_auctions(original, result)
            execution = verify_auction_execution(study, day, schedule, result, battery, opportunities)
            net = float(result["net_eur"].sum())
            records.append({"date": label, "policy": policy, "net_eur": net,
                            "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                            "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": result["soc_mwh"].iat[-1],
                            "recovery_mwh": float(result["deviation_mwh"].abs().sum()), **execution,
                            **{f"{market.lower()}_filled_mwh": float(result[f"{market.lower()}_filled_mwh"].abs().sum()) for market in AUCTIONS}})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Checked IDA2 decisions through {label}", flush=True)

    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "forecast_audit.json", audits)
    report = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates), "solver": study.solver[0],
              "submission_audit": "partial_fill_extrema", "control_daily_sha256": fingerprint(args.control_replay / "daily.csv"),
              "code_sha256": code_fingerprint(), "perfect_foresight_eur": bounds, "selection": selection,
              "results": metrics, "targets": {policy: target_checks(metrics[policy]) for policy in args.policies}
              if (args.start, args.end) == PRIMARY_DATES else {}}
    if diagnostic:
        probes = pd.DataFrame(diagnostic)
        atomic_write(args.output / "ida2_diagnostics.csv", probes.to_csv(index=False).encode())
        if features:
            atomic_write(args.output / "ida2_gate_inputs.csv", pd.concat(features, ignore_index=True).to_csv(index=False).encode())
        report["diagnostic_totals"] = probes.groupby("probe")[["delta_ida2_eur", "delta_ida3_eur", "delta_imbalance_eur",
                                                              "delta_delivery_cost_eur", "delta_net_eur",
                                                              "new_fills_no_bid", "new_fills_previous_bid"]].sum().to_dict("index")
    write_json(args.output / "ida2_dispatch_comparison.json", report)
    for policy in args.policies:
        row = metrics[policy]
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
    parser.add_argument("--policies", choices=tuple(RULES), nargs="+", default=[])
    parser.add_argument("--diagnose", action="store_true")
    args = parser.parse_args()
    if not (args.policies or args.diagnose):
        parser.error("Choose IDA2 rules or run the historical diagnosis")
    run(args)


if __name__ == "__main__":
    main()
