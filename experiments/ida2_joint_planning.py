"""Co-optimize one protected IDA2 portfolio with contingent IDA3 decisions."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_lsmc import POOL_PATHS, TRAIN_PATHS, draw_paths, next_information, recovery_index, robust_portfolio
from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import battery_model, make_solver
from bess_optimizer.five_market_benchmark import LOT_MWH, Opportunity, TradingBatch, build_benchmark, submitted_caps
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import auction_quote_limits, price_fill_fraction
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.rolling_continuous import forecast_recovery_prices, recovery_history
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score
from experiments.ida2_dispatch_study import check_earlier_auctions, day_plan
from experiments.ida2_locked_foresight import pin_orders
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_robust_bound import partial_fill_bounds


JOINT_RULE = "joint_bid_optimization"


def prepare_joint(study):
    history, future, audit = recourse_inputs(study)
    settlement = recovery_history(study.imbalance, study.market_inputs[0])
    solver = make_solver(study.solver[0])
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = 4.
    return history, future, settlement, solver, audit


def root_candidates(stage, future, timeline, battery, original, auction):
    rows, quantiles, (book, _, _) = stage
    earlier = rows.index
    _, later = future[:2]
    future_values = pd.Series(later[:, 4], index=future[0].index).reindex(earlier)
    reference = .55 * future_values.fillna(rows["da_price"]).to_numpy() + .45 * rows["da_price"].to_numpy()
    value = reference - quantiles[:, 4]
    buy, sell = submitted_caps(book, battery, auction)
    locations = timeline.get_indexer(earlier)
    options = {}
    for sign, depth in ((-1, buy), (1, sell)):
        ranking = np.argsort(sign * value, kind="stable")
        for loc in np.unique(np.r_[ranking[:16], np.flatnonzero(original[locations] * sign > 0.)]):
            maximum = int(round(10 * depth[loc]))
            if maximum:
                options[int(locations[loc]), sign] = (int(loc), maximum)
    return options


def stage_opportunities(stage, timeline, available, price, depth, battery, auction):
    rows, estimates, (forecast_depth, _, _) = stage
    buy, sell = submitted_caps(forecast_depth, battery, auction)
    buy_quote, sell_quote = auction_quote_limits(estimates, auction)
    price_factor = {
        -1: price_fill_fraction(buy_quote - price, auction.marginal_fill),
        1: price_fill_fraction(price - sell_quote, auction.marginal_fill),
    }
    volume = {-1: buy, 1: sell}
    period = timeline.get_indexer(rows.index)
    possible, fill_factors = [], {}
    for idx, t in enumerate(period):
        sizes = {}
        for s, depth_idx in ((-1, 0), (1, 1)):
            side = t, s
            lots = int(round(volume[s][idx] * 10)) if available is None else available.get(side, (idx, 0))[1]
            fraction = float(price_factor[s][idx])
            liquidity = int(np.floor(depth[idx, depth_idx] * auction.opposing_volume_share * 10. + 1e-7))
            maximum = min(liquidity, int(np.floor(fraction * lots + 1e-7)))
            sizes[s] = max(0, maximum)
            if maximum > 0:
                fill_factors[side] = (fraction, maximum)
        if any(sizes.values()):
            possible.append(Opportunity(int(t), LOT_MWH * sizes[-1], LOT_MWH * sizes[1], price[idx] + auction.fee_eur_mwh,
                                        price[idx] - auction.fee_eur_mwh, fee_eur_mwh=auction.fee_eur_mwh))
    if not possible:
        possible.append(Opportunity(int(period[0]), 0., 0., 0., 0.))
    return tuple(possible), fill_factors


def protect_offers(model, position, battery, recovery, options):
    hours = np.full(len(position), .25)
    model.extreme = pyo.Block((-1, 1))
    for side in (-1, 1):
        block = model.extreme[side]
        block.transfer_attributes_from(battery_model(hours, battery, fix_terminal=False))
        block.settlement = pyo.ConstraintList()
        for t, committed in enumerate(position):
            change = side * LOT_MWH * model.offered[t, side] if (t, side) in options else 0.
            block.settlement.add(block.discharge[t] - block.charge[t] == committed + change)
            if (t, side) not in options:
                block.charging[t].fix(int(committed < 0))
        block.soc[len(hours) - 1].bounds = (max(0., battery.target_soc_mwh - TOLERANCE_MWH),
                                            min(battery.usable_mwh, battery.target_soc_mwh + TOLERANCE_MWH))
        if recovery:
            guard = block.soc[recovery - 1]
            remaining = hours[recovery:].sum()
            guard.bounds = (max(0., battery.target_soc_mwh - remaining * battery.import_mw * battery.charge_efficiency),
                            min(battery.usable_mwh, battery.target_soc_mwh + remaining * battery.export_mw / battery.discharge_efficiency))


def plan_portfolio(study, day, schedule, timeline, position, battery, original, stages, prices, signals, solver):
    root, later = Market.IDA2, Market.IDA3
    options = root_candidates(stages[root], stages[later], timeline, battery, original[0], study.auction)
    if not options:
        return original, None
    recovery = recovery_index(timeline)
    da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    carry = position - da
    fixed = pd.DataFrame({"ida1_filled_mwh": carry, "ida1_bid_mw": carry})
    prior = tuple(Opportunity(int(t), max(0., -carry[t]), max(0., carry[t]), 0., 0.) for t in np.flatnonzero(abs(carry) > 1e-8))
    if not prior:
        prior = (Opportunity(0, 0., 0., 0., 0.),)
    issued = pd.Timestamp(stages[root][0]["gate"].iat[0])
    later_gate = pd.Timestamp(later.auction_gate(day.date()))
    model = pyo.ConcreteModel()
    model.entry = pyo.Set(initialize=tuple(options), dimen=2)
    model.offered = pyo.Var(model.entry, domain=pyo.NonNegativeIntegers, bounds=lambda m, t, s: (0, options[t, s][1]))
    both = [i for i in range(len(timeline)) if (i, -1) in options and (i, 1) in options]
    model.side = pyo.Var(both, domain=pyo.Binary)
    model.link = pyo.ConstraintList()
    for i in both:
        model.link.add(model.offered[i, -1] <= options[i, -1][1] * model.side[i])
        model.link.add(model.offered[i, 1] <= options[i, 1][1] * (1 - model.side[i]))
    protect_offers(model, position, battery, recovery, options)
    model.scenario = pyo.Block(range(TRAIN_PATHS))
    for s, block in model.scenario.items():
        conditioned, _ = next_information(root, later, s, signals, stages)
        future_rows, _, future_inputs = conditioned
        future = future_rows, np.quantile(future_inputs[2].prices, QUANTILES, axis=0).T, future_inputs
        root_fills, factors = stage_opportunities(stages[root], timeline, options, signals[root].prices[s],
                                                  signals[root].opposing_volume_mw[s], battery, study.auction)
        future_fills, _ = stage_opportunities(future, timeline, None, signals[later].prices[s],
                                              signals[later].opposing_volume_mw[s], battery, study.auction)
        batches = (TradingBatch(issued - pd.Timedelta(hours=1), prior, Market.IDA1, issued - pd.Timedelta(minutes=1)),
                   TradingBatch(issued, root_fills, root, later_gate - pd.Timedelta(minutes=1)),
                   TradingBatch(later_gate, future_fills, later, later_gate + pd.Timedelta(minutes=10)))
        anchor, repair = prices
        built = build_benchmark(anchor, repair[:, 0], repair[:, 1], batches, recovery, TOLERANCE_MWH, battery, study.costs,
                                study.auction.final_import_fee_eur_mwh, solver, fixed_day_ahead=da)
        pin_orders(built, 0, Market.IDA1, fixed)
        partial_fill_bounds(built, schedule, fixed, battery, recovery)
        block.transfer_attributes_from(built)
        block.depth = pyo.Var(tuple(factors), domain=pyo.Binary)
        for (t, side), (fraction, cap) in factors.items():
            volume = block.batch[1].buy[t] if side < 0 else block.batch[1].sell[t]
            requested = fraction * model.offered[t, side]
            is_depth = block.depth[t, side]
            maximum = options[t, side][1]
            model.link.add(volume <= requested)
            model.link.add(volume >= requested - .999 - maximum * is_depth)
            model.link.add(volume >= cap - cap * (1 - is_depth))
    model.lower = pyo.Var(domain=pyo.Reals)
    for block in model.scenario.values():
        model.link.add(model.lower <= block.net_eur)
    average = sum(block.net_eur for block in model.scenario.values()) / TRAIN_PATHS
    model.objective = pyo.Objective(expr=.85 * average + .15 * model.lower - .01 * sum(model.offered.values()), sense=pyo.maximize)
    _, backend = solver
    result = backend.solve(model, load_solutions=False)
    status = str(result.solver.termination_condition)
    if not len(result.solution):
        return original, status
    model.solutions.load_from(result)
    proposed = np.zeros(len(timeline))
    for (t, side), _ in options.items():
        proposed[t] += side * round(pyo.value(model.offered[t, side])) / 10.
    buy, sell = auction_quote_limits(stages[root][1], study.auction)
    limits = np.full(len(timeline), np.nan)
    positions = timeline.get_indexer(stages[root][0].index)
    limits[positions] = np.where(proposed[positions] > 0., sell, np.where(proposed[positions] < 0., buy, np.nan))
    if not robust_portfolio(position, proposed, battery, recovery):
        raise ValueError(f"{day:%Y-%m-%d}: joint IDA2 order violates partial-fill protection")
    return (proposed, limits), status


def joint_hooks(study, day, schedule, battery, prepared, audit):
    history, future, past_settlement, solver, _ = prepared
    root, later = Market.IDA2, Market.IDA3
    stage = study.stages[root][day]
    following = future[day]

    def choose(_market, delivery, position, offered, limits):
        gate = stage[0]["gate"].iat[0]
        original = offered, limits
        if following[2] is None or not following[0]["gate"].eq(gate).all():
            return original
        stages = {root: stage, later: following}
        drawn = draw_paths(history, stages, root, TRAIN_PATHS + POOL_PATHS, seed_offset=531)
        if drawn is None or later not in drawn:
            return original
        anchor = schedule["price_eur_mwh"].to_numpy()
        recovery = recovery_index(delivery)
        repair = forecast_recovery_prices(past_settlement, day, delivery, anchor, recovery)
        if not np.isfinite(repair[recovery:]).all():
            return original
        picked, status = plan_portfolio(study, day, schedule, delivery, position, battery, original,
                                        stages, (anchor, repair), drawn, solver)
        earlier = history.available_at[history.available_at < gate]
        audit.update(solver_status=status, latest_joint_history_issue_utc=earlier.max().isoformat(),
                     changed=not np.allclose(picked[0], offered, atol=1e-8, rtol=0.))
        return picked

    return {"auction_scenario_policy": auction_paths, "auction_order_policies": {root: choose}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    if not args.start <= args.end <= DESIGN_END:
        parser.error("Use a development window for joint sizing research")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    joint = prepare_joint(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, decisions = [], []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        opportunities = market_opportunities(study, day, schedule, battery)
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        if abs(original["net_eur"].sum() - fixed.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: different settlement for the fixed 25% forecast")
        audit = {"date": label}
        result = study.replay(day, schedule, battery, **joint_hooks(study, day, schedule, battery, joint, audit))
        decisions.append(audit)
        verify_auction_execution(study, day, schedule, result, battery, opportunities)
        check_earlier_auctions(original, result)
        net = float(result["net_eur"].sum())
        records.append({"date": label, "policy": JOINT_RULE, "net_eur": net,
                        "net_with_inventory_eur": net + study.control.at[day, "inventory_value_change_eur"],
                        "ida2_filled_mwh": result["ida2_filled_mwh"].abs().sum(), "ida3_filled_mwh": result["ida3_filled_mwh"].abs().sum(),
                        "recovery_mwh": result["deviation_mwh"].abs().sum()})
        if (day - study.dates[0]).days % 7 == 0 or day == study.dates[-1]:
            print(f"Checked joint IDA2 sizing through {label}", flush=True)
    daily = pd.concat([known, pd.DataFrame(records)], ignore_index=True)
    metrics = score(daily, None)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    write_json(args.output / "joint_sizing_comparison.json", {**study.contract, "results": metrics})
    write_json(args.output / "forecast_audit.json", {**audits, "ida3_at_ida2": joint[-1], "decisions": decisions})
    result = metrics[JOINT_RULE]
    print(f"{JOINT_RULE}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    main()
