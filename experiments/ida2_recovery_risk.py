"""Test IDA2 trims under a distribution of final charge-restoration prices."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT, buyback_orders, move_or_trim_order
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_fill_balance import order_menu
from experiments.ida2_market_prints import earlier_prints
from experiments.ida2_move_execution import HISTORY_START, code_fingerprint as move_fingerprint, keep_if_withdrawn, prepare_paths
from experiments.ida2_paired_cycles import physical_cost
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_search import ordinary_delivery
from experiments.ida2_recovery_signal import CONTEXT, FLOOR_SCALE, PUBLICATION_BUFFER_DAYS, SETTLEMENT, published_context


POLICIES = ("trim_with_fixed_recovery", "trim_with_mean_recovery", "trim_with_recovery_range")
GUARD = "guard_selected_trim_with_recovery_range"
RECOVERY_QUARTERS = np.arange(88, 96)
LOOKBACK_DAYS = 120
TRAILING_DAYS = 31


def code_fingerprint():
    files = (Path(__file__), Path(__file__).with_name("ida2_recovery_signal.py"))
    source = b"".join(path.read_text(encoding="utf-8").encode() for path in files)
    return sha256(source + move_fingerprint().encode()).hexdigest()


def spread_library(panel, settlement):
    observed = settlement[["delivery_utc", *SETTLEMENT]].copy()
    observed["delivery_utc"] = pd.to_datetime(observed["delivery_utc"], utc=True, format="mixed")
    late = panel.loc[panel["quarter"].isin(RECOVERY_QUARTERS) & panel["da"].notna()].merge(
        observed, on="delivery_utc", validate="one_to_one")
    late[SETTLEMENT] = late[SETTLEMENT].sub(late["da"], axis=0)
    late = late.loc[np.isfinite(late[SETTLEMENT]).all(axis=1)]
    columns = pd.MultiIndex.from_product([SETTLEMENT, RECOVERY_QUARTERS], names=[None, "quarter"])
    return late.pivot(index="date", columns="quarter", values=SETTLEMENT).reindex(columns=columns).dropna()


def earlier_prices(day, library, context):
    available = library.loc[day - pd.Timedelta(days=LOOKBACK_DAYS):day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)]
    matched = available.index.intersection(context.index)
    if day in context.index and len(matched) >= 20:
        available = available.loc[matched]
        values = context.loc[matched, CONTEXT].to_numpy()
        scale = np.maximum(np.quantile(values, .8, axis=0) - np.quantile(values, .2, axis=0), FLOOR_SCALE)
        distance = np.mean(np.square(np.clip((values - context.loc[day, CONTEXT].to_numpy()) / scale, -5., 5.)), axis=1)
        quality = -3. * distance - (day - matched).days.to_numpy() / 45.
        weights = np.exp(quality - quality.max())
        weights = .8 * weights / weights.sum() + .2 / len(weights)
    else:
        available = available.loc[day - pd.Timedelta(days=TRAILING_DAYS):]
        if len(available) < 10:
            return None
        weights = np.full(len(available), 1. / len(available))
    blocks = available.to_numpy().reshape(len(available), 2, len(RECOVERY_QUARTERS))
    return blocks, weights, available.index[-1]


def recovery_prices(stage, recovery, ensemble, policy):
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()[recovery:]
    history, weights, _ = ensemble
    if policy == POLICIES[0]:
        return anchor[None, :] - premium[1], anchor[None, :] + premium[0], np.ones(1)
    indices = rows["quarter"].to_numpy()[recovery:] - RECOVERY_QUARTERS[0]
    if (indices < 0).any() or (indices >= len(RECOVERY_QUARTERS)).any():
        raise ValueError("The operational recovery window must be covered by the settlement archive")
    prices = anchor + history[:, :, indices]
    if policy == POLICIES[1]:
        mean = np.einsum("h,hst->st", weights, prices)
        return mean[None, 0, :], mean[None, 1, :], np.ones(1)
    return prices[:, 0], prices[:, 1], weights


def settlement_exposure(study, position, battery, recovery, stage, later, paths, pool, orders, limits, cache):
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    fills, cash = project_joint_fills(ROOT, np.arange(len(position)), orders, limits, paths[ROOT], study.costs, study.auction)
    nominal = position + fills
    future_rows, forecast, (depth, _, _) = later
    locations = rows.index.get_indexer(future_rows.index)
    if (locations < 0).any():
        raise ValueError("IDA3 must use the existing delivery periods")
    quotes, _ = auction_quote_limits(forecast, study.auction)
    draws = paths[LATER]
    for i, current in enumerate(nominal):
        key = current.tobytes()
        if key not in cache:
            cache[key] = buyback_orders(study, current, battery, recovery, locations, quotes, depth[:, 0], pool, anchor, premium)
        if cache[key] is not None:
            j, mwh = cache[key]
            price, (supply, demand) = draws.prices[i, j], draws.opposing_volume_mw[i, j]
            fill = float(clear_bids(-4. * mwh, quotes[j], price, demand, supply, .25, study.auction))
            nominal[i, locations[j]] += fill
            cash[i] += fill * (price + study.auction.fee_eur_mwh)
    delivered = ordinary_delivery(nominal, battery, recovery)
    costs = physical_cost(delivered, study.costs, 0.) + study.auction.final_import_fee_eur_mwh * np.maximum(0., -nominal)
    adjustment = delivered[:, recovery:] - nominal[:, recovery:]
    return cash - costs.sum(axis=1), adjustment


def cash_under_prices(cash, adjustment, up, down):
    return cash[:, None] + np.maximum(0., adjustment) @ up.T + np.minimum(0., adjustment) @ down.T


def risk_adjusted_gain(gain, weights, risk_weight):
    probability = np.broadcast_to(weights / gain.shape[0], gain.shape).ravel()
    values = gain.ravel()
    order = np.argsort(values, kind="stable")
    chance = probability[order]
    tail = np.minimum(chance, np.maximum(0., .10 - (np.cumsum(chance) - chance))) / .10
    return float((1. - risk_weight) * (values @ probability) + risk_weight * (values[order] @ tail))


def trim_orders(study, delivery, position, battery, stage, later, paths, pool, ensemble, policy, offered, limits):
    if not delivery.equals(stage[0].index):
        raise ValueError("IDA2 orders must align with the fixed charge plan")
    recovery = recovery_index(delivery)
    _, estimate, (depth, _, _) = stage
    cap_mw = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(estimate, study.auction))
    up, down, weights = recovery_prices(stage, recovery, ensemble, policy)
    cache = {}
    inputs = study, position, battery, recovery, stage, later, paths, pool
    cash, adjustment = settlement_exposure(*inputs, offered, limits, cache)
    baseline = cash_under_prices(cash, adjustment, up, down)
    reference_recovery = float(np.abs(adjustment).sum(axis=1).mean())
    choice, best = (offered, limits), MIN_GAIN_EUR
    audit = {"choice": "current", "alternatives": 0, "forecast_gain_eur": 0.,
             "reference_recovery_mwh": reference_recovery, "selected_recovery_mwh": reference_recovery}
    for action, proposed, quote in order_menu(offered, limits, delivery, position, cap_mw, quotes, battery, False):
        if action != "trim":
            continue
        cash, adjustment = settlement_exposure(*inputs, proposed, quote, cache)
        adjust = float(np.abs(adjustment).sum(axis=1).mean())
        audit["alternatives"] += 1
        gains = cash_under_prices(cash, adjustment, up, down) - baseline
        value = risk_adjusted_gain(gains, weights, study.settings["risk_weight"])
        if value > best and adjust <= reference_recovery + MAX_EXTRA_RECOVERY_MWH:
            best, choice = value, (proposed, quote)
            audit.update(choice=action, forecast_gain_eur=best, selected_recovery_mwh=adjust)
    return choice, audit


def selected_trim_with_recovery_guard(study, delivery, position, battery, stage, later, paths, pool, ensemble, offered, limits):
    original = offered, limits
    revised, audit = move_or_trim_order(study, delivery, position, battery, stage, later, paths, pool, *original)
    revised, audit = keep_if_withdrawn(original, revised, audit)
    if audit["choice"] != "trim":
        return revised, audit

    recovery = recovery_index(delivery)
    up, down, weights = recovery_prices(stage, recovery, ensemble, POLICIES[2])
    inputs = study, position, battery, recovery, stage, later, paths, pool
    cache = {}
    base_cash, base_adjustment = settlement_exposure(*inputs, *original, cache)
    trim_cash, trim_adjustment = settlement_exposure(*inputs, *revised, cache)
    gain = cash_under_prices(trim_cash - base_cash, trim_adjustment, up, down) - cash_under_prices(
        np.zeros_like(base_cash), base_adjustment, up, down)
    value = risk_adjusted_gain(gain, weights, study.settings["risk_weight"])
    audit["risk_adjusted_gain_eur"] = value
    if value > MIN_GAIN_EUR:
        return revised, audit
    audit.update(choice="current", rejected_trim=True, forecast_gain_eur=0.,
                 selected_recovery_mwh=audit["reference_recovery_mwh"])
    audit.pop("changed_orders", None)
    return original, audit


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies), "paths": PATHS,
                "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH, "minimum_gain_eur": MIN_GAIN_EUR,
                "scenario_history_start": HISTORY_START, "settlement_lookback_days": LOOKBACK_DAYS,
                "settlement_publication_buffer_days": PUBLICATION_BUFFER_DAYS, "code_sha256": code_fingerprint(),
                "print_archive_sha256": [fingerprint(p) for p in args.print_archives]}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark
                and read_json(args.selection) == settings):
            raise ValueError("Historical evaluation requires a frozen rule and the linked benchmark")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    scenario_study = replace(study, dates=pd.date_range(START, study.dates[-1]))
    history, forwards, history_audit = recourse_inputs(scenario_study)
    tape, tape_audit = earlier_prints(study, args.print_archives)
    context, panel = published_context(study.market_inputs[0], args.end)
    library = spread_library(panel, study.market_inputs[1])
    decisions, prepared = [], {}

    def options(policy, day, _i, stage):
        if day not in prepared:
            future = forwards.get(day)
            snapshot = tape.get(day, {}).get("wide")
            observed = earlier_prices(day, library, context)
            usable = stage[2] is not None and future is not None and future[2] is not None and snapshot is not None and observed is not None
            if usable:
                gate = stage[0]["gate"].iat[0]
                if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
                    raise ValueError("Both forecasts must be available before IDA2")
            paths = prepare_paths(history, stage, future, snapshot) if usable else None
            prepared[day] = (paths, future, observed)
        joint, future, observed = prepared[day]
        if joint is None:
            return {"auction_scenario_policy": auction_paths}
        paths, pool, _, _ = joint
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            inputs = study, delivery, position, battery, stage, future, paths, pool, observed
            if policy == GUARD:
                revised, audit = selected_trim_with_recovery_guard(*inputs, offered, limits)
            else:
                revised, audit = trim_orders(*inputs, policy, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, "settlement_days": len(observed[1]),
                              "latest_settlement_day": observed[2].strftime("%Y-%m-%d"), **audit})
            return revised

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": history_audit, "earlier_trade_cutoffs": tape_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", choices=(*POLICIES, GUARD), nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
