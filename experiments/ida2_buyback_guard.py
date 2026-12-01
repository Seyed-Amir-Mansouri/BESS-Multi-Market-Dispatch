"""Test a sell-side IDA2 rule that prices the risk of buying back charge in IDA3."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import draw_paths, recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import shrink_bids
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import LOT_MWH
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_fill_balance import NEARBY_QUARTERS, order_menu
from experiments.ida2_market_prints import earlier_prints, price_change
from experiments.ida2_paired_cycles import net_for_charge, physical_cost, safe_leg_caps
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_search import code_fingerprint as recovery_fingerprint, ordinary_delivery


ROOT, LATER = Market.IDA2, Market.IDA3
GUARDS = ("guard_without_buyback", "guard_with_buyback")
TAPE_GUARD = "guard_with_earlier_buyback_prices"
MOVE_POLICIES = ("move_with_delivery_recovery", "move_with_ida3_buyback", "move_with_earlier_buyback_prices")
TAPE_POLICIES = (TAPE_GUARD, MOVE_POLICIES[2])
PROBES = {"half_sales": .5, "omit_sales": 0.}
POLICIES = (*GUARDS, *PROBES)
PATHS = 32
SHORTAGE_MWH = .25
MIN_RISK = .20
MIN_GAIN_EUR = 2.
MAX_EXTRA_RECOVERY_MWH = .05


def code_fingerprint():
    source = Path(__file__)
    files = (source, *(source.with_name(name) for name in ("ida2_recourse.py", "ida2_market_prints.py", "ida2_fill_balance.py")))
    code = "".join(path.read_text(encoding="utf-8") for path in files)
    return sha256((code + recovery_fingerprint()).encode()).hexdigest()


def delivery_value(study, nominal, battery, recovery, anchor, premium):
    physical = ordinary_delivery(nominal, battery, recovery)
    deviation = physical - nominal
    imbalance = deviation * np.where(deviation > 0., anchor - premium[1], anchor + premium[0])
    charges = physical_cost(physical, study.costs, 0.)
    charges += study.auction.final_import_fee_eur_mwh * np.maximum(0., -nominal)
    return (imbalance - charges).sum(axis=-1), np.abs(deviation).sum(axis=-1)


def buyback_orders(study, nominal, battery, recovery, products, quotes, forecast_depth, pool, anchor, premium):
    """Choose one possible repair buy from its forecast economics and current position."""
    soc_effect = charge_change(nominal, battery)
    short = battery.target_soc_mwh - battery.initial_soc_mwh - soc_effect.sum()
    if short < SHORTAGE_MWH:
        return None
    submitted = np.zeros((2, len(nominal)))
    submitted[0, products] = forecast_depth * study.auction.opposing_volume_share / 4.
    cap, _ = safe_leg_caps(nominal, submitted, battery, recovery)
    need = nominal - net_for_charge(soc_effect + short, battery)
    maximum = np.floor(np.minimum(cap, need) / LOT_MWH + 1e-8) * LOT_MWH
    take = maximum[products]
    active = np.flatnonzero(take >= LOT_MWH - 1e-8)
    if not len(active):
        return None
    candidate = products[active]
    price = pool.prices[:, active]
    depth = pool.opposing_volume_mw[:, active]
    fills = clear_bids(-4. * take[active], quotes[active], price, depth[..., 1], depth[..., 0], .25, study.auction)
    average_fill = fills.mean(axis=0)
    cash = (fills * (price + study.auction.fee_eur_mwh)).mean(axis=0)
    trial = np.broadcast_to(nominal, (len(candidate), len(nominal))).copy()
    trial[np.arange(len(candidate)), candidate] += average_fill
    gain = cash + delivery_value(study, trial, battery, recovery, anchor, premium)[0]
    best = int(np.argmax(gain))
    if gain[best] <= delivery_value(study, nominal, battery, recovery, anchor, premium)[0] + .05:
        return None
    return int(active[best]), float(take[active[best]])


def portfolio_value(study, position, battery, recovery, root_stage, forward, paths, pool, orders, limits, *, buyback_cache=None):
    rows, _, (_, premium, _) = root_stage
    timeline = rows.index
    indices = np.arange(len(timeline))
    fills, cash = project_joint_fills(ROOT, indices, orders, limits, paths[ROOT], study.costs, study.auction)
    nominal = position + fills
    anchor = rows["da_price"].to_numpy()
    shortage = np.maximum(0., battery.target_soc_mwh - battery.initial_soc_mwh - charge_change(nominal, battery).sum(axis=1))
    if pool is None:
        value, correction = delivery_value(study, nominal, battery, recovery, anchor, premium)
        return cash + value, shortage, 0, float(correction.mean())
    future_rows, future_prices, (depth, _, _) = forward
    products = timeline.get_indexer(future_rows.index)
    quotes = auction_quote_limits(future_prices, study.auction)[0]
    realizations = paths[LATER]
    expected_repaired = np.zeros(len(cash))
    taken = 0
    checked = {} if buyback_cache is None else buyback_cache
    for i, current in enumerate(nominal):
        key = current.tobytes()
        if key not in checked:
            checked[key] = buyback_orders(study, current, battery, recovery, products, quotes, depth[:, 0], pool,
                                          anchor, premium)
        selected = checked[key]
        if selected is None:
            continue
        j, mwh = selected
        price = realizations.prices[i, j]
        supply, demand = realizations.opposing_volume_mw[i, j]
        fill = float(clear_bids(-4. * mwh, quotes[j], price, demand, supply, .25, study.auction))
        at = products[j]
        expected_repaired[i] = charge_change(current[at] + fill, battery) - charge_change(current[at], battery)
        nominal[i, at] += fill
        cash[i] += fill * (price + study.auction.fee_eur_mwh)
        taken += int(fill < 0.)
    value, correction = delivery_value(study, nominal, battery, recovery, anchor, premium)
    return cash + value, shortage - expected_repaired, taken, float(correction.mean())


def sell_weights(offered, share):
    return np.where(offered > 0., share, 1.)


def earlier_buyback_shift(forward, snapshot, from_quarter=80):
    rows, quantiles, _ = forward
    timeline, prices, depth, known = snapshot
    locations = timeline.get_indexer(rows.index)
    if (locations < 0).any():
        raise ValueError("IDA3 and earlier trade records must align by delivery quarter")
    seen = np.flatnonzero(np.isin(locations, known) & (rows["quarter"].to_numpy() >= from_quarter))
    return price_change(quantiles[:, 4], prices[locations], depth[locations], seen, False)


def choose_order(study, delivery, position, battery, stage, later, paths, pool, offered, limits):
    if not np.any(offered > 0.):
        return (offered, limits), {"choice": "current", "reason": "no sale"}
    if not delivery.equals(stage[0].index) or (delivery.get_indexer(later[0].index) < 0).any():
        raise ValueError("Auction periods must align with the fixed charge plan")
    recovery = recovery_index(delivery)
    known, shortage, repaired, _ = portfolio_value(study, position, battery, recovery, stage, later, paths, pool, offered, limits)
    risk = float(np.mean(shortage >= SHORTAGE_MWH))
    audit = {"choice": "current", "shortage_probability": risk, "mean_shortage_mwh": float(shortage.mean()),
             "buyback_fill_paths": repaired, "forecast_gain_eur": 0.}
    if risk < MIN_RISK:
        return (offered, limits), audit
    best, choice = MIN_GAIN_EUR, (offered, limits)
    for action, weight in PROBES.items():
        revised = shrink_bids(offered, limits, sell_weights(offered, weight))
        if not robust_portfolio(position, revised[0], battery, recovery):
            raise ValueError("A subset of the original offers must stay feasible under all fills")
        value, future_shortage, _, _ = portfolio_value(study, position, battery, recovery, stage, later, paths, pool, *revised)
        gains = value - known
        tail_count = int(np.ceil(len(gains) / 10.))
        risk_weight = study.settings["risk_weight"]
        score = (1. - risk_weight) * gains.mean() + risk_weight * np.sort(gains)[:tail_count].mean()
        if score > best and future_shortage.mean() < shortage.mean() - .02:
            best, choice = score, revised
            audit.update(choice=action, forecast_gain_eur=float(score), revised_shortage_mwh=float(future_shortage.mean()))
    return choice, audit


def move_or_trim_order(study, delivery, position, battery, stage, later, paths, pool, offered, limits, *, moves_only=False):
    if not delivery.equals(stage[0].index) or (delivery.get_indexer(later[0].index) < 0).any():
        raise ValueError("Auction periods must align with the fixed charge plan")
    recovery = recovery_index(delivery)
    _, estimate, (depth, _, _) = stage
    cap_mw = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(estimate, study.auction))
    candidates = order_menu(offered, limits, delivery, position, cap_mw, quotes, battery, True)
    cache = {}
    controls = study, position, battery, recovery, stage, later, paths, pool
    baseline, _, _, base_recovery = portfolio_value(*controls, offered, limits, buyback_cache=cache)
    choice, best = (offered, limits), MIN_GAIN_EUR
    audit = {"choice": "current", "alternatives": 0, "move_alternatives": 0, "forecast_gain_eur": 0.,
             "reference_recovery_mwh": base_recovery, "selected_recovery_mwh": base_recovery}
    tail_size = len(baseline) / 10.
    tail = np.clip(tail_size - np.arange(len(baseline)), 0., 1.) / tail_size
    risk_weight = study.settings["risk_weight"]
    for action, proposed, proposed_quotes in candidates:
        if action == "current" or (moves_only and action != "move"):
            continue
        audit["alternatives"] += 1
        audit["move_alternatives"] += int(action == "move")
        cash, _, _, adjust = portfolio_value(*controls, proposed, proposed_quotes, buyback_cache=cache)
        gains = cash - baseline
        value = float((1. - risk_weight) * gains.mean() + risk_weight * (np.sort(gains) @ tail))
        if value > best and adjust <= base_recovery + MAX_EXTRA_RECOVERY_MWH:
            best, choice = value, (proposed, proposed_quotes)
            audit.update(choice=action, forecast_gain_eur=best, selected_recovery_mwh=adjust)
    changed = np.flatnonzero(choice[0] != offered)
    if len(changed):
        audit["changed_orders"] = ", ".join(f"{delivery[i].isoformat()} {offered[i]:+.1f} -> {choice[0][i]:+.1f} MW" for i in changed)
    return choice, audit


def diagnosed_days(daily, reference, examples, battery):
    ledger = pd.read_csv(examples)
    if not ledger["market"].eq(ROOT).all() or not ledger["date"].between(START, DESIGN_END).all():
        raise ValueError("Use the development IDA2 gate ledger")
    measures = []
    for day, rows in ledger.groupby("date", sort=True):
        start = rows["pre_gate_closing_soc_mwh"].iat[0]
        net = rows["pre_gate_position_mwh"].to_numpy()
        target = rows["overnight_target_mwh"].iat[0]
        end = start + (charge_change(net + rows["actual_fill_mwh"].to_numpy(), battery) - charge_change(net, battery)).sum()
        measures.append({"date": day, "target_gap_before_ida2_mwh": target - start, "target_gap_after_ida2_mwh": target - end})
    actual = pd.DataFrame(measures).set_index("date")
    fixed = daily.loc[daily["policy"].eq(reference)].set_index("date")
    combined = actual.join(fixed[["net_eur", "ida3_filled_mwh", "recovery_mwh"]])
    for action in PROBES:
        probe = daily.loc[daily["policy"].eq(action)].set_index("date")
        if not probe.empty:
            gaps = probe[["net_eur", "ida3_filled_mwh", "recovery_mwh"]] - fixed[["net_eur", "ida3_filled_mwh", "recovery_mwh"]]
            combined = combined.join(gaps.add_prefix(f"{action}_delta_"))
    return combined.reset_index()


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "paths": PATHS, "shortage_mwh": SHORTAGE_MWH, "minimum_risk": MIN_RISK, "minimum_gain_eur": MIN_GAIN_EUR}
    if set(args.policies).intersection(MOVE_POLICIES):
        settings.update(nearby_quarters=NEARBY_QUARTERS, max_extra_recovery_mwh=MAX_EXTRA_RECOVERY_MWH)
    with_tape = bool(set(args.policies).intersection(TAPE_POLICIES))
    if with_tape:
        if not args.print_archives:
            raise ValueError("The earlier buyback price guard requires timestamped trade archives")
        settings["trade_archive_sha256"] = [fingerprint(path) for path in args.print_archives]
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Later replays require a frozen guard and the linked historical benchmark")
        if set(args.policies) & PROBES.keys() or read_json(args.selection) != settings:
            raise ValueError("Use only the frozen forecast rules outside development")
    elif not args.examples:
        raise ValueError("Development requires the audited IDA2 gate ledger")
    study = load_study(args)
    control = read_control(study, args.control_replay)
    history, forwards, history_audit = recourse_inputs(study)
    tape, tape_audit = earlier_prints(study, args.print_archives) if with_tape else ({}, [])
    decisions, cache = [], {}

    def options(policy, day, _i, stage):
        if policy in PROBES:
            def reduce(_market, _timeline, _position, offered, limits):
                return shrink_bids(offered, limits, sell_weights(offered, PROBES[policy]))

            return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: reduce}}
        future = forwards.get(day)
        if stage[2] is None or future is None or future[2] is None:
            return {"auction_scenario_policy": auction_paths}
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
            raise ValueError("Buyback forecasts must use the same IDA2 gate")
        if day not in cache:
            stages = {ROOT: stage, LATER: future}
            paths = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
            training = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)
            cache[day] = (paths, training[LATER]) if paths is not None else (None, None)
        paths, pool = cache[day]
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        date_prices = tape.get(day, {}).get("wide") if policy in TAPE_POLICIES else None
        adjustment_count = 0
        if date_prices is not None:
            shift = earlier_buyback_shift(future, date_prices)
            adjustment_count = int(np.count_nonzero(shift))
            paths = {**paths, LATER: replace(paths[LATER], prices=paths[LATER].prices + shift)}
            pool = replace(pool, prices=pool.prices + shift)
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            review_order = move_or_trim_order if policy in MOVE_POLICIES else choose_order
            modeled_later = None if policy in (GUARDS[0], MOVE_POLICIES[0]) else pool
            result, audit = review_order(study, delivery, position, battery, stage, future, paths,
                                         modeled_later, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy,
                              "trade_adjusted_quarters": adjustment_count, **audit})
            return result

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, control, args.policies, options)
    benchmark = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, benchmark)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": benchmark, "results": metrics, "selection": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": history_audit, "earlier_trade_cutoffs": tape_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    if development:
        diagnostic = diagnosed_days(daily, "timing_analog", args.examples, study.battery)
        atomic_write(args.output / "observed_shortage.csv", diagnostic.to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "examples", "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=(*POLICIES, TAPE_GUARD, *MOVE_POLICIES), nargs="+", default=list(POLICIES))
    parser.add_argument("--print-archives", type=Path, nargs="+")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
