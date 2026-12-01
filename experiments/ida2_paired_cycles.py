"""Search all IDA2 delivery pairs for a charge-neutral change to the schedule."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio, settled_position_value
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits, clear_bids
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_commitment import charge_change
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_execution_calibration import calibration_history, price_and_depth
from experiments.ida2_fill_balance import code_fingerprint as fill_fingerprint


ROOT = Market.IDA2
POLICY = "paired_charge_transfer"
OUTCOME_PROBE = "known_pair_prices"
PATH_COUNT = 32
SHORTLIST = 12
MIN_GAIN_EUR = 1.50


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + fill_fingerprint().encode()).hexdigest()


def net_for_charge(effect, battery):
    return -np.where(effect >= 0., effect / battery.charge_efficiency, effect * battery.discharge_efficiency)


def safe_leg_caps(position, submitted, battery, recovery):
    """Limit each leg for every level of independent buy and sell fills."""
    increment = charge_change(position, battery)
    planned = battery.initial_soc_mwh + np.cumsum(increment)
    low, high = np.zeros_like(planned), np.full_like(planned, battery.usable_mwh)
    target = battery.target_soc_mwh
    low[-1], high[-1] = max(0., target - TOLERANCE_MWH), min(battery.usable_mwh, target + TOLERANCE_MWH)
    if recovery:
        remaining = (len(position) - recovery) / 4.
        t = recovery - 1
        low[t] = max(low[t], target - remaining * battery.import_mw * battery.charge_efficiency)
        high[t] = min(high[t], target + remaining * battery.export_mw / battery.discharge_efficiency)
    charge_room = np.minimum.accumulate((high - planned)[::-1])[::-1]
    sale_room = np.minimum.accumulate((planned - low)[::-1])[::-1]
    buy = np.minimum(position + battery.import_mw / 4., position - net_for_charge(increment + charge_room, battery))
    sell = np.minimum(battery.export_mw / 4. - position, net_for_charge(increment - sale_room, battery) - position)
    return np.floor(np.maximum(0., np.minimum(submitted, (buy, sell))) / LOT_MWH + 1e-8) * LOT_MWH


def candidate_pairs(position, submitted, battery, recovery):
    """Place one buy and one sale in different quarters with matched stock effects."""
    buy_cap, sell_cap = safe_leg_caps(position, submitted, battery, recovery)
    inc = charge_change(position, battery)
    add = charge_change(position - buy_cap, battery) - inc
    take = inc - charge_change(position + sell_cap, battery)
    buy, sell = np.where((add[:, None] > 0.) & (take[None, :] > 0.))
    different = buy != sell
    buy, sell = buy[different], sell[different]
    common = np.minimum(add[buy], take[sell])
    buy, sell = np.tile(buy, 2), np.tile(sell, 2)
    effect = np.concatenate((.5 * common, common))
    request_buy = np.clip(position[buy] - net_for_charge(inc[buy] + effect, battery), 0., buy_cap[buy])
    request_sell = np.clip(net_for_charge(inc[sell] - effect, battery) - position[sell], 0., sell_cap[sell])
    sizes = np.floor(np.column_stack((request_buy, request_sell)) / LOT_MWH + 1e-8) * LOT_MWH
    keep = (sizes > 0.).all(axis=1)
    return buy[keep], sell[keep], sizes[keep]


def physical_cost(net, costs, import_fee):
    imports, exports = np.maximum(0., -net), np.maximum(0., net)
    charges = metered_charges(imports, exports, costs)
    return sum(charges.values()) + wear_charges(exports, np.full_like(exports, .25), costs) + import_fee * imports


def scenario_utility(gains):
    count = int(np.ceil(gains.shape[-1] / 10.))
    return .8 * gains.mean(axis=-1) + .2 * np.sort(gains, axis=-1)[..., :count].mean(axis=-1)


def pair_shortlist(study, position, battery, candidate, quotes, paths, anchor, premium):
    """Rank pairs cheaply, then use full charge recovery to compare shortlisted bids."""
    buy, sell, sizes = candidate
    up, down = anchor[-1] - premium[1], anchor[-1] + premium[0]
    after = battery.initial_soc_mwh + charge_change(position, battery).sum()
    forecast_end = np.full((len(buy), len(paths.prices)), after)
    last_net = np.full_like(forecast_end, position[-1])
    cash = np.zeros_like(forecast_end)
    fees = study.auction.final_import_fee_eur_mwh
    for sign, periods, volume, limits in ((-1, buy, sizes[:, 0], quotes[0]), (1, sell, sizes[:, 1], quotes[1])):
        price = paths.prices[:, periods].T
        book = paths.opposing_volume_mw[:, periods].transpose(1, 0, 2)
        filled = clear_bids(sign * volume[:, None] / .25, limits[periods, None], price,
                            book[..., 1], book[..., 0], .25, study.auction)
        scheduled = position[periods, None]
        net = scheduled + filled
        forecast_end += charge_change(net, battery) - charge_change(scheduled, battery)
        last_net += np.where(periods[:, None] == len(position) - 1, filled, 0.)
        cash += filled * price - np.abs(filled) * study.auction.fee_eur_mwh
        cash -= np.maximum(filled, 0.) * study.costs.sale_tax(price, ROOT)
        cash -= physical_cost(net, study.costs, fees) - physical_cost(scheduled, study.costs, fees)
    # This first pass puts all charge recovery in the last quarter. The
    # final score replays feasible recovery over the entire approved window.
    adjusted = net_for_charge(charge_change(last_net, battery) + battery.target_soc_mwh - forecast_end, battery)
    deviation = adjusted - last_net
    cash += deviation * np.where(deviation > 0., up, down)
    cash -= physical_cost(adjusted, study.costs, fees) - physical_cost(last_net, study.costs, fees)
    ranked = np.argsort(-scenario_utility(cash), kind="stable")
    keys = np.column_stack((buy[ranked], sell[ranked], sizes[ranked]))
    _, first = np.unique(keys, axis=0, return_index=True)
    return ranked[np.sort(first)[:SHORTLIST]]


def select_pair(study, timeline, position, battery, stage, paths, offered, limits):
    rows, quantiles, (depth, premium, _) = stage
    if not rows.index.equals(timeline):
        raise ValueError("The pair search requires the complete IDA2 delivery timeline")
    recovery = recovery_index(timeline)
    caps = np.asarray(submitted_caps(depth, battery, study.auction)) / 4.
    quotes = auction_quote_limits(quantiles, study.auction)
    anchor = rows["da_price"].to_numpy()
    buy, sell, sizes = candidate_pairs(position, caps, battery, recovery)
    audit = {"action": "current", "expected_gain_eur": 0., "pairs": len(buy)}
    if not len(buy):
        return (offered, limits), audit

    cache = {}

    def values(order, prices):
        fills, cash = project_joint_fills(ROOT, np.arange(len(timeline)), order, prices, paths, study.costs, study.auction)
        charges = []
        recovery_errors = []
        for signed in fills:
            key = signed.tobytes()
            if key not in cache:
                net = position + signed
                mark = settled_position_value(net, study, battery, recovery, anchor, premium)
                closing = battery.initial_soc_mwh + charge_change(net, battery).sum()
                cache[key] = (mark, abs(closing - battery.target_soc_mwh))
            mark, error = cache[key]
            charges.append(mark)
            recovery_errors.append(error)
        return cash + np.asarray(charges), float(np.mean(recovery_errors))

    baseline, base_error = values(offered, limits)
    ranking = pair_shortlist(study, position, battery, (buy, sell, sizes), quotes, paths, anchor, premium)
    choice, best = (offered, limits), MIN_GAIN_EUR
    for i in ranking:
        order, price = np.zeros(len(timeline)), np.full(len(timeline), np.nan)
        order[[buy[i], sell[i]]] = np.array([-1., 1.]) * sizes[i] / .25
        price[[buy[i], sell[i]]] = quotes[0][buy[i]], quotes[1][sell[i]]
        if not robust_portfolio(position, order, battery, recovery):
            raise ValueError("A shortlisted pair fails the independent partial-fill check")
        forecast, error = values(order, price)
        gain = float(scenario_utility(forecast - baseline))
        if gain > best and error <= max(.35, base_error + .10):
            choice, best = (order, price), gain
            audit.update(action="new_pair", expected_gain_eur=gain, buy_quarter=int(rows["quarter"].iat[buy[i]]),
                         sell_quarter=int(rows["quarter"].iat[sell[i]]), expected_error_mwh=error,
                         buy_mwh=float(sizes[i, 0]), sell_mwh=float(sizes[i, 1]))
    return choice, audit


def known_paths(stage):
    rows = stage[0]
    price = rows["ida_price"].to_numpy()
    book = rows[["ida_sell_volume", "ida_buy_volume"]].to_numpy()
    if not rows["ida_status"].eq("cleared").all() or not (np.isfinite(price).all() and np.isfinite(book).all()):
        return None
    return AuctionScenarios(price[None, :], book[None, :, :])


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "forecast_paths": PATH_COUNT, "shortlist": SHORTLIST, "minimum_gain_eur": MIN_GAIN_EUR}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        if OUTCOME_PROBE in args.policies or read_json(args.selection) != settings:
            raise ValueError("Historical evaluation requires a frozen forecast policy")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, history_audit = calibration_history(study)
    decisions = []

    def options_for_day(policy, day, _index, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        rows, estimates, (depth, _, _) = stage
        if policy == OUTCOME_PROBE:
            paths, release = known_paths(stage), {}
        else:
            paths, release = price_and_depth(day, rows["gate"].iat[0], rows["da_price"].to_numpy(), estimates,
                                            depth, rows["quarter"].to_numpy(), history, PATH_COUNT)
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, delivery, position, offered, limits):
            choice, audit = select_pair(study, delivery, position, battery, stage, paths, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **release, **audit})
            return choice

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "outcome_probe_uses_unavailable_prices": OUTCOME_PROBE in args.policies,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "fill_history": history_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        row = metrics[policy]
        print(f"{policy}: {row['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=(POLICY, OUTCOME_PROBE), nargs="+", default=[POLICY, OUTCOME_PROBE])
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
