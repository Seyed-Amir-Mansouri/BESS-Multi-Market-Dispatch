"""Compare proportional fill estimates with exact lot clearing in IDA2 sizing."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits, clear_bids, price_fill_fraction
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_execution_calibration import calibration_history, price_and_depth
from experiments.ida2_paired_cycles import code_fingerprint as pair_fingerprint, physical_cost, safe_leg_caps


ROOT = Market.IDA2
POLICIES = ("proportional_lots", "exact_clearing_lots")
PATH_COUNT = 32
PRICE_SHRINK = .50
SECONDS = 6.
MIN_GAIN_EUR = 1.50
TAIL = .10


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + pair_fingerprint().encode()).hexdigest()


def simulated_fills(volumes, limits, prices, book, offered_at_max, assumptions, exact):
    """Return signed MWh for each order size under each forecast path."""
    offered = np.asarray(volumes)
    if exact:
        return clear_bids(offered, limits, prices, book[..., 1], book[..., 0], .25, assumptions)
    sale = offered > 0.
    improvement = np.where(sale, prices - limits, limits - prices)
    price_fraction = price_fill_fraction(improvement, assumptions.marginal_fill)
    depth = np.where(sale, book[..., 1], book[..., 0])
    capped_mw = np.floor(np.maximum(depth, 0.) * assumptions.opposing_volume_share * 10. + 1e-7) / 10.
    ratio = np.divide(capped_mw, offered_at_max, out=np.zeros_like(capped_mw), where=offered_at_max > 0.)
    return offered * np.minimum(price_fraction, ratio) / 4.


def marginal_cash(study, position, filled, price):
    fees = study.auction
    cash = filled * price - np.abs(filled) * fees.fee_eur_mwh
    cash -= np.maximum(filled, 0.) * study.costs.sale_tax(price, ROOT)
    return cash + physical_cost(position, study.costs, fees.final_import_fee_eur_mwh) - physical_cost(
        position + filled, study.costs, fees.final_import_fee_eur_mwh)


def operating_bounds(battery, recovery, length):
    low, high = np.zeros(length), np.full(length, battery.usable_mwh)
    target = battery.target_soc_mwh
    low[-1], high[-1] = max(0., target - TOLERANCE_MWH), min(battery.usable_mwh, target + TOLERANCE_MWH)
    if recovery:
        time_left = (length - recovery) / 4.
        low[recovery - 1] = max(0., target - time_left * battery.import_mw * battery.charge_efficiency)
        high[recovery - 1] = min(battery.usable_mwh, target + time_left * battery.export_mw / battery.discharge_efficiency)
    return low, high


def lot_options(study, position, battery, market_caps, recovery, quotes, paths, exact):
    safe = safe_leg_caps(position, market_caps / 4., battery, recovery)
    base = charge_change(position, battery)
    options = {}
    for direction, side in ((-1, 0), (1, 1)):
        for period in np.flatnonzero(safe[side] > 0.):
            lots = np.arange(1, int(round(safe[side, period] / LOT_MWH)) + 1)
            quantity = LOT_MWH * lots
            price = paths.prices[:, period]
            depth = paths.opposing_volume_mw[:, period]
            filled = simulated_fills(4. * direction * quantity[:, None], quotes[side][period], price, depth,
                                     market_caps[side, period], study.auction, exact)
            # Larger sizes with the same fills consume more protected room.
            useful = np.any(np.diff(filled, axis=0, prepend=np.zeros((1, len(price)))) != 0., axis=1)
            for amount, exposure in zip(quantity[useful], filled[useful], strict=True):
                maximum = charge_change(position[period] + direction * amount, battery) - base[period]
                charge = charge_change(position[period] + exposure, battery) - base[period]
                cash = marginal_cash(study, position[period], exposure, price)
                options[period, direction, int(round(amount / LOT_MWH))] = (maximum, charge, cash)
    return options


def utility(net, risk_weight):
    target_count = len(net) * TAIL
    weights = np.clip(target_count - np.arange(len(net)), 0., 1.)
    return (1. - risk_weight) * net.mean() + risk_weight * (weights @ np.sort(net)) / target_count


def price_recovery(study, battery, anchor, premium):
    late = np.abs(anchor[-4:]).mean()
    deficit = (late + premium[0] + study.costs.marginal_import_eur_mwh) / battery.charge_efficiency
    surplus = (late + premium[1] + study.costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency
    return deficit, surplus


def lot_model(options, position, battery, recovery, settle_rates, scenarios, risk_weight):
    model = pyo.ConcreteModel()
    model.orders = pyo.Set(initialize=tuple(options), dimen=3)
    model.submit = pyo.Var(model.orders, domain=pyo.Binary)
    grouped = {t: [] for t in range(len(position))}
    for key in options:
        grouped[key[0]].append(key)
    model.direction = pyo.ConstraintList()
    model.charge_limits = pyo.ConstraintList()
    used = charge_change(position, battery)
    state = battery.initial_soc_mwh + np.cumsum(used)
    low, high = operating_bounds(battery, recovery, len(position))
    prefix = {-1: [], 1: []}
    for t, choices in grouped.items():
        if choices:
            model.direction.add(pyo.quicksum(model.submit[k] for k in choices) <= 1.)
            for key in choices:
                prefix[key[1]].append(options[key][0] * model.submit[key])
        if prefix[-1]:
            model.charge_limits.add(state[t] + pyo.quicksum(prefix[-1]) <= high[t] + 1e-8)
        if prefix[1]:
            model.charge_limits.add(state[t] + pyo.quicksum(prefix[1]) >= low[t] - 1e-8)
    model.path = pyo.RangeSet(0, scenarios - 1)
    model.recovery = pyo.Var(model.path, domain=pyo.NonNegativeReals)
    model.deficit = pyo.ConstraintList()
    model.excess = pyo.ConstraintList()
    model.net = pyo.Expression(model.path)
    for k in model.path:
        gap = battery.target_soc_mwh - state[-1] - pyo.quicksum(v[1][k] * model.submit[key] for key, v in options.items())
        model.deficit.add(model.recovery[k] >= settle_rates[0] * gap)
        model.excess.add(model.recovery[k] >= -settle_rates[1] * gap)
        model.net[k] = pyo.quicksum(v[2][k] * model.submit[key] for key, v in options.items()) - model.recovery[k]
    model.tail_threshold = pyo.Var(domain=pyo.Reals)
    model.shortfall = pyo.Var(model.path, domain=pyo.NonNegativeReals)
    model.tail = pyo.Constraint(model.path, rule=lambda m, k: m.shortfall[k] >= m.tail_threshold - m.net[k])
    mean = sum(model.net.values()) / scenarios
    tail = model.tail_threshold - sum(model.shortfall.values()) / (TAIL * scenarios)
    submitted = pyo.quicksum(LOT_MWH * key[2] * model.submit[key] for key in options)
    model.objective = pyo.Objective(expr=(1. - risk_weight) * mean + risk_weight * tail - 1e-4 * submitted, sense=pyo.maximize)
    return model


def forecast_value(study, position, battery, rates, market_caps, offered, limits, paths, exact):
    caps = np.where(offered > 0., market_caps[1], market_caps[0])
    filled = simulated_fills(offered, limits, paths.prices, paths.opposing_volume_mw, caps, study.auction, exact)
    cash = marginal_cash(study, position, filled, paths.prices).sum(axis=1)
    error = battery.target_soc_mwh - battery.initial_soc_mwh - charge_change(position + filled, battery).sum(axis=1)
    return utility(cash - np.maximum(rates[0] * error, -rates[1] * error), study.settings["risk_weight"]), filled


def optimize(study, timeline, position, battery, stage, paths, original, exact):
    rows, estimates, (depth, premium, _) = stage
    if not rows.index.equals(timeline):
        raise ValueError("IDA2 price paths must use the complete delivery timeline")
    recovery = recovery_index(timeline)
    market_caps = np.asarray(submitted_caps(depth, battery, study.auction))
    quotes = auction_quote_limits(estimates, study.auction)
    rates = price_recovery(study, battery, rows["da_price"].to_numpy(), premium)
    options = lot_options(study, position, battery, market_caps, recovery, quotes, paths, exact)
    know, actual_paths = forecast_value(study, position, battery, rates, market_caps, *original, paths, True)
    proportional, forecast_paths = forecast_value(study, position, battery, rates, market_caps, *original, paths, False)
    audit = {"action": "current", "lot_options": len(options), "reference_fill_gap_mwh": float(
        (np.abs(actual_paths) - np.abs(forecast_paths)).sum(axis=1).mean()),
        "reference_value_exact_eur": know, "reference_value_proportional_eur": proportional}
    if not options:
        return original, audit
    model = lot_model(options, position, battery, recovery, rates, len(paths.prices), study.settings["risk_weight"])
    name, backend = study.solver
    time_limit = "TimeLimit" if name == "gurobi" else "time_limit"
    result = backend.solve(model, load_solutions=False, options={time_limit: SECONDS})
    audit["solver_status"] = str(result.solver.termination_condition)
    if not len(result.solution):
        return original, audit
    model.solutions.load_from(result)
    bid = np.zeros(len(position))
    for key in model.orders:
        if pyo.value(model.submit[key]) > .5:
            bid[key[0]] = key[1] * key[2] / 10.
    limit = np.where(bid > 0., quotes[1], np.where(bid < 0., quotes[0], np.nan))
    if not robust_portfolio(position, bid, battery, recovery):
        raise ValueError("The chosen lot portfolio failed the separate partial-fill check")
    expected, _ = forecast_value(study, position, battery, rates, market_caps, bid, limit, paths, exact)
    revised, _ = forecast_value(study, position, battery, rates, market_caps, bid, limit, paths, True)
    gain = expected - (know if exact else proportional)
    audit.update(expected_gain_eur=gain, exact_gain_eur=revised - know)
    if gain <= MIN_GAIN_EUR or np.array_equal(bid, original[0]):
        return original, audit
    audit.update(action="revise", submitted_mwh=float(np.abs(bid).sum() / 4.))
    return (bid, limit), audit


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": args.policies, "code_sha256": code_fingerprint(),
                "forecast_paths": PATH_COUNT, "price_shrink": PRICE_SHRINK, "minimum_gain_eur": MIN_GAIN_EUR, "solver_seconds": SECONDS}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark):
            raise ValueError("Evaluation requires a frozen rule and the linked historical benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("Historical replay must match the development selection")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    history, history_audit = calibration_history(study)
    cache, decisions = {}, []

    def options_for_day(policy, day, _i, stage):
        if stage[2] is None:
            return {"auction_scenario_policy": auction_paths}
        rows, estimates, (depth, _, _) = stage
        if day not in cache:
            paths, release = price_and_depth(day, rows["gate"].iat[0], rows["da_price"].to_numpy(), estimates,
                                             depth, rows["quarter"].to_numpy(), history, PATH_COUNT)
            if paths is not None:
                median = estimates[:, 4]
                paths = AuctionScenarios(median + PRICE_SHRINK * (paths.prices - median), paths.opposing_volume_mw)
            cache[day] = paths, release
        paths, release = cache[day]
        if paths is None:
            return {"auction_scenario_policy": auction_paths}
        targets = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=targets["opening_soc_mwh"], terminal_soc_mwh=targets["closing_soc_mwh"])

        def choose(_market, delivery, position, offered, limits):
            result, audit = optimize(study, delivery, position, battery, stage, paths, (offered, limits), policy == POLICIES[1])
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **release, **audit})
            return result

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: choose}}

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "targets": {policy: target_checks(metrics[policy]) for policy in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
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
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
