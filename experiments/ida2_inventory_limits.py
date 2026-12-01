"""Test exact partial-fill inventory limits and executable IDA2 lot sizes."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index
from bess_optimizer.auction_stack import auction_order
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import LOT_MWH
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases


POLICIES = ("exact_sell_limit", "exact_inventory_limits", "exact_executable_lots")
EPS = 1e-8


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + replay_fingerprint().encode()).hexdigest()


def use_exact_buy_inventory(model, position, battery):
    """Use exact charge change when all buys can reverse a scheduled export."""
    limits = {t: min(model.buy[t].ub, position[t] + battery.import_mw / 4.) for t in model.period}
    crosses = [t for t in model.period if position[t] > EPS and limits[t] > position[t] + EPS]
    model.crossing_buy = pyo.Block(crosses)
    for t in crosses:
        # This is the upper-SOC path. Every buy fills and all sells are rejected.
        block = model.crossing_buy[t]
        block.is_charge = pyo.Var(domain=pyo.Binary)
        block.charge = pyo.Var(bounds=(0., limits[t] - position[t]))
        block.discharge = pyo.Var(bounds=(0., position[t]))
        block.charge_limit = pyo.Constraint(expr=block.charge <= block.charge.ub * block.is_charge)
        block.discharge_limit = pyo.Constraint(expr=block.discharge <= block.discharge.ub * (1. - block.is_charge))
        block.position = pyo.Constraint(expr=block.discharge - block.charge == position[t] - model.buy[t])
        prior = battery.initial_soc_mwh if t == 0 else model.soc_high[t - 1]
        block.inventory = pyo.Constraint(expr=model.soc_high[t] == prior + battery.charge_efficiency * block.charge
                                         - block.discharge / battery.discharge_efficiency)
        model.upper_soc[t].deactivate()
    return len(crosses)


def enforce_bid_lots(model):
    """Size bids in the same 0.1 MW increments accepted by the execution replay."""
    sides = {"buy": model.buy, "sell": model.sell}
    bounds = {(side, t): int(np.floor(q[t].ub / LOT_MWH + EPS)) for side, q in sides.items() for t in model.period if q[t].ub > 0.}
    for (side, t), maximum in bounds.items():
        if not maximum:
            sides[side][t].fix(0.)
    model.executable_lots = pyo.Var([key for key, maximum in bounds.items() if maximum], domain=pyo.NonNegativeIntegers,
                                    bounds=lambda m, side, t: (0, bounds[side, t]))
    model.lot_volume = pyo.Constraint(model.executable_lots.index_set(),
                                      rule=lambda m, side, t: sides[side][t] == LOT_MWH * model.executable_lots[side, t])


class InventorySolver:
    def __init__(self, backend, position, battery, lots, audit):
        self.backend = backend
        self.position = position
        self.battery = battery
        self.lots = lots
        self.audit = audit

    def solve(self, model, **kwargs):
        self.audit["buy_crossing_periods"] = use_exact_buy_inventory(model, self.position, self.battery)
        if self.lots:
            enforce_bid_lots(model)
        return self.backend.solve(model, **kwargs)


def inventory_slack(position, offered, battery):
    sells, buys = np.maximum(offered, 0.) / 4., -np.minimum(offered, 0.) / 4.
    base = charge_change(position, battery)
    sell_saving = charge_change(position + sells, battery) - (base - sells / battery.discharge_efficiency)
    buy_slope = np.where(position <= 0., battery.charge_efficiency, 1. / battery.discharge_efficiency)
    buy_saving = base + buy_slope * buys - charge_change(position - buys, battery)
    closing = battery.initial_soc_mwh + base.sum()
    conservative_low = closing - sells.sum() / battery.discharge_efficiency
    conservative_high = closing + (buy_slope * buys).sum()
    return {"excess_sell_reservation_mwh": max(0., float(sell_saving.sum())),
            "excess_buy_reservation_mwh": max(0., float(buy_saving.sum())),
            "near_sell_limit": bool(conservative_low - (battery.target_soc_mwh - TOLERANCE_MWH) < .03),
            "near_buy_limit": bool(battery.target_soc_mwh + TOLERANCE_MWH - conservative_high < .03)}


def hooks(study, day, policy, stage, audit):
    if stage[2] is None:
        return {"auction_scenario_policy": auction_paths}
    stored = study.control.loc[day]
    battery = replace(study.battery, initial_soc_mwh=stored["opening_soc_mwh"], terminal_soc_mwh=stored["closing_soc_mwh"])

    def choose(_market, delivery, position, offered, limits):
        rows, estimates, (depth, premium, _) = stage
        eligible = np.ones(len(delivery), dtype=bool)

        def exact_sell(_market, economics, risk):
            return replace(economics, exact_sell_soc=eligible), risk

        audit.update(inventory_slack(position, offered, battery))
        solver = study.solver
        if policy != "exact_sell_limit":
            name, backend = solver
            solver = name, InventorySolver(backend, position, battery, policy == "exact_executable_lots", audit)
        median = rows, estimates, (depth, premium, estimates[:, 4][None, :])
        result = auction_order(median, delivery, position, battery, study.costs, study.auction, solver,
                               study.settings["risk_weight"], TOLERANCE_MWH, market=Market.IDA2,
                               recovery_start=recovery_index(delivery), economics_policy=exact_sell)
        audit["changed"] = bool(not np.array_equal(offered, result[0]))
        audit["submitted_volume_change_mwh"] = float((np.abs(result[0]).sum() - np.abs(offered).sum()) / 4.)
        return result

    return {"auction_scenario_policy": auction_paths, "auction_order_policies": {Market.IDA2: choose}}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies),
                "code_sha256": code_fingerprint(), "bid_lot_mwh": LOT_MWH}
    if not development:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or args.selection is None or args.benchmark is None:
            raise ValueError("Historical evaluation requires a frozen rule and the linked benchmark")
        if read_json(args.selection) != settings:
            raise ValueError("The settings must match the development version")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    decisions = []

    def options_for_day(policy, day, index, stage):
        audit = {"date": day.strftime("%Y-%m-%d"), "policy": policy}
        decisions.append(audit)
        return hooks(study, day, policy, stage, audit)

    daily, audit = replay_cases(study, known, args.policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    if development:
        write_json(args.output / "development_settings.json", settings)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "settings": settings,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", audit)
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
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
