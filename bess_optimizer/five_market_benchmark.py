"""Optimize hindsight trades under the rolling replay's public-tape fill assumptions."""

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from numbers import Real
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .auction_history import confirmed_issues
from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction
from .dispatch import Battery, TradingCosts, battery_model, make_solver
from .ida1 import AuctionAssumptions, BASELINE, auction_quote_limits, bid_limits, clear_bids, scheduled_dispatch
from .market import Market, continuous_gate
from .omie import atomic_write
from .rolling_continuous import RECENT, STEP, archive_days, continuous_windows, fills_in_window, read_tape, reopening_time

LOT_MWH = 0.025


@dataclass(frozen=True)
class Opportunity:
    period: int
    buy_mwh: float
    sell_mwh: float
    buy_cost: float
    sell_credit: float


@dataclass(frozen=True)
class TradingBatch:
    time: pd.Timestamp
    orders: tuple[Opportunity, ...]
    market: str
    result_at: pd.Timestamp | None = None


@dataclass(frozen=True)
class BenchmarkSolution:
    feasible_eur: float | None
    upper_eur: float


@dataclass(frozen=True)
class FixedReserve:
    schedule_mwh: np.ndarray
    trading_eur: float
    capacity_eur: float
    award_mw: np.ndarray
    fractions: np.ndarray
    rates: np.ndarray
    export_first: bool


def auction_opportunities(stage, timeline, battery, assumptions, *, quote_quantiles=()):
    rows, estimates, inputs = stage
    if inputs is None:
        return ()
    volume, _, _ = inputs
    buy_mw, sell_mw = submitted_caps(volume, battery, assumptions)
    prices = rows["ida_price"].where(rows["ida_status"].eq("cleared")).to_numpy()
    choices = [auction_quote_limits(estimates, assumptions, q) for q in (None, *quote_quantiles)]
    buy_limit = np.maximum.reduce([limits[0] for limits in choices])
    sell_limit = np.minimum.reduce([limits[1] for limits in choices])
    buy = -clear_bids(-buy_mw, buy_limit, prices,
                      rows["ida_buy_volume"].to_numpy(), rows["ida_sell_volume"].to_numpy(), 0.25, assumptions)
    sell = clear_bids(sell_mw, sell_limit, prices,
                      rows["ida_buy_volume"].to_numpy(), rows["ida_sell_volume"].to_numpy(), 0.25, assumptions)
    periods = timeline.get_indexer(rows.index)
    if (periods < 0).any():
        raise ValueError("Auction products do not align with the battery delivery timeline")
    return tuple(Opportunity(int(periods[i]), buy[i], sell[i], prices[i] + assumptions.fee_eur_mwh,
                             prices[i] - assumptions.fee_eur_mwh) for i in np.flatnonzero((buy > 0) | (sell > 0)))


def submitted_caps(volume, battery, assumptions):
    caps = np.floor(volume * assumptions.opposing_volume_share * 10 + 1e-7) / 10
    capped = np.minimum(caps, [battery.import_mw, battery.export_mw])
    return (np.floor(capped * 10 + 1e-7) / 10).T


def continuous_batches(timeline, tape, start, stop, anchor, battery, assumptions, slippage):
    windows = continuous_windows(timeline, tape, start, stop, anchor, assumptions.opposing_volume_share,
                                 use_recent=True, require_reopening_prints=True)
    for decision, estimates, volume, _, closes in windows:
        buy_limit = bid_limits(estimates[:, 4], -1, assumptions)
        sell_limit = bid_limits(estimates[:, 4], 1, assumptions)
        buy_mw, sell_mw = submitted_caps(volume, battery, assumptions)
        orders = []
        for t in np.flatnonzero((buy_mw > 0) | (sell_mw > 0)):
            expiry = min(decision + STEP, stop, closes[t])
            buy = -fills_in_window(tape, t, decision, expiry, -buy_mw[t], buy_limit[t],
                                   assumptions.opposing_volume_share, slippage)
            sell = fills_in_window(tape, t, decision, expiry, sell_mw[t], sell_limit[t],
                                   assumptions.opposing_volume_share, slippage)
            if buy > 0 or sell > 0:
                orders.append(Opportunity(int(t), buy, sell, buy_limit[t] + assumptions.fee_eur_mwh,
                                          sell_limit[t] - assumptions.fee_eur_mwh))
        if orders:
            yield TradingBatch(decision, tuple(orders), "Continuous")


def available_batches(day, timeline, stages, tape, anchor, battery, auctions, continuous, slippage, *, reserve_known_at=None,
                      quote_quantiles=()):
    earliest = stages[Market.IDA1][day][0]
    issue = confirmed_issues(earliest["volume_report_issued_at"], Market.DAY_AHEAD.auction_gate(day.date()))
    da_published = issue.max() if issue.notna().all() else pd.NaT
    reopening = None
    for market in AUCTIONS:
        stage = stages[market][day]
        gate = stage[0]["gate"].iat[0]
        if reopening is not None and pd.notna(da_published):
            start = max(reopening, da_published)
            if reserve_known_at is not None:
                start = max(start, reserve_known_at)
            yield from continuous_batches(timeline, tape, start, gate, anchor,
                                          battery, continuous, slippage)
        orders = () if reserve_known_at is not None and market == Market.IDA1 else auction_opportunities(
            stage, timeline, battery, auctions, quote_quantiles=quote_quantiles,
        )
        if orders:
            issued = stage[0]["ida_published_at"]
            published = issued.max() if issued.notna().all() else pd.NaT
            yield TradingBatch(gate, orders, market.value, published)
        reopening = reopening_time(stage, gate)
    if pd.notna(da_published):
        last = pd.Timestamp(continuous_gate(timeline[-1]))
        yield from continuous_batches(timeline, tape, max(reopening, da_published), last, anchor,
                                      battery, continuous, slippage)


def reserve_meter(model, t, scheduled, reserve, battery):
    up, down = reserve.fractions[t]
    sequence = [(up, reserve.award_mw[t, 0]), (max(0., 1 - up - down), 0.), (down, -reserve.award_mw[t, 1])]
    if not reserve.export_first:
        sequence.reverse()
    segments = [(fraction, delta_mw) for fraction, delta_mw in sequence if fraction > 0]
    block = model.activation[t]
    block.segment = pyo.RangeSet(0, len(segments) - 1)
    block.charge = pyo.Var(block.segment, domain=pyo.NonNegativeReals)
    block.discharge = pyo.Var(block.segment, domain=pyo.NonNegativeReals)
    block.charging = pyo.Var(block.segment, domain=pyo.Binary)
    block.balance = pyo.ConstraintList()
    soc = model.soc[t - 1] if t else battery.initial_soc_mwh
    for index, (fraction, delta_mw) in enumerate(segments):
        duration = fraction * 0.25
        charge, discharge = block.charge[index], block.discharge[index]
        block.balance.add(discharge - charge == fraction * scheduled + delta_mw * duration)
        block.balance.add(charge <= battery.import_mw * duration * block.charging[index])
        block.balance.add(discharge <= battery.export_mw * duration * (1 - block.charging[index]))
        soc = soc + charge * battery.charge_efficiency - discharge / battery.discharge_efficiency
        block.balance.add(pyo.inequality(0, soc, battery.usable_mwh))
    model.import_limit[t].deactivate()
    model.export_limit[t].deactivate()
    block.balance.add(sum(block.charge.values()) == model.charge[t])
    block.balance.add(sum(block.discharge.values()) == model.discharge[t])


def build_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                    *, fixed_day_ahead=None, fractional_lots=False, fixed_reserve=None,
                    opening_bounds=None, closing_bounds=None):
    """Build one day of realized trading and expose its charge endpoints for linking."""
    if (opening_bounds is not None or closing_bounds is not None) and (fixed_day_ahead is not None or fixed_reserve is not None):
        raise ValueError("Variable charge endpoints require a free day-ahead schedule")
    periods = len(prices)
    hours = np.full(periods, 0.25)
    model = pyo.ConcreteModel()
    if opening_bounds is not None:
        model.opening_soc = pyo.Var(bounds=opening_bounds)
        opening = model.opening_soc
    else:
        opening = battery.initial_soc_mwh
    model.transfer_attributes_from(battery_model(hours, battery, opening_soc=opening, fix_terminal=closing_bounds is None))
    if closing_bounds is not None:
        model.soc[periods - 1].bounds = closing_bounds
        target = model.soc[periods - 1]
    else:
        target = battery.target_soc_mwh
    max_buy, max_sell = battery.import_mw / 4, battery.export_mw / 4
    if fixed_reserve is not None:
        if fixed_day_ahead is not None or fixed_reserve.award_mw[recovery_start:].any():
            raise ValueError("Fixed reserve already sets the energy position and requires reserve-free recovery")
        checked = scheduled_dispatch(fixed_reserve.schedule_mwh, hours, battery, solver)
        imports, exports, inventory = list(checked.imported_mwh), list(checked.exported_mwh), list(checked.soc_mwh)
        low, high = fixed_reserve.schedule_mwh.copy(), fixed_reserve.schedule_mwh.copy()
        signed_cash = fixed_reserve.award_mw * fixed_reserve.fractions * fixed_reserve.rates * hours[:, None]
        da_profit = fixed_reserve.trading_eur + fixed_reserve.capacity_eur + (signed_cash[:, 0] - signed_cash[:, 1]).sum()
    elif fixed_day_ahead is None:
        model.da = pyo.Block(concrete=True)
        model.da.transfer_attributes_from(battery_model(hours, battery, opening_soc=opening,
                                                        fix_terminal=closing_bounds is None))
        if closing_bounds is not None:
            model.da.closing_soc = pyo.Constraint(expr=model.da.soc[periods - 1] == target)
        imports = list(model.da.charge.values())
        exports = list(model.da.discharge.values())
        inventory = list(model.da.soc.values())
        low, high = np.full(periods, -max_buy), np.full(periods, max_sell)
    else:
        checked = scheduled_dispatch(fixed_day_ahead, hours, battery, solver)
        if not np.isclose(checked.soc_mwh[-1], battery.target_soc_mwh, atol=1e-6, rtol=0):
            raise ValueError("The fixed day-ahead schedule must reach its closing charge target")
        imports = list(checked.imported_mwh)
        exports = list(checked.exported_mwh)
        inventory = list(checked.soc_mwh)
        low, high = fixed_day_ahead.copy(), fixed_day_ahead.copy()
    if fixed_reserve is None:
        da_profit = sum(prices[t] * (exports[t] - imports[t]) for t in range(periods))
    model.batch = pyo.Block(range(len(batches)))
    trading_profit = 0
    pending_auctions = []
    lot_domain = pyo.NonNegativeReals if fractional_lots else pyo.NonNegativeIntegers

    for index, batch in enumerate(batches):
        block = model.batch[index]
        orders = {order.period: order for order in batch.orders}
        if len(orders) != len(batch.orders):
            raise ValueError("Allow only one order per market, decision time and contract")
        block.contract = pyo.Set(initialize=sorted(orders))
        block.buy = pyo.Var(block.contract, domain=lot_domain,
                            bounds=lambda b, t: (0, int(round(orders[t].buy_mwh / LOT_MWH))))
        block.sell = pyo.Var(block.contract, domain=lot_domain,
                             bounds=lambda b, t: (0, int(round(orders[t].sell_mwh / LOT_MWH))))
        # Opposite fills at the same decision can be canceled without changing
        # inventory. A side binary is only needed when canceling would lose cash.
        both = [t for t, order in orders.items() if order.buy_mwh and order.sell_mwh and order.buy_cost < order.sell_credit]
        block.is_buy = pyo.Var(both, domain=pyo.Binary)
        block.choice = pyo.ConstraintList()
        total_lots = sum(block.buy.values()) + sum(block.sell.values())
        max_lots = sum(block.buy[t].ub + block.sell[t].ub for t in orders)
        for release, submitted in pending_auctions:
            if pd.isna(release) or release >= batch.time:
                block.choice.add(total_lots <= max_lots * (1 - submitted))
        if batch.result_at is not None:
            block.submitted = pyo.Var(domain=pyo.Binary)
            block.choice.add(total_lots <= max_lots * block.submitted)
            pending_auctions.append((batch.result_at, block.submitted))
        for t in both:
            block.choice.add(block.buy[t] <= block.buy[t].ub * block.is_buy[t])
            block.choice.add(block.sell[t] <= block.sell[t].ub * (1 - block.is_buy[t]))

        # Periods without a new fill retain the expressions from the preceding batch.
        previous = {t: exports[t] - imports[t] for t in orders}
        for t, order in orders.items():
            low[t] = max(-max_buy, low[t] - order.buy_mwh)
            high[t] = min(max_sell, high[t] + order.sell_mwh)
        crossing = [t for t in orders if low[t] < -1e-9 and high[t] > 1e-9]
        block.charge = pyo.Var(crossing, bounds=lambda b, t: (0, -low[t]))
        block.discharge = pyo.Var(crossing, bounds=lambda b, t: (0, high[t]))
        block.charging = pyo.Var(crossing, domain=pyo.Binary)
        block.position = pyo.ConstraintList()
        for t, order in orders.items():
            net = previous[t] + LOT_MWH * (block.sell[t] - block.buy[t])
            if fixed_reserve is not None:
                committed_up, committed_down = fixed_reserve.award_mw[t] * hours[t]
                block.position.add(pyo.inequality(-max_buy + committed_down, net, max_sell - committed_up))
            if t in crossing:
                imports[t], exports[t] = block.charge[t], block.discharge[t]
                block.position.add(imports[t] <= -low[t] * block.charging[t])
                block.position.add(exports[t] <= high[t] * (1 - block.charging[t]))
                block.position.add(exports[t] - imports[t] == net)
            else:
                block.position.add(pyo.inequality(-max_buy, net, max_sell))
                imports[t], exports[t] = (-net, 0) if high[t] <= 1e-9 else (0, net)
            trading_profit += LOT_MWH * (order.sell_credit * block.sell[t] - order.buy_cost * block.buy[t])

        first = min(orders)
        affected = range(first, periods)
        block.soc = pyo.Var(affected, bounds=(0, battery.usable_mwh))
        block.inventory = pyo.ConstraintList()
        previous_soc = inventory[first - 1] if first else opening
        for t in affected:
            delta = battery.charge_efficiency * imports[t] - exports[t] / battery.discharge_efficiency
            block.inventory.add(block.soc[t] == previous_soc + delta)
            previous_soc = block.soc[t]
            inventory[t] = previous_soc
        end = block.soc[periods - 1]
        block.end_margin = pyo.ConstraintList()
        block.end_margin.add(end >= target - tolerance)
        block.end_margin.add(end <= target + tolerance)
        if recovery_start > first:
            remaining = hours[recovery_start:].sum()
            checkpoint = block.soc[recovery_start - 1]
            block.end_margin.add(checkpoint >= target - remaining * battery.import_mw * battery.charge_efficiency)
            block.end_margin.add(checkpoint <= target + remaining * battery.export_mw / battery.discharge_efficiency)

    # Always close physical delivery at the target SOC. Only the final recovery window
    # may differ from the market position, and corrections can move in one direction.
    late = range(recovery_start, periods)
    repair_limit = max_buy + max_sell
    model.raise_export = pyo.Var(domain=pyo.Binary)
    model.over = pyo.Var(late, bounds=(0, repair_limit))
    model.under = pyo.Var(late, bounds=(0, repair_limit))
    model.delivery = pyo.ConstraintList()
    if fixed_reserve is not None:
        active = np.flatnonzero(np.any((fixed_reserve.award_mw > 0) & (fixed_reserve.fractions > 0), axis=1)).tolist()
        model.activation = pyo.Block(active)
    for t in model.period:
        scheduled = exports[t] - imports[t]
        metered = model.discharge[t] - model.charge[t]
        if t in late:
            model.delivery.add(metered == scheduled + model.over[t] - model.under[t])
            model.delivery.add(model.over[t] <= repair_limit * model.raise_export)
            model.delivery.add(model.under[t] <= repair_limit * (1 - model.raise_export))
        elif fixed_reserve is not None and t in model.activation:
            reserve_meter(model, t, scheduled, fixed_reserve, battery)
        else:
            model.delivery.add(metered == scheduled)
    net = da_profit + trading_profit + sum(up[t] * model.over[t] - down[t] * model.under[t] for t in late)
    net -= sum(import_fee * imports[t] + costs.marginal_import_eur_mwh * model.charge[t]
               + costs.marginal_export_eur_mwh * model.discharge[t] for t in model.period)
    model.net_eur = pyo.Expression(expr=net)
    return model


def solve_benchmark_model(model, solver):
    name, backend = solver
    result = backend.solve(model, load_solutions=False)
    termination = result.solver.termination_condition
    if termination not in (pyo.TerminationCondition.optimal, pyo.TerminationCondition.maxTimeLimit):
        raise RuntimeError(f"{name} returned {termination} while solving the hindsight benchmark")
    bound = result.problem.upper_bound
    if not isinstance(bound, Real) or not np.isfinite(bound):
        raise RuntimeError(f"{name} did not certify a finite hindsight upper bound ({termination})")
    if not len(result.solution):
        return BenchmarkSolution(None, float(bound))
    model.solutions.load_from(result)
    feasible = float(pyo.value(model.objective))
    return BenchmarkSolution(feasible, max(float(bound), feasible))


def solve_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                    *, fixed_day_ahead=None, fractional_lots=False, fixed_reserve=None):
    """Bound hindsight profit under realized position limits and one-way SOC repair."""
    model = build_benchmark(prices, up, down, batches, recovery_start, tolerance, battery, costs, import_fee, solver,
                            fixed_day_ahead=fixed_day_ahead, fractional_lots=fractional_lots, fixed_reserve=fixed_reserve)
    model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
    return solve_benchmark_model(model, solver)


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    config = metadata["rolling_continuous"]
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != config["archive_sha256"]:
            raise ValueError("The benchmark must use the same trade archive as the rolling replay")
    settings = {**metadata, "test_start": args.start or metadata["test_start"],
                "test_end": args.end or metadata["test_end"]}
    first, last = settings["test_start"], settings["test_end"]
    if not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Choose a date window within the rolling replay")
    data = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"])
    data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    data = data.loc[data["date"].between(first, last)].sort_values("delivery_utc")
    daily = data.groupby(["date", "strategy"])["net_eur"].sum().unstack("strategy")
    if not daily.index.equals(pd.date_range(first, last, name="date")) or daily.isna().any().any():
        raise ValueError("The replay must cover the same delivery days for every strategy")
    auction_data, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auction_data, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(auction_data, esios, gas, market, archive, settings)[0] for market in AUCTIONS}
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    spec = metadata["auction_stack"]
    auctions = AuctionAssumptions(**spec["assumptions"])
    continuous = replace(auctions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=config["volume_share"],
                         quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"])
    solver = make_solver(args.solver)
    if args.time_limit is not None:
        solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.time_limit
    records = []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        for day, rows in data.loc[data["strategy"].eq(BASELINE)].groupby("date", sort=True):
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
                raise ValueError(f"The replay has an incomplete timeline on {day:%Y-%m-%d}")
            prices = rows["price_eur_mwh"].to_numpy()
            source_da = stages[Market.IDA1][day][0].reindex(timeline)["da_price"].to_numpy()
            if not np.allclose(prices, source_da, atol=1e-8, rtol=0):
                raise ValueError(f"The day-ahead prices differ from the replay on {day:%Y-%m-%d}")
            fixed = (rows["exported_mwh"] - rows["imported_mwh"]).to_numpy()
            recovery_start = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
            if not np.isfinite([up[recovery_start:], down[recovery_start:]]).all():
                raise ValueError(f"Missing late imbalance prices on {day:%Y-%m-%d}")
            preceding = names.get(day - pd.Timedelta(days=1)) if config.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=preceding)
            batches = tuple(available_batches(day, timeline, stages, tape, prices, battery, auctions, continuous,
                                               config["slippage_eur_mwh"], quote_quantiles=tuple(spec.get("quote_quantiles", ()))))
            shared = (recovery_start, spec["max_terminal_error_mwh"], battery, costs, auctions.final_import_fee_eur_mwh, solver)
            auction_only = tuple(batch for batch in batches if batch.market != "Continuous")
            options = {"fractional_lots": args.fractional_lots}
            fixed_auctions = solve_benchmark(prices, up, down, auction_only, *shared, fixed_day_ahead=fixed, **options)
            fixed_five = solve_benchmark(prices, up, down, batches, *shared, fixed_day_ahead=fixed, **options)
            full_five = solve_benchmark(prices, up, down, batches, *shared, **options)
            forecast = float(daily.at[day, RECENT])
            causal_auctions = float(daily.at[day, STACK_LABELS[-1]])
            auction_floor = max(value for value in (causal_auctions, fixed_auctions.feasible_eur) if value is not None)
            fixed_floor = max(value for value in (forecast, auction_floor, fixed_five.feasible_eur) if value is not None)
            full_floor = max(value for value in (fixed_floor, full_five.feasible_eur) if value is not None)
            if (auction_floor > fixed_auctions.upper_eur + 0.02 or fixed_floor > fixed_five.upper_eur + 0.02
                    or full_floor > full_five.upper_eur + 0.02):
                raise RuntimeError(f"Hindsight feasibility differs from the rolling replay on {day:%Y-%m-%d}")
            records.append({"date": day.date().isoformat(), "rolling_eur": forecast, "auctions_eur": causal_auctions,
                            "fixed_auction_hindsight_eur": fixed_auctions.upper_eur,
                            "fixed_five_market_eur": fixed_five.upper_eur, "full_five_market_eur": full_five.upper_eur,
                            "fixed_auction_feasible_eur": auction_floor, "fixed_five_market_feasible_eur": fixed_floor,
                            "full_five_market_feasible_eur": full_floor})
            print(f"{day:%Y-%m-%d}  rolling €{forecast:.2f}  fixed-day-ahead bound €{fixed_five.upper_eur:.2f}  "
                  f"full bound €{full_five.upper_eur:.2f}", flush=True)
    ledger = pd.DataFrame(records)
    profits = ledger.drop(columns="date")
    totals = {key: float(value) for key, value in profits.sum().items()}
    ordered = np.sort(profits.to_numpy(), axis=0)
    tail_length = len(ledger) * 0.10
    tail_weights = np.clip(tail_length - np.arange(len(ledger)), 0, 1)
    downside = dict(zip(profits.columns, (tail_weights @ ordered / tail_length).tolist(), strict=True))
    differences = {}
    for key in ("fixed_five_market_eur", "full_five_market_eur"):
        profit = totals[key]
        gap = profit - totals["rolling_eur"]
        differences[key] = {"gap_eur": gap, "gap_fraction": gap / profit if profit > 0 else None}
    report = {"first": first, "last": last, "days": len(ledger), "totals": totals, "gaps": differences,
              "worst_10pct_daily_eur": downside,
              "solver": solver[0], "time_limit_per_solve_seconds": args.time_limit,
              "fractional_lots": args.fractional_lots, "prior_session_tape": bool(config.get("prior_session_tape")),
              "replay": args.replay.name, "archive_sha256": config["archive_sha256"]}
    atomic_write(args.output / "five_market_daily.csv", ledger.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "five_market_benchmark.json", json.dumps(report, indent=2).encode("utf-8"))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in {
        "replay": "runs/rolling_continuous_august", "archive": "data/raw/continuous/trades_202608.zip",
        "output": "runs/five_market_august", "auctions": "data/fresh/day_ahead_study/omie_combined.csv",
        "esios": "data/fresh/day_ahead_study/esios_combined.csv", "gas": "data/fresh/day_ahead_study/mibgas_combined.csv",
    }.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    parser.add_argument("--time-limit", type=float, help="Seconds per solve. Save the solver's upper bound if time expires")
    parser.add_argument("--fractional-lots", action="store_true", help="Relax lot increments to compute a faster upper bound")
    args = parser.parse_args()
    if args.time_limit is not None and (not np.isfinite(args.time_limit) or args.time_limit <= 0):
        parser.error("The time limit must be finite and positive")
    run(args)


if __name__ == "__main__":
    main()
