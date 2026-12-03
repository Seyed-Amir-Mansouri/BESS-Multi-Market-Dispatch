"""Forecast and replay the first Spanish intraday auction."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .auction_history import confirmed_issues, gate_times, intraday_fit_history
from .dispatch import (
    Battery, Dispatch, TradingCosts, battery_for_delivery, battery_model, load_solution, make_solver, power_wear_at,
    relax_unprofitable_cycles, trade_profit,
)
from .forecast import QUANTILES, feature_frame, fit_forecast
from .fundamental_history import saved_archive
from .market import Market
from .omie import atomic_write
from .settlement import energy_settlement, export_levy, wear_charges

BASELINE = "Day-ahead only"
REPLAY = "Day-ahead + IDA1"
RECOVERY = "Day-ahead + IDA1 (recovery costs)"
PRICE_FLOOR = -9999.0
PRICE_CEILING = 9999.0
ADAPTIVE_QUOTE_QUANTILES = (0.25, 0.75, 0.90)
SPREAD_FEATURES = ("da_price", "da_daily_mean", "da_vs_daily_mean", "ida_spread_lag_1d", "ida_spread_lag_7d")


@dataclass(frozen=True)
class AuctionAssumptions:
    fee_eur_mwh: float = 0.10
    quote_buffer_eur_mwh: float = 5.0
    opposing_volume_share: float = 0.01
    marginal_fill: float = 0.50
    final_import_fee_eur_mwh: float = 0.04070

    def __post_init__(self):
        if not all(isfinite(value) and value >= 0 for value in (
            self.fee_eur_mwh, self.quote_buffer_eur_mwh, self.final_import_fee_eur_mwh,
        )):
            raise ValueError("Auction fees and quote buffer must be finite and nonnegative")
        if not 0 <= self.opposing_volume_share <= 1 or not 0 <= self.marginal_fill <= 1:
            raise ValueError("Auction fill assumptions must be between zero and one")


def gate_for_delivery(delivery_date):
    return Market.IDA1.intraday_gate(delivery_date)


def spread_frame(auctions, esios, gas, market=Market.IDA1, *, as_of=None, fundamental_archive=None):
    decision = market if as_of is None else as_of
    da = feature_frame(auctions, esios, gas, as_of=decision, fundamental_archive=fundamental_archive)
    da = da.rename(columns={"price_eur_mwh": "da_price", "status": "da_status"})
    ida = auctions.loc[auctions["market"].eq(market), [
        "delivery_utc", "price_eur_mwh", "status", "volume_report_issued_at", "cleared_buy_mw", "cleared_sell_mw",
    ]].rename(columns={"price_eur_mwh": "ida_price", "status": "ida_status", "volume_report_issued_at": "ida_issued_at",
                       "cleared_buy_mw": "ida_buy_volume", "cleared_sell_mw": "ida_sell_volume"})
    ida["delivery_utc"] = pd.to_datetime(ida["delivery_utc"], utc=True)
    frame = da.merge(ida, on="delivery_utc", how="left", validate="one_to_one")
    frame["gate"] = gate_times(frame["date"], decision)
    da_issued = confirmed_issues(frame["volume_report_issued_at"], gate_times(frame["date"], Market.DAY_AHEAD))
    frame["da_known"] = da_issued.lt(frame["gate"]) & frame["da_status"].eq("cleared")
    frame["ida_published_at"] = confirmed_issues(frame["ida_issued_at"], gate_times(frame["date"], market))
    frame["da_daily_mean"] = frame["da_price"].where(frame["da_known"]).groupby(frame["date"]).transform("mean")
    frame["da_vs_daily_mean"] = frame["da_price"] - frame["da_daily_mean"]
    frame["price_eur_mwh"] = frame["ida_price"] - frame["da_price"]
    prior = frame.loc[frame["ida_status"].eq("cleared") & frame["ida_published_at"].notna()
                      & da_issued.notna(), ["date", "quarter", "price_eur_mwh", "ida_published_at"]].copy()
    prior["spread_published_at"] = pd.concat([prior["ida_published_at"], da_issued.loc[prior.index]], axis=1).max(axis=1)
    prior = prior.groupby(["date", "quarter"]).agg({"price_eur_mwh": "mean", "spread_published_at": "max"})
    for days in (1, 7):
        keys = pd.MultiIndex.from_arrays([frame["date"] - pd.Timedelta(days=days), frame["quarter"]])
        earlier = prior.reindex(keys).reset_index(drop=True)
        frame[f"ida_spread_lag_{days}d"] = earlier["price_eur_mwh"].where(earlier["spread_published_at"].lt(frame["gate"]))
    return frame


def physical_cost(model, costs, final_import_fee):
    return sum((costs.marginal_import_eur_mwh + final_import_fee) * model.charge[t]
               + costs.marginal_export_eur_mwh * model.discharge[t] + power_wear_at(model, t)
               for t in model.period)


@dataclass(frozen=True)
class AuctionScenarios:
    prices: np.ndarray
    opposing_volume_mw: np.ndarray


@dataclass(frozen=True)
class BidEconomics:
    buy_cap: np.ndarray
    sell_cap: np.ndarray
    buy_fill: np.ndarray
    sell_fill: np.ndarray
    buy_value: np.ndarray
    sell_value: np.ndarray
    buy_paths: np.ndarray
    sell_paths: np.ndarray
    price_paths: np.ndarray
    deficit_eur_per_soc_mwh: float
    surplus_eur_per_soc_mwh: float
    buy_limit: np.ndarray
    sell_limit: np.ndarray
    settle_at_limit: bool = False
    sell_tax_fraction: float = 0.
    balance_expected_soc: bool = False
    minimum_margin_eur_mwh: float = 0.
    exact_sell_soc: np.ndarray | None = None
    continuation_eur_per_mwh: np.ndarray | None = None


@dataclass(frozen=True)
class AuctionContinuation:
    overnight_bounds_mwh: tuple[float, float]
    hours: np.ndarray
    prices_eur_mwh: np.ndarray
    final_soc_mwh: float
    revision_buffer_eur: float | None = None


def bid_limits(median, side, assumptions):
    quote = median - side * assumptions.quote_buffer_eur_mwh
    return np.clip(np.round(quote, 2), PRICE_FLOOR, PRICE_CEILING)


def auction_quote_limits(quantiles, assumptions, acceptance_quantile=None):
    if acceptance_quantile is None:
        return bid_limits(quantiles[:, 4], -1, assumptions), bid_limits(quantiles[:, 4], 1, assumptions)
    buy = np.flatnonzero(np.isclose(QUANTILES, acceptance_quantile))
    sell = np.flatnonzero(np.isclose(QUANTILES, 1 - acceptance_quantile))
    if len(buy) != 1 or len(sell) != 1:
        raise ValueError("The desired acceptance level requires matching price quantiles")
    return tuple(np.clip(np.round(quantiles[:, index[0]], 2), PRICE_FLOOR, PRICE_CEILING) for index in (buy, sell))


def price_fill_fraction(improvement, marginal_fill):
    return np.where(improvement > 1e-8, 1.0, np.where(np.abs(improvement) <= 1e-8, marginal_fill, 0.0))


def estimate_bid_economics(da_prices, quantiles, price_paths, volume, recovery_premiums, battery, costs, assumptions,
                           *, acceptance_quantile=None, settle_at_limit=False, execution_buffer=0.0, activity_paths=None,
                           market="IDA1", quote_offset_eur_mwh=0., opposing_volume_paths=None):
    buy_limit, sell_limit = auction_quote_limits(quantiles, assumptions, acceptance_quantile)
    if quote_offset_eur_mwh:
        buy_limit = np.clip(np.round(buy_limit + quote_offset_eur_mwh, 2), PRICE_FLOOR, PRICE_CEILING)
        sell_limit = np.clip(np.round(sell_limit - quote_offset_eur_mwh, 2), PRICE_FLOOR, PRICE_CEILING)
    buys = price_fill_fraction(buy_limit - price_paths - execution_buffer, assumptions.marginal_fill)
    sells = price_fill_fraction(price_paths - sell_limit - execution_buffer, assumptions.marginal_fill)
    if activity_paths is not None:
        buys *= activity_paths
        sells *= activity_paths
    # Cap orders using historical liquidity, before simulating price acceptance.
    caps = np.floor(volume * assumptions.opposing_volume_share * 10 + 1e-7) / 10
    if opposing_volume_paths is not None:
        realized = np.asarray(opposing_volume_paths, dtype=float)
        if (realized.shape != (*price_paths.shape, 2) or not np.isfinite(realized).all() or (realized < 0.).any()):
            raise ValueError("Auction depth paths must match each price and contain finite, nonnegative volumes")
        submission = np.minimum(caps, [battery.import_mw, battery.export_mw])
        volume_lots = np.floor(realized * assumptions.opposing_volume_share * 10 + 1e-7) / 10
        ratios = np.divide(volume_lots, submission, out=np.zeros_like(volume_lots), where=submission > 0.)
        # A fill fraction evaluated at the submission cap gives a conservative
        # linear depth response for any smaller bid the optimizer selects.
        buys = np.minimum(buys, ratios[..., 0])
        sells = np.minimum(sells, ratios[..., 1])
    # Value a late correction using known DA prices and adverse historical imbalance premiums.
    late_price = float(np.abs(da_prices[-4:]).mean())
    deficit = (late_price + recovery_premiums[0] + costs.marginal_import_eur_mwh) / battery.charge_efficiency
    surplus = (late_price + recovery_premiums[1] + costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency
    buy_price = buy_limit if settle_at_limit else price_paths
    sell_price = sell_limit if settle_at_limit else price_paths
    rate = costs.tax_fraction_for(market)
    return BidEconomics(caps[:, 0], caps[:, 1], buys.mean(axis=0), sells.mean(axis=0),
                        (-buys * (buy_price + assumptions.fee_eur_mwh)).mean(axis=0),
                        (sells * (sell_price - export_levy(sell_price, rate) - assumptions.fee_eur_mwh)).mean(axis=0),
                        buys, sells, price_paths, deficit, surplus, buy_limit, sell_limit, settle_at_limit, rate)


def add_quote_options(model, hours, base_net, battery, choices):
    """Attach mutually exclusive quote sizes to the existing power and SOC limits."""
    bids = {}
    grouped = {(side, t): [] for t in model.period for side in (-1, 1)}
    for t in model.period:
        for side, cap in ((-1, min(model.buy[t].ub, base_net[t] + battery.import_mw * hours[t])),
                          (1, min(model.sell[t].ub, battery.export_mw * hours[t] - base_net[t]))):
            if cap < .1 * hours[t] - 1e-8:
                continue
            seen = set()
            for q, choice in enumerate(choices):
                fill = (choice.buy_paths if side < 0 else choice.sell_paths)[:, t]
                limits = choice.buy_limit if side < 0 else choice.sell_limit
                limit = float(limits[t])
                signature = (fill.tobytes(), limit if choice.settle_at_limit else None)
                if not fill.any() or signature in seen:
                    continue
                seen.add(signature)
                key = (t, side, q)
                values = choice.buy_value if side < 0 else choice.sell_value
                bids[key] = cap, fill, float(values[t]), limit
                grouped[side, t].append(key)

    model.quote = pyo.Set(initialize=tuple(bids), dimen=3)
    model.quote_volume = pyo.Var(model.quote, domain=pyo.NonNegativeReals)
    model.quote_selected = pyo.Var(model.quote, domain=pyo.Binary)
    model.quote_capacity = pyo.Constraint(model.quote, rule=lambda m, t, side, q:
                                          m.quote_volume[t, side, q] <= bids[t, side, q][0] * m.quote_selected[t, side, q])
    model.quote_choice = pyo.Constraint(model.period, rule=lambda m, t:
                                        sum(m.quote_selected[k] for k in grouped[-1, t] + grouped[1, t]) <= 1
                                        if grouped[-1, t] or grouped[1, t] else pyo.Constraint.Skip)
    model.quote_buy = pyo.Constraint(model.period, rule=lambda m, t: m.buy[t] == sum(m.quote_volume[k] for k in grouped[-1, t]))
    model.quote_sell = pyo.Constraint(model.period, rule=lambda m, t: m.sell[t] == sum(m.quote_volume[k] for k in grouped[1, t]))
    return bids, grouped


def make_bids(baseline, hours, quantiles, battery, costs, assumptions, solver, economics=None, risk_weight=0.0,
              max_terminal_error_mwh=None, *, recovery_start=None, reserve=None, quote_options=(), quote_audit=None,
              quote_seconds=5., continuation=None):
    """Choose incremental positions using the forecast, with feasible power and SOC under any fills."""
    hours = np.asarray(hours, dtype=float)
    base_net = baseline.exported_mwh - baseline.imported_mwh
    target = battery.target_soc_mwh
    model = battery_model(hours, battery, costs=costs)
    future_profit = 0.
    revision_cost = 0.
    if continuation is not None:
        low, high = continuation.overnight_bounds_mwh
        future_hours = np.asarray(continuation.hours, dtype=float)
        future_prices = np.asarray(continuation.prices_eur_mwh, dtype=float)
        if (economics is None or reserve is not None or not recovery_start or max_terminal_error_mwh is None
                or not 0 <= low <= target <= high <= battery.usable_mwh
                or not 0 <= continuation.final_soc_mwh <= battery.usable_mwh
                or future_hours.ndim != 1 or future_prices.shape != future_hours.shape or not len(future_hours)
                or not np.isfinite(future_prices).all() or not np.isfinite(future_hours).all()
                or np.any(future_hours <= 0)):
            raise ValueError("Overnight revision needs a valid forward forecast and protected auction recovery")
        model.overnight_soc = pyo.Var(bounds=(low, high))
        model.target_limits = pyo.ConstraintList()
        target = model.overnight_soc
        buffer = continuation.revision_buffer_eur
        if buffer is not None:
            if not isfinite(buffer) or buffer <= 0:
                raise ValueError("The overnight revision buffer must be positive")
            previous = battery.target_soc_mwh
            model.revise_target = pyo.Var(domain=pyo.Binary)
            model.target_limits.add(target - previous <= (high - previous) * model.revise_target)
            model.target_limits.add(previous - target <= (previous - low) * model.revise_target)
            # Both branches use the same present bids, recovery costs and forward forecast.
            revision_cost = buffer * model.revise_target
        next_asset = replace(battery, terminal_soc_mwh=continuation.final_soc_mwh)
        next_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + assumptions.final_import_fee_eur_mwh)
        model.tomorrow = pyo.Block(concrete=True)
        model.tomorrow.transfer_attributes_from(
            battery_model(future_hours, next_asset, opening_soc=target, costs=next_costs)
        )
        relax_unprofitable_cycles(model.tomorrow, future_prices, next_asset, next_costs)
        future_profit = trade_profit(model.tomorrow, future_prices, next_costs)
    model.buy = pyo.Var(model.period, domain=pyo.NonNegativeReals, bounds=lambda m, t: (0, battery.import_mw * hours[t]))
    model.sell = pyo.Var(model.period, domain=pyo.NonNegativeReals, bounds=lambda m, t: (0, battery.export_mw * hours[t]))
    if economics is not None:
        model.soc[len(hours) - 1].unfix()
        if economics.balance_expected_soc:
            if continuation is None:
                model.soc[len(hours) - 1].fix(target)
            else:
                model.target_limits.add(model.soc[len(hours) - 1] == target)
        for t in model.period:
            model.buy[t].setub(min(model.buy[t].ub, economics.buy_cap[t] * hours[t]))
            model.sell[t].setub(min(model.sell[t].ub, economics.sell_cap[t] * hours[t]))
            if model.buy[t].ub == 0 and model.sell[t].ub == 0:
                model.charge[t].fix(baseline.imported_mwh[t])
                model.discharge[t].fix(baseline.exported_mwh[t])
                model.charging[t].fix(int(baseline.imported_mwh[t] > 0))
    buy_fill = np.ones(len(hours)) if economics is None else economics.buy_fill
    sell_fill = np.ones(len(hours)) if economics is None else economics.sell_fill
    if quote_options:
        if economics is None or any(option.settle_at_limit != economics.settle_at_limit
                                    or not np.array_equal(option.price_paths, economics.price_paths) for option in quote_options):
            raise ValueError("Competing quotes require shared price paths and a common settlement method")
        bids, grouped = add_quote_options(model, hours, base_net, battery, (economics, *quote_options))
        fills = {key: values[1].mean() for key, values in bids.items()}
        expected_position = {t: sum(k[1] * fills[k] * model.quote_volume[k] for k in grouped[-1, t] + grouped[1, t])
                             for t in model.period}
    else:
        expected_position = {t: sell_fill[t] * model.sell[t] - buy_fill[t] * model.buy[t] for t in model.period}
    model.position = pyo.Constraint(
        model.period, rule=lambda m, t: m.discharge[t] - m.charge[t] == (
            base_net[t] + expected_position[t]
        )
    )
    model.soc_low = pyo.Var(model.period, bounds=(0, battery.usable_mwh))
    model.soc_high = pyo.Var(model.period, bounds=(0, battery.usable_mwh))

    # Each prefix covers any combination of rejected or partial fills,
    # including after rounding.
    base_change = battery.charge_efficiency * baseline.imported_mwh - baseline.exported_mwh / battery.discharge_efficiency
    exact_sell = np.zeros(len(hours), dtype=bool)
    if economics is not None and economics.exact_sell_soc is not None:
        selected = np.asarray(economics.exact_sell_soc, dtype=bool)
        if selected.shape != exact_sell.shape:
            raise ValueError("Exact sell inventory periods must match the delivery timeline")
        exact_sell = selected & (base_net < 0)

    def worst_case(m, t, high):
        variable = m.soc_high if high else m.soc_low
        prior = battery.initial_soc_mwh if t == 0 else variable[t - 1]
        if high:
            slope = battery.charge_efficiency if base_net[t] <= 0 else 1 / battery.discharge_efficiency
            adjustment = slope * m.buy[t]
        else:
            adjustment = -m.sell[t] / battery.discharge_efficiency
            if exact_sell[t]:
                # Apply discharge efficiency only to the portion that crosses
                # from a scheduled import into an export.
                credit = -base_net[t] * (1 / battery.discharge_efficiency - battery.charge_efficiency)
                return variable[t] <= prior + base_change[t] + adjustment + credit
        return variable[t] == prior + base_change[t] + adjustment

    model.upper_soc = pyo.Constraint(model.period, rule=lambda m, t: worst_case(m, t, True))
    model.lower_soc = pyo.Constraint(model.period, rule=lambda m, t: worst_case(m, t, False))
    if exact_sell.any():
        def import_offset(m, t):
            prior = battery.initial_soc_mwh if t == 0 else m.soc_low[t - 1]
            return m.soc_low[t] <= prior + base_change[t] - battery.charge_efficiency * m.sell[t]

        model.import_offset = pyo.Constraint(np.flatnonzero(exact_sell).tolist(), rule=import_offset)
    if max_terminal_error_mwh is not None:
        last = len(hours) - 1
        # Satisfy the terminal tolerance even if every buy or every sell clears independently.
        if continuation is None:
            model.soc_low[last].setlb(max(0, target - max_terminal_error_mwh))
            model.soc_high[last].setub(min(battery.usable_mwh, target + max_terminal_error_mwh))
        else:
            model.target_limits.add(model.soc_low[last] >= target - max_terminal_error_mwh)
            model.target_limits.add(model.soc_high[last] <= target + max_terminal_error_mwh)
    if recovery_start:
        # Reserve enough physical time after the final trading close to reach the daily target.
        remaining = hours[recovery_start:].sum()
        charge_room = remaining * battery.import_mw * battery.charge_efficiency
        discharge_room = remaining * battery.export_mw / battery.discharge_efficiency
        if continuation is None:
            model.soc_low[recovery_start - 1].setlb(max(0, target - charge_room))
            model.soc_high[recovery_start - 1].setub(min(battery.usable_mwh, target + discharge_room))
        else:
            model.target_limits.add(model.soc_low[recovery_start - 1] >= target - charge_room)
            model.target_limits.add(model.soc_high[recovery_start - 1] <= target + discharge_room)
    model.buy_power = pyo.Constraint(
        model.period, rule=lambda m, t: m.buy[t] <= max(0, base_net[t] + battery.import_mw * hours[t])
    )
    model.sell_power = pyo.Constraint(
        model.period, rule=lambda m, t: m.sell[t] <= max(0, battery.export_mw * hours[t] - base_net[t])
    )
    if reserve is not None:
        reserve.protect_orders(model, base_net, hours, battery, recovery_start)
    median = quantiles[:, 4]
    if economics is None:
        buy_value = -median - assumptions.fee_eur_mwh
        sell_value = median - costs.sale_tax(median, "IDA1") - assumptions.fee_eur_mwh
        recovery_cost = 0
    else:
        buy_value, sell_value = economics.buy_value, economics.sell_value
        # Conditional execution prices can make two opposite offers look profitable.
        # The replay submits at most one order per period, so enforce that in sizing.
        if not quote_options:
            model.buy_side = pyo.Var(model.period, domain=pyo.Binary)
            for t in model.period:
                if model.buy[t].ub == 0:
                    model.buy_side[t].fix(0)
                elif model.sell[t].ub == 0:
                    model.buy_side[t].fix(1)
            model.bid_buy_only = pyo.Constraint(model.period, rule=lambda m, t: m.buy[t] <= m.buy[t].ub * m.buy_side[t])
            model.bid_sell_only = pyo.Constraint(model.period, rule=lambda m, t: m.sell[t] <= m.sell[t].ub * (1 - m.buy_side[t]))
        model.path = pyo.RangeSet(0, len(economics.buy_paths) - 1)
        model.recovery_cost = pyo.Var(model.path, domain=pyo.NonNegativeReals)
        end_soc = model.soc[len(hours) - 1]
        # A change in net imports changes SOC by one of these two slopes.
        # Bound each scenario's terminal error around the expected-fill schedule.
        min_slope, max_slope = battery.charge_efficiency, 1 / battery.discharge_efficiency
        for direction, rate in ((1, economics.deficit_eur_per_soc_mwh),
                                (-1, economics.surplus_eur_per_soc_mwh)):
            def recovery_bound(m, s, direction=direction, rate=rate):
                if quote_options:
                    delta = {key: direction * key[1] * (values[1][s] - fills[key]) for key, values in bids.items()}
                    extra = sum((max_slope if change >= 0 else min_slope) * change * m.quote_volume[key]
                                for key, change in delta.items())
                    return m.recovery_cost[s] >= rate * (direction * (target - end_soc) + extra)
                buy_delta = direction * (buy_fill - economics.buy_paths[s])
                sell_delta = direction * (economics.sell_paths[s] - sell_fill)
                buy_slope = np.where(buy_delta >= 0, max_slope, min_slope)
                sell_slope = np.where(sell_delta >= 0, max_slope, min_slope)
                imbalance = direction * (target - end_soc) + sum(
                    buy_slope[t] * buy_delta[t] * m.buy[t] + sell_slope[t] * sell_delta[t] * m.sell[t]
                    for t in m.period
                )
                return m.recovery_cost[s] >= rate * imbalance

            model.add_component("deficit_cost" if direction == 1 else "surplus_cost",
                                pyo.Constraint(model.path, rule=recovery_bound))
        recovery_cost = sum(model.recovery_cost.values()) / len(model.path)
    if quote_options:
        expected_cash = sum((values[2] - 1e-4) * model.quote_volume[key] for key, values in bids.items()) - recovery_cost
    else:
        expected_cash = sum(
            (sell_value[t] - 1e-4) * model.sell[t] + (buy_value[t] - 1e-4) * model.buy[t] for t in model.period
        ) - recovery_cost
    if economics is not None and risk_weight:
        model.tail_threshold = pyo.Var(domain=pyo.Reals)
        model.tail_shortfall = pyo.Var(model.path, domain=pyo.NonNegativeReals)

        def path_shortfall(m, s):
            price = economics.price_paths[s]
            if quote_options:
                cash = 0.
                for key, values in bids.items():
                    unit = values[3] if economics.settle_at_limit else price[key[0]]
                    sale_tax = export_levy(unit, economics.sell_tax_fraction) if key[1] > 0 else 0.
                    cash += values[1][s] * (key[1] * unit - sale_tax - assumptions.fee_eur_mwh) * m.quote_volume[key]
                return m.tail_shortfall[s] >= m.tail_threshold - cash + m.recovery_cost[s]
            buy_price = economics.buy_limit if economics.settle_at_limit else price
            sell_price = economics.sell_limit if economics.settle_at_limit else price
            sell_credit = sell_price - export_levy(sell_price, economics.sell_tax_fraction) - assumptions.fee_eur_mwh
            cash = sum(economics.sell_paths[s, t] * sell_credit[t] * m.sell[t]
                       - economics.buy_paths[s, t] * (buy_price[t] + assumptions.fee_eur_mwh) * m.buy[t] for t in m.period)
            return m.tail_shortfall[s] >= m.tail_threshold - cash + m.recovery_cost[s]

        model.tail = pyo.Constraint(model.path, rule=path_shortfall)
        cvar = model.tail_threshold - sum(model.tail_shortfall.values()) / (0.10 * len(model.path))
        expected_cash = (1 - risk_weight) * expected_cash + risk_weight * cvar
    if economics is not None and economics.minimum_margin_eur_mwh:
        expected_volume = (
            sum(fills[key] * model.quote_volume[key] for key in bids) if quote_options
            else sum(buy_fill[t] * model.buy[t] + sell_fill[t] * model.sell[t] for t in model.period)
        )
        expected_cash -= economics.minimum_margin_eur_mwh * expected_volume
    if economics is not None and economics.continuation_eur_per_mwh is not None:
        continuation_values = np.asarray(economics.continuation_eur_per_mwh, dtype=float)
        if continuation_values.shape != hours.shape or not np.isfinite(continuation_values).all():
            raise ValueError("Continuation values must be finite and match the delivery timeline")
        # Price only the expected change from the committed position. The
        # current recovery cost, wear and existing forward schedule remain in
        # the objective separately.
        expected_cash += sum(continuation_values[t] * expected_position[t] for t in model.period)
    model.objective = pyo.Objective(expr=expected_cash - physical_cost(model, costs, assumptions.final_import_fee_eur_mwh)
                                    + future_profit - revision_cost,
                                    sense=pyo.maximize)
    if quote_options:
        name, backend = solver
        time_limit = "TimeLimit" if name == "gurobi" else "time_limit"
        result = backend.solve(model, load_solutions=False, options={time_limit: quote_seconds})
        condition = result.solver.termination_condition
        timeout = condition == pyo.TerminationCondition.maxTimeLimit
        if condition != pyo.TerminationCondition.optimal and not timeout:
            raise RuntimeError(f"{name} returned {condition} while selecting quotes")
        if quote_audit is not None:
            quote_audit["status"] = "fixed quotes used" if timeout and not len(result.solution) else (
                "time limit with a feasible bid" if timeout else "optimal")
        if timeout and not len(result.solution):
            return make_bids(baseline, hours, quantiles, battery, costs, assumptions, solver, economics, risk_weight,
                             max_terminal_error_mwh, recovery_start=recovery_start, reserve=reserve,
                             continuation=continuation, quote_audit=quote_audit)
        model.solutions.load_from(result)
    else:
        load_solution(model, solver)
    if (continuation is not None and continuation.revision_buffer_eur is not None
            and pyo.value(model.revise_target) < .5):
        # Use the original bid tie-break at the retained target.
        if quote_audit is not None:
            quote_audit["closing_target_mwh"] = battery.target_soc_mwh
        return make_bids(baseline, hours, quantiles, battery, costs, assumptions, solver, economics, risk_weight,
                         max_terminal_error_mwh, recovery_start=recovery_start, reserve=reserve,
                         quote_options=quote_options, quote_audit=quote_audit, quote_seconds=quote_seconds)
    if continuation is not None and quote_audit is not None:
        quote_audit["closing_target_mwh"] = float(np.clip(pyo.value(target), low, high))
    net = np.array([pyo.value(model.sell[t] - model.buy[t]) for t in model.period])
    offered_mw = np.sign(net) * (np.floor(np.abs(net) / hours * 10 + 1e-7) / 10)
    limit = (bid_limits(median, np.sign(offered_mw), assumptions) if economics is None
             else np.where(offered_mw > 0, economics.sell_limit, economics.buy_limit))
    if quote_options:
        for key, values in bids.items():
            t, _, _ = key
            if abs(offered_mw[t]) >= .1 and pyo.value(model.quote_volume[key]) > 1e-8:
                limit[t] = values[3]
    return offered_mw, np.where(offered_mw != 0, limit, np.nan)


def clear_bids(offered_mw, limit, clearing_price, buy_volume, sell_volume, hours, assumptions):
    sale = offered_mw > 0
    improvement = np.where(sale, clearing_price - limit, limit - clearing_price)
    fraction = price_fill_fraction(improvement, assumptions.marginal_fill)
    opposing = np.where(sale, buy_volume, sell_volume)
    volume_cap = np.nan_to_num(opposing, nan=0.0) * assumptions.opposing_volume_share
    accepted_mw = np.minimum(np.abs(offered_mw) * fraction, np.maximum(volume_cap, 0))
    accepted_mw = np.floor(accepted_mw * 10 + 1e-7) / 10
    return np.sign(offered_mw) * accepted_mw * hours


def scheduled_dispatch(schedule, hours, battery, solver):
    imports, exports = np.maximum(-schedule, 0), np.maximum(schedule, 0)
    soc = battery.initial_soc_mwh + np.cumsum(
        imports * battery.charge_efficiency - exports / battery.discharge_efficiency
    )
    if (soc.min() < -1e-6 or soc.max() > battery.usable_mwh + 1e-6
            or np.any(imports > battery.import_mw * hours + 1e-6)
            or np.any(exports > battery.export_mw * hours + 1e-6)):
        raise RuntimeError("Cleared schedules must stay within power and state-of-charge limits")
    return Dispatch(imports, exports, soc, solver[0])


def dispatch_after_fills(schedule, hours, battery, solver, first_period=0):
    """Restore terminal SOC as late as feasible using the physical schedule alone."""
    planned = scheduled_dispatch(schedule, hours, battery, solver)
    imports, exports, soc = planned.imported_mwh, planned.exported_mwh, planned.soc_mwh
    target = battery.target_soc_mwh
    if abs(soc[-1] - target) <= 1e-7:
        return planned
    adjusted = schedule.copy()
    increase_soc = soc[-1] < target
    for t in reversed(range(first_period, len(schedule))):
        remaining = abs(target - soc[-1])
        if remaining <= 1e-7:
            break
        current = imports[t] * battery.charge_efficiency - exports[t] / battery.discharge_efficiency
        if increase_soc:
            available = battery.import_mw * hours[t] * battery.charge_efficiency - current
            shift = max(0, min(remaining, available, battery.usable_mwh - soc[t:].max()))
        else:
            available = current + battery.export_mw * hours[t] / battery.discharge_efficiency
            shift = -max(0, min(remaining, available, soc[t:].min()))
        updated = current + shift
        adjusted[t] = -updated / battery.charge_efficiency if updated >= 0 else -updated * battery.discharge_efficiency
        soc[t:] += shift
    if abs(soc[-1] - target) > 1e-7:
        raise RuntimeError("Terminal SOC cannot be restored within physical limits")
    return Dispatch(np.maximum(-adjusted, 0), np.maximum(adjusted, 0), soc, solver[0])


def replay_day(rows, baseline, estimate, battery, costs, assumptions, solver, economics=None):
    hours = rows["duration_minutes"].to_numpy() / 60
    da_net = baseline.exported_mwh - baseline.imported_mwh
    reason = "Bids submitted"
    if not rows["da_known"].all():
        offered, limit = np.zeros(len(rows)), np.full(len(rows), np.nan)
        reason = "Day-ahead publication unverified at gate"
    else:
        offered, limit = make_bids(baseline, hours, estimate, battery, costs, assumptions, solver, economics)
        if not np.any(offered):
            reason = "No bids selected"
    ida_price = rows["ida_price"].where(rows["ida_status"].eq("cleared")).to_numpy()
    fills = clear_bids(offered, limit, ida_price, rows["ida_buy_volume"].to_numpy(),
                      rows["ida_sell_volume"].to_numpy(), hours, assumptions)
    scheduled = da_net + fills
    physical = dispatch_after_fills(scheduled, hours, battery, solver)
    settlement = energy_settlement(physical.imported_mwh, physical.exported_mwh, scheduled,
                                   rows["imbalance_up"], rows["imbalance_down"], costs,
                                   assumptions.final_import_fee_eur_mwh)
    ida_eur = fills * np.where(fills != 0, ida_price, 0)
    ida_fee = np.abs(fills) * assumptions.fee_eur_mwh
    da_eur = da_net * rows["da_price"].to_numpy()
    da_tax = np.maximum(da_net, 0.) * costs.sale_tax(rows["da_price"].to_numpy(), "DA")
    ida_tax = np.maximum(fills, 0.) * costs.sale_tax(np.where(fills != 0, ida_price, 0.), "IDA1")
    wear = wear_charges(physical.exported_mwh, hours, costs)
    if rows["ida_status"].eq("cancelled").all() and rows["da_known"].all():
        reason = "Auction cancelled"
    net = (da_eur + ida_eur - ida_fee + settlement["imbalance_eur"] - settlement["final_import_fee_eur"]
           - settlement["grid_charge_eur"] - settlement["energy_tax_eur"] - wear - da_tax - ida_tax)
    return {
        **settlement,
        "ida1_status": rows["ida_status"].to_numpy(), "ida1_gate_utc": rows["gate"].to_numpy(),
        "bid_status": reason, "ida1_price_eur_mwh": ida_price, "ida1_bid_mw": offered,
        "ida1_limit_eur_mwh": limit, "ida1_filled_mwh": fills, "scheduled_mwh": scheduled,
        "da_trade_eur": da_eur, "ida1_trade_eur": ida_eur, "ida1_fee_eur": ida_fee,
        "da_revenue_tax_eur": da_tax, "ida1_revenue_tax_eur": ida_tax,
        "imported_mwh": physical.imported_mwh, "exported_mwh": physical.exported_mwh,
        "soc_mwh": physical.soc_mwh, "wear_eur": wear,
        "net_eur": net,
    }


def recovery_inputs(frame, day, gate, quarters):
    recent = frame.loc[frame["date"].between(day - pd.Timedelta(days=31), day - pd.Timedelta(days=1))]
    liquidity = recent.loc[recent["ida_status"].eq("cleared") & recent["ida_published_at"].lt(gate)]
    # A sale depends on market purchases and a buy depends on market sales.
    volume = (liquidity.groupby("quarter")[["ida_sell_volume", "ida_buy_volume"]]
              .median().reindex(quarters).fillna(0).clip(lower=0).to_numpy())
    # The ESIOS archive is delivery-stamped. Exclude the gate day and the
    # preceding day as a buffer for publication and revisions.
    settled = recent.loc[recent["date"].le(day - pd.Timedelta(days=3)) & recent["quarter"].ge(92)]
    adverse = pd.DataFrame({
        "deficit": settled["imbalance_down"] - settled["da_price"],
        "surplus": settled["da_price"] - settled["imbalance_up"],
    }).replace([np.inf, -np.inf], np.nan).dropna()
    if len(adverse) < 40:
        raise ValueError("Recovery pricing needs at least ten days of late-interval imbalance history")
    return volume, adverse.quantile(0.75).clip(lower=0).to_numpy()


def run(args):
    source_metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    if source_metadata["market"] != "Day-ahead":
        raise ValueError("Select a day-ahead run for the baseline")
    battery = Battery(**source_metadata["battery"])
    costs = TradingCosts(**source_metadata["costs"])
    assumptions = AuctionAssumptions(
        args.fee, args.quote_buffer, args.opposing_volume_share, args.marginal_fill, args.final_import_fee,
    )
    solver = make_solver(args.solver)
    esios = pd.read_csv(args.esios)
    frame = spread_frame(pd.read_csv(args.auctions), esios, pd.read_csv(args.gas), fundamental_archive=saved_archive(source_metadata))
    esios["delivery_utc"] = pd.to_datetime(esios["delivery_utc"], utc=True)
    frame = frame.merge(esios[["delivery_utc", "imbalance_up", "imbalance_down"]], on="delivery_utc",
                        how="left", validate="one_to_one")
    train_end, calibration_end, test_start, test_end = (
        source_metadata[key] for key in ("train_end", "calibration_end", "test_start", "test_end")
    )
    train, calibration, history = intraday_fit_history(frame, Market.IDA1, Market.IDA1, train_end, calibration_end)
    test = frame.loc[frame["date"].between(test_start, test_end)].reset_index(drop=True)
    if train.empty or calibration.empty:
        raise ValueError("IDA1 training and calibration both require matched auction results")
    if test.empty or not test["ida_status"].isin(["cleared", "cancelled"]).all():
        raise ValueError("Every test interval must have a known IDA1 outcome")
    if not frame.loc[frame["date"].le(test_end), "duration_minutes"].eq(15).all():
        raise ValueError("IDA1 replay requires matched quarter-hour day-ahead and intraday data")
    forecast = fit_forecast(train, calibration, use_gas=False, rolling=False, extra_features=SPREAD_FEATURES)
    predicted = np.full((len(test), len(QUANTILES)), np.nan)
    ready = test.loc[test["da_known"]]
    predicted[ready.index] = forecast.predict(ready, calibration) + ready["da_price"].to_numpy()[:, None]
    scored = test["ida_status"].eq("cleared") & test["da_known"]
    if not scored.any():
        raise ValueError("No test auctions cleared with day-ahead results available at the gate")
    error = test.loc[scored, "ida_price"].to_numpy()[:, None] - predicted[scored]
    scores = {
        "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
        "median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
        "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()), "published_history": history,
    }
    baseline = pd.read_csv(args.baseline / "dispatch.csv").query("strategy == 'Median forecast'").copy()
    baseline["delivery_utc"] = pd.to_datetime(baseline["delivery_utc"], utc=True)
    baseline = baseline.set_index("delivery_utc")
    if not baseline.index.is_unique or set(test["delivery_utc"]) != set(baseline.index):
        raise ValueError("Day-ahead baseline and IDA1 replay have different test periods")
    print(f"Fitted IDA1 on {train['date'].nunique()} delivery days. Replaying {test['date'].nunique()} days.", flush=True)
    results = []
    for day, rows in test.groupby("date"):
        original = baseline.loc[rows["delivery_utc"]].reset_index()
        delivery_battery = battery_for_delivery(battery, original)
        original["strategy"] = BASELINE
        original["final_import_fee_eur"] = original["imported_mwh"] * assumptions.final_import_fee_eur_mwh
        original["net_eur"] -= original["imported_mwh"] * (
            assumptions.final_import_fee_eur_mwh - source_metadata.get("day_ahead_final_import_fee_eur_mwh", 0.))
        dispatch = Dispatch(*(original[key].to_numpy() for key in ("imported_mwh", "exported_mwh", "soc_mwh")), solver[0])
        if not np.allclose(original["price_eur_mwh"], rows["da_price"], atol=1e-8, rtol=0):
            raise ValueError(f"{day:%Y-%m-%d}: day-ahead prices differ from the baseline archive")
        quantiles = predicted[rows.index]
        policies = [(REPLAY, None)]
        try:
            if args.compare_recovery:
                economics = None
                if rows["da_known"].all():
                    quarters = rows["quarter"].to_numpy()
                    volume, premiums = recovery_inputs(frame, day, rows["gate"].iloc[0], quarters)
                    paths = forecast.scenarios(quantiles, quarters, source_metadata["scenarios"], int(day.strftime("%Y%m%d")))
                    economics = estimate_bid_economics(
                        rows["da_price"].to_numpy(), quantiles, paths, volume, premiums, delivery_battery, costs, assumptions,
                    )
                policies.append((RECOVERY, economics))
            results.append(original)
            for strategy, economics in policies:
                ledger = replay_day(rows, dispatch, quantiles, delivery_battery, costs, assumptions, solver, economics)
                results.append(original.assign(**ledger, strategy=strategy, ida1_q10=quantiles[:, 2],
                                               ida1_q50=quantiles[:, 4], ida1_q90=quantiles[:, 6]))
        except (ValueError, RuntimeError) as exc:
            raise RuntimeError(f"{day:%Y-%m-%d}: {exc}") from exc
    output = pd.concat(results, ignore_index=True)
    metadata = {**source_metadata, "market": "Day-ahead + IDA1", "solver": solver[0],
                "forecast_mode": "IDA1 spread, fixed calibration",
                "forecast_scores": {"IDA1": scores}, "ida1_assumptions": asdict(assumptions),
                "ida1_training_days": int(train["date"].nunique()),
                "ida1_calibration_days": int(calibration["date"].nunique())}
    if args.compare_recovery:
        metadata["ida1_bid_policies"] = [RECOVERY, REPLAY]
        metadata["ida1_recovery_model"] = {
            "price_scenarios": source_metadata["scenarios"], "volume_history_days": 31,
            "settlement_delivery_lag_days": 3, "adverse_premium_quantile": 0.75,
        }
    atomic_write(args.output / "dispatch.csv", output.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(metadata, indent=2).encode("utf-8"))
    print(output.groupby("strategy")["net_eur"].sum().round(2).to_string())
    print(f"Results saved to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--auctions", type=Path, default=Path("data/omie_2025-10-01_2026-10-31.csv"))
    parser.add_argument("--esios", type=Path, default=Path("data/esios_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--gas", type=Path, default=Path("data/mibgas_2025-09-28_2026-10-31.csv"))
    parser.add_argument("--baseline", type=Path, default=Path("runs/day_ahead"))
    parser.add_argument("--output", type=Path, default=Path("runs/ida1"))
    parser.add_argument("--compare-recovery", action="store_true",
                        help="Also test bids that price terminal inventory corrections and uncertain fills")
    parser.add_argument("--fee", type=float, default=0.10, help="Assumed fee per MWh traded in IDA1")
    parser.add_argument("--quote-buffer", type=float, default=5.0)
    parser.add_argument("--opposing-volume-share", type=float, default=0.01)
    parser.add_argument("--marginal-fill", type=float, default=0.50)
    parser.add_argument("--final-import-fee", type=float, default=0.04070,
                        help="€/MWh on final scheduled imports in both strategies. Default uses the 2026 direct-consumer rate.")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve():
        parser.error("Use a distinct output folder for the IDA1 replay")
    run(args)


if __name__ == "__main__":
    main()
