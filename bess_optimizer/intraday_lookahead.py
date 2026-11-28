"""Compare feasible orders with a forecast of their effect on the next auction."""

import numpy as np

from .auction_stack import AUCTIONS, auction_order, make_auction_stages, prepare_auction_forecast
from .auction_tree import PLANNING_PATHS as TREE_PATHS, AuctionPaths, solve_auction_tree
from .ida1 import clear_bids, dispatch_after_fills
from .settlement import high_power_export

PLANNING_PATHS = 6
MIN_EXPECTED_GAIN_EUR = 10.0


def forecast_pairs(auctions, esios, gas, archive, settings):
    return forecast_horizons(auctions, esios, gas, archive, settings, length=2, paths=PLANNING_PATHS)


def forecast_horizons(auctions, esios, gas, archive, settings, *, length, paths):
    current = {market: prepare_auction_forecast(auctions, esios, gas, market, archive, settings)
               for market in AUCTIONS}
    official = {market: make_auction_stages(prepared, settings["scenarios"]) for market, prepared in current.items()}
    horizons = {}
    for index, gate in enumerate(AUCTIONS[:-1]):
        prepared = [current[gate], *(prepare_auction_forecast(auctions, esios, gas, later, archive, settings, as_of=gate)
                                    for later in AUCTIONS[index + 1:index + length])]
        history = prepared[0][3].residual_dates
        for stage in prepared[1:]:
            history = history.intersection(stage[3].residual_dates)
        forecasts = [make_auction_stages(stage, paths, shared_dates=history) for stage in prepared]
        horizons[gate] = {day: tuple(projection(stage[day]) for stage in forecasts) for day in forecasts[0]}
    return official, horizons


def projection(stage):
    rows, estimates, inputs = stage
    return rows[["da_price"]], estimates, inputs


def project_fills(stage, timeline, offered, limits, assumptions):
    rows, _, (volume, _, prices) = stage
    positions = timeline.get_indexer(rows.index)
    if (positions < 0).any():
        raise ValueError("The projected auction must use the original delivery timeline")
    fills = np.zeros((len(prices), len(timeline)))
    fills[:, positions] = clear_bids(offered[positions], limits[positions], prices,
                                    volume[:, 1], volume[:, 0], 0.25, assumptions)
    cash = (fills[:, positions] * prices - assumptions.fee_eur_mwh * np.abs(fills[:, positions])).sum(axis=1)
    return fills, cash


def score_orders(schedule, timeline, candidates, current, following, battery, costs, assumptions, solver,
                 risk_weight, terminal_tolerance):
    edge = {}
    hours = np.full(len(schedule), 0.25)
    next_first = timeline.get_loc(following[0].index[0])
    day_ahead = current[0]["da_price"].to_numpy()
    if len(day_ahead) != len(schedule):
        raise ValueError("The current gate must cover the whole delivery day")
    premium = following[2][1]
    scores = []
    for offered, limits in candidates:
        fills, gross = project_fills(current, timeline, offered, limits, assumptions)
        path_profit = gross.copy()
        for s, fill in enumerate(fills):
            # A later quote can depend on the current fills. Equal observed fills
            # share one decision across every path, regardless of the next price.
            key = fill.tobytes()
            post_fill = schedule + fill
            if key not in edge:
                after, price = auction_order(following, timeline, post_fill, battery, costs, assumptions,
                                             solver, risk_weight, terminal_tolerance)
                edge[key] = project_fills(following, timeline, after, price, assumptions)
            next_fills, next_cash = edge[key]
            planned = post_fill + next_fills[s]
            first = next_first if np.any(next_fills[s]) else 0
            physical = dispatch_after_fills(planned, hours, battery, solver, first)
            deviation = physical.exported_mwh - physical.imported_mwh - planned
            recovery_rate = np.abs(day_ahead) + np.where(deviation > 0, premium[1], premium[0])
            recovery = np.dot(np.abs(deviation), recovery_rate)
            scheduled_fee = np.maximum(-planned, 0).sum() * assumptions.final_import_fee_eur_mwh
            physical_cost = (physical.imported_mwh.sum() * costs.marginal_import_eur_mwh
                             + physical.exported_mwh.sum() * costs.marginal_export_eur_mwh
                             + costs.high_power_wear_eur_mwh * high_power_export(physical.exported_mwh, hours, costs).sum())
            path_profit[s] += next_cash[s] - recovery - scheduled_fee - physical_cost
        # With six paths the worst 10% lies within the weakest path.
        scores.append((1 - risk_weight) * path_profit.mean() + risk_weight * path_profit.min())
    return np.array(scores)


def select_orders(market, timeline, schedule, offered, limits, *, day, pairs, battery, costs, assumptions, solver,
                  risk_weight, terminal_tolerance):
    if market not in pairs or not np.any(offered):
        return offered, limits
    current, following = pairs[market][day]
    if current[2] is None or following[2] is None:
        return offered, limits
    smaller = np.sign(offered) * np.floor(np.abs(offered) * 5 + 1e-7) / 10
    candidates = [(offered, limits)]
    if np.any(smaller):
        candidates.append((smaller, np.where(smaller != 0, limits, np.nan)))
    candidates.append((np.zeros_like(offered), np.full_like(limits, np.nan)))
    score = score_orders(schedule, timeline, candidates, current, following, battery, costs, assumptions, solver,
                         risk_weight, terminal_tolerance)
    best = int(score.argmax())
    return candidates[best] if score[best] > score[0] + MIN_EXPECTED_GAIN_EUR else candidates[0]


def tree_orders(market, timeline, schedule, offered, limits, *, day, horizons, battery, costs, assumptions, solver,
                risk_weight, terminal_tolerance):
    if market not in horizons:
        return offered, limits
    horizon = horizons[market][day]
    if any(inputs is None for _, _, inputs in horizon):
        return offered, limits
    auctions = []
    first = AUCTIONS.index(market)
    for venue, (rows, quantiles, (volume, _, sampled)) in zip(AUCTIONS[first:first + len(horizon)], horizon, strict=True):
        positions = timeline.get_indexer(rows.index)
        if (positions < 0).any():
            raise ValueError("The projected auction must use the original delivery timeline")
        prices = np.zeros((len(sampled), len(timeline)))
        median = np.zeros(len(timeline))
        prices[:, positions], median[positions] = sampled, quantiles[:, 4]
        caps = np.zeros((len(timeline), 2))
        caps[positions] = np.floor(volume * assumptions.opposing_volume_share * 10 + 1e-7) / 40
        buy = np.minimum(caps[:, 0], battery.import_mw / 4)
        sell = np.minimum(caps[:, 1], battery.export_mw / 4)
        auctions.append(AuctionPaths(prices, median, buy, sell, venue))
    da_prices = horizon[0][0]["da_price"].to_numpy()
    late_price = float(np.abs(da_prices[-4:]).mean())
    buying, selling = horizon[-1][2][1]
    return solve_auction_tree(
        schedule, auctions, battery, costs, assumptions, solver, risk_weight, terminal_tolerance,
        deficit_eur_soc=(late_price + buying + costs.marginal_import_eur_mwh) / battery.charge_efficiency,
        surplus_eur_soc=(late_price + selling + costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency,
    )
