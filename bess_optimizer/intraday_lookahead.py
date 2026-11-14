"""Compare feasible orders with a forecast of their effect on the next auction."""

import numpy as np

from .auction_stack import AUCTIONS, auction_order, make_auction_stages, prepare_auction_forecast
from .ida1 import clear_bids, dispatch_after_fills

PLANNING_PATHS = 6
MIN_EXPECTED_GAIN_EUR = 10.0


def forecast_pairs(auctions, esios, gas, archive, settings):
    current = {market: prepare_auction_forecast(auctions, esios, gas, market, archive, settings)
               for market in AUCTIONS}
    official = {market: make_auction_stages(prepared, settings["scenarios"]) for market, prepared in current.items()}
    pairs = {}
    for gate, following in zip(AUCTIONS[:-1], AUCTIONS[1:], strict=True):
        early = prepare_auction_forecast(auctions, esios, gas, following, archive, settings, as_of=gate)
        history = current[gate][3].residual_dates.intersection(early[3].residual_dates)
        now = make_auction_stages(current[gate], PLANNING_PATHS, shared_dates=history)
        later = make_auction_stages(early, PLANNING_PATHS, shared_dates=history)
        pairs[gate] = {day: (projection(stage), projection(later[day])) for day, stage in now.items()}
    return official, pairs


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
            physical_cost = (physical.imported_mwh.sum() * costs.import_eur_mwh
                             + physical.exported_mwh.sum() * (costs.export_eur_mwh + costs.wear_eur_mwh_discharged))
            path_profit[s] += next_cash[s] - recovery - scheduled_fee - physical_cost
        # With six paths the worst 10% lies within the weakest path.
        scores.append((1 - risk_weight) * path_profit.mean() + risk_weight * path_profit.min())
    return np.array(scores)


def select_orders(market, timeline, schedule, offered, limits, *, day, pairs, battery, costs, assumptions, solver,
                  risk_weight, terminal_tolerance):
    if market not in pairs:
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
