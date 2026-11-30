"""Value IDA3 opportunities using information available at the IDA2 decision."""

from dataclasses import replace

import numpy as np

from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths


PAIR_RULES = ("offset_in_ida3", "offset_in_ida3_with_fill_risk")
LATER_VALUE_RULES = ("defer_later_edge", "trade_later_edge", *PAIR_RULES)


def later_forecasts(study):
    first, last = study.dates[[0, -1]].strftime("%Y-%m-%d")
    settings = {**study.settings, "test_start": first, "test_end": last}
    fit = prepare_auction_forecast(*study.market_inputs, Market.IDA3, study.imbalance, settings, as_of=Market.IDA2)
    forecast = make_auction_stages(fit, 1)
    result = {}
    for day, (rows, estimates, inputs) in forecast.items():
        if inputs is None:
            continue
        earlier = study.stages[Market.IDA2][day][0]["gate"].iat[0]
        if not rows["gate"].eq(earlier).all() or "ida2_known_spread" in rows:
            raise ValueError("The IDA3 forecast must use the IDA2 gate and exclude IDA2 outcomes")
        result[day] = rows.index, estimates, inputs[0]
    return result, fit[-1]["published_history"]


def later_edge(current, later, now_depth, later_depth, fee, max_power):
    """Estimate the tradeable forward spread after fees and uncertainty."""
    spread = later[:, 4] - current[:, 4]
    widths = np.maximum(5., .5 * ((later[:, 6] - later[:, 2]) + (current[:, 6] - current[:, 2])))
    margin = np.maximum(0., np.abs(spread) - 2. * fee - .10 * widths)
    side = spread > 0.
    earlier_depth = np.where(side, now_depth[:, 0], now_depth[:, 1])
    following_depth = np.where(side, later_depth[:, 1], later_depth[:, 0])
    coverage = np.minimum(1., following_depth / np.maximum(earlier_depth, max_power * .05))
    return np.sign(spread) * .75 * np.minimum(20., margin) * coverage


def later_hooks(policy, study, day, timeline, battery, forecast):
    forward = forecast.get(day)
    edge = np.zeros(len(timeline))
    mark = np.zeros(len(timeline))
    if forward is not None:
        rows, estimates, inputs = study.stages[Market.IDA2][day]
        periods, later, depth = forward
        positions = timeline.get_indexer(periods)
        loc = rows.index.get_indexer(periods)
        if inputs is not None and (positions >= 0).all() and (loc >= 0).all():
            earlier_depth = inputs[0][loc]
            cap = study.auction.opposing_volume_share
            edge[positions] = later_edge(estimates[loc], later, cap * earlier_depth, cap * depth,
                                         study.auction.fee_eur_mwh, max(battery.import_mw, battery.export_mw))
            confidence = np.clip((np.abs(edge[positions]) - 1.) / 6., 0., 1.)
            mark[positions] = later[:, 4] * .9 * confidence

    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        if market == Market.IDA2 and policy == "offset_in_ida3_with_fill_risk":
            median = estimates[:, 4]
            return median + .25 * (scenarios - median)
        return auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)

    def adjust(market, economics, risk):
        if market != Market.IDA2:
            return economics, risk
        if policy == "trade_later_edge":
            return replace(economics, continuation_eur_per_mwh=-edge), risk
        if policy in PAIR_RULES:
            haircut = .65 if policy == "offset_in_ida3_with_fill_risk" else 1.
            return replace(economics, continuation_eur_per_mwh=-mark,
                           deficit_eur_per_soc_mwh=haircut * economics.deficit_eur_per_soc_mwh,
                           surplus_eur_per_soc_mwh=haircut * economics.surplus_eur_per_soc_mwh), risk
        return replace(economics, buy_value=economics.buy_value - np.maximum(0., -edge) * economics.buy_fill,
                       sell_value=economics.sell_value - np.maximum(0., edge) * economics.sell_fill), risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": adjust}
