"""Include one-sided auction fills in IDA2's downside planning scenarios."""

from dataclasses import replace

import numpy as np

from bess_optimizer.ida1 import PRICE_CEILING, PRICE_FLOOR, auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import auction_paths


STRESS_RULES = ("partial_fill_stress", "partial_fill_stress_buffer")


def stressed_paths(estimates, scenarios, auction):
    median = estimates[:, 4]
    usual = median + .25 * (scenarios[:-2] - median)
    buy, sell = auction_quote_limits(estimates, auction)
    downside = np.maximum(PRICE_FLOOR, np.minimum(estimates[:, 2], sell - .01))
    upside = np.minimum(PRICE_CEILING, np.maximum(estimates[:, 6], buy + .01))
    return np.vstack((usual, downside, upside))


def stress_hooks(policy, study):
    def paths(market, timeline, position, anchor, estimates, volume, scenarios):
        if market != Market.IDA2 or len(scenarios) < 4:
            return auction_paths(market, timeline, position, anchor, estimates, volume, scenarios)
        return stressed_paths(estimates, scenarios, study.auction)

    def economics(market, inputs, risk):
        if market == Market.IDA2 and policy == "partial_fill_stress_buffer":
            inputs = replace(inputs, deficit_eur_per_soc_mwh=1.4 * inputs.deficit_eur_per_soc_mwh,
                             surplus_eur_per_soc_mwh=1.4 * inputs.surplus_eur_per_soc_mwh)
        return inputs, risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}
