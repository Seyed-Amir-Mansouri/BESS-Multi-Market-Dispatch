import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics
from bess_optimizer.intraday_rule_study import scenario_stages, sizing_policy
from bess_optimizer.market import Market


class IntradayRuleStudyTest(unittest.TestCase):
    def test_path_rule_keeps_the_other_market_and_bid_quantiles(self):
        day = pd.Timestamp("2026-09-14")
        rows = pd.DataFrame()
        quantiles = np.arange(27.).reshape(3, 9)
        prices = np.arange(96.).reshape(32, 3)
        volume, premiums = np.ones((3, 2)), np.zeros(2)
        stages = {market: {day: (rows, quantiles, (volume, premiums, prices))} for market in (Market.IDA2, Market.IDA3)}

        candidate = scenario_stages("ida3-median", stages, day)
        self.assertIs(candidate[Market.IDA2], stages[Market.IDA2])
        self.assertIs(candidate[Market.IDA3][day][1], quantiles)
        np.testing.assert_array_equal(candidate[Market.IDA3][day][2][2], quantiles[:, 4][None, :])
        self.assertIs(stages[Market.IDA3][day][2][2], prices)

    def test_market_rule_changes_sizing_without_changing_execution(self):
        paths = np.full((2, 4), 50.)
        economics = estimate_bid_economics(
            np.full(4, 50.), np.full((4, 9), 50.), paths, np.full((4, 2), 100.), np.ones(2),
            Battery(), TradingCosts(), AuctionAssumptions(),
        )
        change = sizing_policy("ida2-half-recovery", None)
        other, weight = change(Market.IDA3, economics, .1)
        self.assertIs(other, economics)
        self.assertEqual(weight, .1)
        adjusted, weight = change(Market.IDA2, economics, .1)
        self.assertEqual(adjusted.deficit_eur_per_soc_mwh, economics.deficit_eur_per_soc_mwh / 2)
        self.assertEqual(adjusted.surplus_eur_per_soc_mwh, economics.surplus_eur_per_soc_mwh / 2)
        self.assertIs(adjusted.buy_limit, economics.buy_limit)
        self.assertIs(adjusted.sell_limit, economics.sell_limit)
        self.assertIs(adjusted.buy_cap, economics.buy_cap)
        self.assertEqual(weight, .1)
