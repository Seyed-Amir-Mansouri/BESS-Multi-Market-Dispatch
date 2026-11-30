import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_inventory_rule_study import inventory_policy
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics
from bess_optimizer.market import Market


class InventoryRuleTest(unittest.TestCase):
    def test_local_hour_and_directional_recovery_are_configured_by_market(self):
        timeline = pd.date_range("2026-08-01 17:45", periods=3, freq="15min", tz="UTC")
        economics = estimate_bid_economics(np.full(3, 50.), np.zeros((3, 9)), np.zeros((1, 3)), np.zeros((3, 2)),
                                          [0., 0.], Battery(), TradingCosts(), AuctionAssumptions())
        rules = {"IDA3": {"exact_from_hour": 20, "deficit_weight": .5}}
        adjust = inventory_policy(timeline, rules, (20., 30.))
        self.assertIs(adjust(Market.IDA2, economics, .1)[0], economics)
        changed, risk = adjust(Market.IDA3, economics, .1)
        np.testing.assert_array_equal(changed.exact_sell_soc, [False, True, True])
        self.assertAlmostEqual(changed.deficit_eur_per_soc_mwh, .5 * (20 + economics.deficit_eur_per_soc_mwh))
        self.assertEqual(changed.surplus_eur_per_soc_mwh, economics.surplus_eur_per_soc_mwh)
        self.assertIs(changed.sell_limit, economics.sell_limit)
        self.assertIs(changed.sell_cap, economics.sell_cap)
        self.assertEqual(risk, .1)
        unchanged_rates, _ = inventory_policy(timeline, rules, None)(Market.IDA3, economics, .1)
        self.assertEqual(unchanged_rates.deficit_eur_per_soc_mwh, economics.deficit_eur_per_soc_mwh)
