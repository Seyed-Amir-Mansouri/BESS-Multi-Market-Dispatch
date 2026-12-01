import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios, auction_quote_limits
from experiments.ida2_early_additions import EARLY_CUTOFF, early_pairs, spare_caps


class Ida2EarlyAdditionsTests(unittest.TestCase):
    def test_existing_bids_consume_own_side_headroom_even_if_opposite_side_never_fills(self):
        existing = np.array([-4., 0., 4., 0.])
        free = spare_caps(np.zeros(4), existing, np.full((2, 4), 2.), Battery(), 2)
        np.testing.assert_allclose(free, [[0., 1.1, 0., 1.1], [0., .9, 0., .9]])

    def test_shortlist_adds_orders_only_to_empty_quarters_and_respects_partial_fills(self):
        battery = Battery()
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(export_eur_mwh=.5, revenue_tax_fraction=.049))
        timeline = pd.date_range("2026-03-01 00:00", periods=96, freq="15min", tz="Europe/Madrid").tz_convert("UTC")
        quarters = np.arange(96)
        rows = pd.DataFrame({"da_price": 50., "quarter": quarters}, index=timeline)
        q = np.full((96, 9), 50.)
        depth = np.full((96, 2), 500.)
        stage = rows, q, (depth, (20., 15.), None)
        scenario = np.full((2, 96), 50.)
        scenario[:, [12, 86]] = [0., 100.]
        paths = AuctionScenarios(scenario, np.broadcast_to(depth, (2, *depth.shape)))
        buy_quote, sell_quote = auction_quote_limits(q, study.auction)
        offered, limits = np.zeros(96), np.full(96, np.nan)
        offered[[85, 87]] = [-4., 4.]
        limits[[85, 87]] = [buy_quote[85], sell_quote[87]]
        proposals = list(early_pairs(study, timeline, np.zeros(96), battery, stage, paths, offered, limits))
        self.assertTrue(proposals)
        self.assertIn((12, 86), {(buy, sell) for _, _, _, buy, sell in proposals})
        for order, prices, fraction, buy, sell in proposals:
            self.assertLess(min(buy, sell), EARLY_CUTOFF)
            self.assertNotEqual(buy, sell)
            self.assertEqual(offered[buy], 0.)
            self.assertEqual(offered[sell], 0.)
            np.testing.assert_allclose(order[[85, 87]], offered[[85, 87]] * fraction)
            np.testing.assert_allclose(prices[[85, 87]], limits[[85, 87]])
            np.testing.assert_allclose(prices[[buy, sell]], [buy_quote[buy], sell_quote[sell]])
            self.assertTrue(robust_portfolio(np.zeros(96), order, battery, recovery_index(timeline)))
