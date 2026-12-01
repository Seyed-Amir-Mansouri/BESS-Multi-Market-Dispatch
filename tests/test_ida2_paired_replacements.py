import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios, auction_quote_limits
from experiments.ida2_paired_replacements import NEARBY_QUARTERS, replacement_orders, replacement_room


class IDA2PairedReplacementTests(unittest.TestCase):
    def setUp(self):
        self.battery = Battery()
        self.timeline = pd.date_range("2026-03-01 00:00", periods=96, freq="15min", tz="Europe/Madrid").tz_convert("UTC")
        self.position = np.zeros(96)
        self.offered = np.zeros(96)
        self.offered[[84, 87, 91]] = [-3.2, 2.4, .4]
        self.limits = np.full(96, np.nan)
        self.limits[[84, 87, 91]] = [67., 47., 48.]

    def test_room_keeps_bids_other_than_the_replaced_pair(self):
        retained, limits, room = replacement_room(self.timeline, self.position, self.battery, self.offered, self.limits,
                                                   np.full((2, 96), 10.), 84, 87)
        self.assertEqual(retained[91], .4)
        self.assertEqual(limits[91], 48.)
        np.testing.assert_array_equal(retained[[84, 87]], [0., 0.])
        np.testing.assert_array_equal(room[:, [84, 87, 91]], np.zeros((2, 3)))
        for side, index in enumerate((84, 87)):
            self.assertTrue(np.all(np.abs(np.flatnonzero(room[side]) - index) <= NEARBY_QUARTERS))
            self.assertLessEqual(room[side].max(), abs(self.offered[index]) / 4. + 1e-8)

    def test_generated_replacements_use_standard_quotes_and_are_safe_with_independent_fills(self):
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts())
        rows = pd.DataFrame({"da_price": 50.}, index=self.timeline)
        quantiles = np.full((96, 9), 50.)
        depth = np.full((96, 2), 500.)
        stage = rows, quantiles, (depth, (.0, .0), None)
        prices = np.full((2, 96), 50.)
        paths = AuctionScenarios(prices, np.broadcast_to(depth, (2, *depth.shape)))
        buy_quotes, sell_quotes = auction_quote_limits(quantiles, study.auction)
        for all_day in (False, True):
            orders = list(replacement_orders(study, self.timeline, self.position, self.battery, stage, paths,
                                             self.offered, self.limits, all_day=all_day))
            self.assertTrue(orders)
            for volumes, limits in orders:
                removed = np.flatnonzero((volumes == 0.) & (self.offered != 0.))
                added = np.flatnonzero((volumes != 0.) & (self.offered == 0.))
                self.assertEqual(len(removed), 2)
                self.assertEqual(len(added), 2)
                buy, sale = (added[np.sign(volumes[added]) == side].item() for side in (-1, 1))
                old_buy, old_sale = (removed[np.sign(self.offered[removed]) == side].item() for side in (-1, 1))
                self.assertEqual(max(abs(old_buy - buy), abs(old_sale - sale)) > NEARBY_QUARTERS, all_day)
                self.assertEqual(limits[buy], buy_quotes[buy])
                self.assertEqual(limits[sale], sell_quotes[sale])
                self.assertLessEqual(abs(volumes[buy]), abs(self.offered[old_buy]) + 1e-8)
                self.assertLessEqual(volumes[sale], self.offered[old_sale] + 1e-8)
                retained = np.flatnonzero((volumes != 0.) & (self.offered != 0.))
                np.testing.assert_array_equal(volumes[retained], self.offered[retained])
                np.testing.assert_array_equal(limits[retained], self.limits[retained])
                self.assertTrue(robust_portfolio(self.position, volumes, self.battery, recovery_index(self.timeline)))


if __name__ == "__main__":
    unittest.main()
