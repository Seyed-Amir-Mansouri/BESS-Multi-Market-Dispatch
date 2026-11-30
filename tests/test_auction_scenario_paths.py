import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_scenario_paths import GateMarketForecast, JointAuctionHistory
from bess_optimizer.market import Market


class JointAuctionHistoryTest(unittest.TestCase):
    def test_draw_uses_the_same_published_row_for_prices_and_volume_across_markets(self):
        available = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
        ranks = np.repeat(np.linspace(.2, .7, 12)[:, None], 96, axis=1)
        ranks[10:] = .99
        ratios = np.repeat(ranks[:, :, None], 2, axis=2)
        history = JointAuctionHistory(available, np.zeros((12, 1)), {m: ranks for m in (Market.IDA2, Market.IDA3)},
                                      {m: ratios for m in (Market.IDA2, Market.IDA3)})
        times = np.array([0, 1])
        curve = GateMarketForecast(times, np.zeros((2, 2)) + [0., 100.], np.array([0., 1.]), np.ones((2, 2)) * 50.)
        after = GateMarketForecast(times + 48, curve.prices + 100., curve.probabilities, curve.opposing_volume_mw)
        paths = history.draw(available[10], np.array([0.]), {Market.IDA2: curve, Market.IDA3: after}, 32, seed=17)
        np.testing.assert_allclose(paths[Market.IDA2].prices, paths[Market.IDA3].prices - 100.)
        np.testing.assert_allclose(paths[Market.IDA2].opposing_volume_mw[:, :, 0] * 2, paths[Market.IDA2].prices)
        self.assertTrue((paths[Market.IDA2].prices < 80).all())

    def test_unpublished_history_cannot_satisfy_minimum_sample_requirement(self):
        available = pd.date_range("2026-01-01", periods=12, freq="D", tz="UTC")
        history = JointAuctionHistory(available, np.zeros((12, 1)), {}, {})
        with self.assertRaisesRegex(ValueError, "ten published"):
            history.draw(available[9], np.array([0.]), {}, 12, seed=17)
