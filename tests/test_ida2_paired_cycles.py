import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import robust_portfolio
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.five_market_benchmark import LOT_MWH
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from bess_optimizer.reserve_commitment import charge_change
from experiments.ida2_paired_cycles import candidate_pairs, select_pair


class Ida2PairedCycleTests(unittest.TestCase):
    def test_candidate_pairs_remain_safe_when_only_one_leg_of_the_cycle_fills(self):
        battery = Battery(initial_soc_mwh=2., usable_mwh=3.)
        position = np.array([-1., 1., 0., 0.])
        buy, sell, volumes = candidate_pairs(position, np.full((2, len(position)), 2.), battery, 2)
        self.assertGreater(len(buy), 0)
        for i, t_buy, t_sell in zip(range(len(buy)), buy, sell, strict=True):
            self.assertNotEqual(t_buy, t_sell)
            offer = np.zeros(len(position))
            offer[[t_buy, t_sell]] = [-4. * volumes[i, 0], 4. * volumes[i, 1]]
            self.assertTrue(robust_portfolio(position, offer, battery, 2))
            residual = np.sum(charge_change(position + offer / 4., battery) - charge_change(position, battery))
            self.assertLessEqual(abs(residual), LOT_MWH / battery.discharge_efficiency + 1e-8)

    def test_search_can_open_a_charge_neutral_pair_when_reference_has_no_bids(self):
        timeline = pd.date_range("2026-03-01", periods=96, freq="15min", tz="UTC")
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), solver=("test", None))
        estimates = np.full((96, 9), 50.)
        book = np.zeros((96, 2))
        book[3, 0], book[50, 1] = 1000., 1000.
        rows = pd.DataFrame({"da_price": 50., "quarter": np.arange(96)}, index=timeline)
        stage = rows, estimates, (book, (20., 20.), None)
        prices = np.full((2, len(timeline)), 50.)
        prices[:, 3], prices[:, 50] = 10., 120.
        paths = AuctionScenarios(prices, np.broadcast_to(book, (2, *book.shape)))
        position = np.zeros(96)
        (order, quotes), audit = select_pair(study, timeline, position, Battery(), stage, paths,
                                             position.copy(), np.full(96, np.nan))
        self.assertEqual(audit["action"], "new_pair")
        self.assertEqual(np.flatnonzero(order).tolist(), [3, 50])
        self.assertLess(order[3], 0.)
        self.assertGreater(order[50], 0.)
        np.testing.assert_array_equal(quotes[[3, 50]], [55., 45.])
