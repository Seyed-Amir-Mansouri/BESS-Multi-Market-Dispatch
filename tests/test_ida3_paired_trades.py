import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import JointAuctionHistory
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.reserve_commitment import charge_change
from experiments.ida2_recovery_signal import SETTLEMENT
from experiments.ida3_paired_trades import MARKET, review_pair


class IDA3PairedTradeTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2026-03-01")
        self.timeline = pd.date_range("2026-02-28T23:00:00Z", periods=96, freq="15min")
        gate = pd.Timestamp("2026-03-01T09:00:00Z")
        rows = pd.DataFrame({"gate": gate, "da_price": 40., "quarter": np.arange(48, 96)}, index=self.timeline[48:])
        volume = np.zeros((48, 2))
        volume[5, 0] = volume[15, 1] = volume[21, 0] = 1000.
        quantiles = np.full((48, 9), 40.)
        quantiles[5] = [20., 25., 30., 35., 40., 45., 55., 65., 80.]
        quantiles[15] = 80.
        self.stage = rows, quantiles, (volume, None, None)
        self.dates = pd.date_range("2026-02-01", "2026-02-28")
        self.battery = Battery()
        self.study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), settings={"risk_weight": .2})
        self.orig = np.zeros(len(self.timeline))
        self.orig[69] = -1.
        self.limits = np.full(len(self.timeline), np.nan)
        self.limits[69] = 45.
        self.spreads = pd.DataFrame(70., index=self.dates, columns=pd.MultiIndex.from_product([SETTLEMENT, range(88, 96)]))

    def review(self, buy_ranks):
        size = len(self.dates)
        ranks = np.full((size, 96), .5)
        ranks[:, 53] = buy_ranks
        history = JointAuctionHistory(self.dates.tz_localize("UTC") + pd.Timedelta(hours=12), np.zeros((size, 7)),
                                      {MARKET: ranks}, {MARKET: np.ones((size, 96, 2))})
        return review_pair(self.study, self.day, self.timeline, np.zeros(len(self.timeline)), self.battery, self.stage,
                           (self.dates, history), self.spreads, self.orig, self.limits)

    def test_pair_keeps_existing_orders_and_accounts_for_sell_only_losses(self):
        ranks = np.full(len(self.dates), .5)
        ranks[:2] = .9
        (bids, limits), audit = self.review(ranks)
        self.assertEqual(audit["choice"], "pair")
        self.assertEqual((audit["buy_index"], audit["sell_index"]), (53, 63))
        self.assertEqual((bids[69], limits[69]), (-1., 45.))
        self.assertGreater(audit["probability_one"], 0.)
        self.assertLess(audit["worst_one_leg_gain_eur"], 0.)
        position = np.zeros(len(self.timeline))
        self.assertTrue(robust_portfolio(position, bids, self.battery, recovery_index(self.timeline)))
        self.assertLess(abs(charge_change(bids[[53, 63]] / 4., self.battery).sum()), .05)

    def test_keeps_existing_orders_if_the_pair_never_fills_together(self):
        (bids, limits), audit = self.review(.9)
        self.assertEqual(audit["choice"], "keep")
        np.testing.assert_array_equal(bids, self.orig)
        np.testing.assert_array_equal(limits, self.limits)


if __name__ == "__main__":
    unittest.main()
