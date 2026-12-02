import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_scenario_paths import JointAuctionHistory
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions
from experiments.ida3_charge_recovery import MARKET, SETTLEMENT, historical_paths, review_orders


class IDA3ChargeRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.day = pd.Timestamp("2026-03-01")
        self.timeline = pd.date_range("2026-02-28T23:00:00Z", periods=96, freq="15min")
        self.gate = pd.Timestamp("2026-03-01T09:00:00Z")
        self.rows = pd.DataFrame({"gate": self.gate, "da_price": 40., "quarter": np.arange(48, 96)},
                                 index=self.timeline[48:])
        volume = np.zeros((48, 2))
        volume[5, 0] = 1000.
        self.stage = self.rows, np.full((48, 9), 40.), (volume, None, None)
        self.dates = pd.date_range("2026-02-01", "2026-03-02")
        size = len(self.dates)
        issued = pd.Series(self.dates.tz_localize("UTC") + pd.Timedelta(hours=12))
        issued.iloc[5] = self.gate
        self.history = JointAuctionHistory(pd.DatetimeIndex(issued), np.zeros((size, 7)),
                                           {MARKET: np.full((size, 96), .5)}, {MARKET: np.ones((size, 96, 2))})
        columns = pd.MultiIndex.from_product([SETTLEMENT, np.arange(88, 96)])
        self.spreads = pd.DataFrame(70., index=self.dates, columns=columns)

    def test_paths_skip_unpublished_auctions_and_recent_settlement(self):
        _, before, weights, days = historical_paths(self.day, self.stage, self.dates, self.history, self.spreads, [95], [40.])
        self.assertNotIn(self.dates[5], days)
        self.assertLess(days[-1], pd.Timestamp("2026-02-22"))
        self.assertAlmostEqual(float(weights.sum()), 1.)
        self.spreads.loc["2026-02-22":] = 20_000.
        _, after, _, _ = historical_paths(self.day, self.stage, self.dates, self.history, self.spreads, [95], [40.])
        np.testing.assert_array_equal(before, after)

    def test_takes_the_auction_buy_when_recovery_is_more_expensive(self):
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), settings={"risk_weight": .2})
        position = np.zeros(len(self.timeline))
        position[61] = 1.
        original = np.zeros_like(position), np.full_like(position, np.nan)
        args = study, self.day, self.timeline, position, Battery(), self.stage, (self.dates, self.history)
        (orders, _), expensive = review_orders(*args, self.spreads, *original)
        self.assertEqual(expensive["choice"], "restore_charge")
        self.assertEqual(np.flatnonzero(orders).tolist(), [53])
        self.assertLess(orders[53], 0.)
        self.assertLess(expensive["expected_recovery_after_mwh"], expensive["expected_recovery_before_mwh"])
        (orders, _), cheap = review_orders(*args, self.spreads - 90., *original)
        self.assertEqual(cheap["choice"], "keep")
        np.testing.assert_array_equal(orders, original[0])


if __name__ == "__main__":
    unittest.main()
