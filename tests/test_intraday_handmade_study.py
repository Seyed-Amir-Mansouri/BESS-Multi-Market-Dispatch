import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics, make_bids, scheduled_dispatch
from bess_optimizer.intraday_handmade_study import ida1_surprise, price_pair, recovery_rate
from bess_optimizer.market import Market


class IntradayHandmadeStudyTest(unittest.TestCase):
    def test_ida2_signal_uses_only_published_ida1_prices_in_matching_quarters(self):
        day = pd.Timestamp("2026-03-20")
        timeline = pd.date_range("2026-03-20T04:00Z", periods=2, freq="15min")
        earlier = pd.DataFrame({"ida_price": [400., 500.]}, index=timeline)
        current = pd.DataFrame({"da_price": [30., 40.], "ida1_known_spread": [2., np.nan]}, index=timeline[::-1])
        estimates = np.full((2, 9), 25.)
        stages = {Market.IDA1: {day: (earlier, estimates, None)}, Market.IDA2: {day: (current, estimates, None)}}
        surprise = ida1_surprise(stages, day)
        np.testing.assert_equal(surprise.to_numpy(), [7., np.nan])
        np.testing.assert_equal(price_pair(estimates, surprise, .5), [[28.5, 25.]])

    def test_recovery_rule_uses_the_cheap_rate_and_requires_extra_edge_for_expensive_recovery(self):
        self.assertEqual(recovery_rate(9., 30., 10., 5.), 9.)
        self.assertEqual(recovery_rate(12., 30., 10., 5.), 30.)
        self.assertEqual(recovery_rate(38., 30., 10., 5.), 43.)

    def test_paired_optimizer_protects_single_fills_and_requires_the_profit_margin(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        costs, assumptions = TradingCosts(), AuctionAssumptions()
        solver = make_solver("highs")
        hours = np.full(4, .25)
        opened = scheduled_dispatch(np.zeros(4), hours, battery, solver)
        prices = np.array([10., 25., 30., 90.])
        quantiles = np.repeat(prices[:, None], 9, axis=1)
        economics = estimate_bid_economics(prices, quantiles, prices[None, :], np.full((4, 2), 1000.),
                                          (10., 10.), battery, costs, assumptions)
        paired = replace(economics, balance_expected_soc=True)
        bids, _ = make_bids(opened, hours, quantiles, battery, costs, assumptions, solver, paired,
                           max_terminal_error_mwh=.75)
        self.assertLess(bids[0], 0.)
        self.assertGreater(bids[-1], 0.)
        self.assertAlmostEqual(bids @ hours, 0.)
        self.assertLessEqual(np.maximum(bids, 0.) @ hours, .75)
        self.assertLessEqual(np.maximum(-bids, 0.) @ hours, .75)
        no_bids, _ = make_bids(opened, hours, quantiles, battery, costs, assumptions, solver,
                              replace(paired, minimum_margin_eur_mwh=60.), max_terminal_error_mwh=.75)
        np.testing.assert_equal(no_bids, np.zeros(4))


if __name__ == "__main__":
    unittest.main()
