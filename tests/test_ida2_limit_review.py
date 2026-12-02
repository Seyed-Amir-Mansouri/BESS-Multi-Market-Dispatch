import unittest

import numpy as np

from bess_optimizer.ida1 import AuctionAssumptions, clear_bids
from experiments.ida2_limit_review import HALF, KEEP, LIKELY, PRICE, SIZE, bid_options, charge_sales, protected_size_scores


class IDA2LimitReviewTests(unittest.TestCase):
    def setUp(self):
        self.offers = np.array([-1.1, 1.3, 0.])
        self.limits = np.array([52., 48., np.nan])
        self.estimates = np.tile([5., 10., 20., 35., 50., 65., 80., 90., 95.], (3, 1))
        self.assumptions = AuctionAssumptions(opposing_volume_share=.01)

    def test_stricter_limits_keep_sizes_and_cannot_increase_fills(self):
        prices = np.array([[34., 48., 50.], [52., 65., 50.], [16., 88., 50.]])
        depth = np.full_like(prices, 1000.)
        original_fill = clear_bids(self.offers, self.limits, prices, depth, depth, .25, self.assumptions)
        options = list(bid_options(self.offers, self.limits, self.estimates, self.assumptions))
        self.assertTrue(any(kind == PRICE for kind, *_ in options))
        for kind, _, amount, quote in options:
            if kind == PRICE:
                np.testing.assert_array_equal(amount, self.offers)
            fill = clear_bids(amount, quote, prices, depth, depth, .25, self.assumptions)
            self.assertTrue((np.abs(fill) <= np.abs(original_fill) + 1e-8).all())
            self.assertTrue((fill * original_fill >= 0).all())

    def test_smaller_orders_round_down_and_withdrawals_clear_the_quote(self):
        options = list(bid_options(self.offers, self.limits, self.estimates, self.assumptions))
        amounts = [tuple(amount) for kind, _, amount, _ in options if kind == SIZE]
        self.assertIn((-.5, .6, 0.), amounts)
        self.assertIn((0., 0., 0.), amounts)
        for kind, _, amount, quote in options:
            if kind == SIZE:
                np.testing.assert_array_equal(quote, np.where(amount != 0., self.limits, np.nan))

    def test_only_late_sales_wholly_offsetting_scheduled_import_are_protected(self):
        order = np.array([4., 4., 4., -4., 4.])
        position = np.array([-1., -1., -.9, -1., 1.])

        np.testing.assert_array_equal(charge_sales(order, position, recovery=1), [False, True, False, False, False])

    def test_protection_distinguishes_full_half_and_likely_sales(self):
        original = np.array([1.3, 1.3, -1.3])
        protected = np.array([True, True, False])
        likely = np.array([True, False, False])

        trim = protected_size_scores(np.array([1.3, .6, 0.]), original, protected, likely, 5.)
        self.assertEqual(trim, {KEEP: 0., HALF: 5., LIKELY: 5.})
        cancel = protected_size_scores(np.array([0., .6, 0.]), original, protected, likely, 5.)
        self.assertEqual(cancel, {KEEP: 0., HALF: 0., LIKELY: 0.})


if __name__ == "__main__":
    unittest.main()
