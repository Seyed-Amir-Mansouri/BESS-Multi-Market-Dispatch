import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_bid_review import ACTIONS, bid_candidates, chosen_indices, design, review_action
from bess_optimizer.auction_stack import AuctionBidReview, shrink_bids
from bess_optimizer.dispatch import Battery
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market


class AuctionBidReviewTest(unittest.TestCase):
    def test_market_candidates_scale_whole_eligible_portfolios_without_widening_limits(self):
        timeline = pd.date_range("2026-08-02T17:45Z", periods=4, freq="15min")
        proposed = np.array([0., -1.3, 2.4, -.6])
        limits = np.array([np.nan, 55., 45., 60.])
        estimates = np.array([[24., 32., 34., 45., 50., 62., 67., 80., 120.]] * 3)
        context = AuctionBidReview(Market.IDA3, pd.Timestamp("2026-08-02T08:00Z"), timeline, np.array([1, 2, 3]),
                                   np.array([0., .2, -.3, 0.]), np.full(3, 50.), {}, estimates, np.full((3, 2), 130.),
                                   np.array([10., 15.]), np.full((2, 3), 50.), Battery(), proposed, limits)
        candidates, features = bid_candidates(context, AuctionAssumptions())
        self.assertEqual(list(candidates), list(ACTIONS))
        for weights in candidates.values():
            reviewed, quotes = shrink_bids(proposed, limits, weights)
            self.assertTrue((np.abs(reviewed) <= np.abs(proposed)).all())
            self.assertTrue((reviewed * proposed >= 0).all())
            np.testing.assert_allclose(quotes[reviewed != 0], limits[reviewed != 0])
        np.testing.assert_allclose(candidates["cut_buys"], [1., .5, 1., .5])
        np.testing.assert_allclose(candidates["cut_reversals"], [1., .5, .5, 1.])
        self.assertEqual(features.loc[features["action"].eq("keep"), "removed_mwh"].item(), 0.)

    def test_ranker_preserves_default_when_hurdle_is_unmet_and_excludes_profit_label(self):
        rows = pd.DataFrame({"action": ["keep", "halve", "keep", "halve"], "market": "IDA2",
                             "date": ["2026-04-01"] * 2 + ["2026-04-02"] * 2,
                             "gain_eur": [0., 100., 0., -100.], "removed_mwh": [0., .5, 0., 1.]})
        np.testing.assert_array_equal(chosen_indices(rows, np.array([0., .5, 0., .6]), .5), [0, 3])
        matrix = design(rows)
        self.assertNotIn("gain_eur", matrix)
        self.assertNotIn("date", matrix)
        self.assertNotIn("market", matrix)
        np.testing.assert_array_equal(matrix["action_halve"], [0, 1, 0, 1])

    def test_fixed_reviewer_ranks_available_alternatives_by_development_profit(self):
        rows = pd.DataFrame({"action": ["keep", "first", "second"], "removed_mwh": [0., 0., 2.]})
        model = {"simple_values": {"keep": 0., "first": 100., "second": 1.}}
        self.assertEqual(review_action(rows, model, None), "second")
        model["simple_values"]["second"] = -1.
        self.assertEqual(review_action(rows, model, None), "keep")
