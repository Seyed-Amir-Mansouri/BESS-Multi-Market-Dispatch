import unittest

import numpy as np
import pandas as pd

from bess_optimizer.ida1 import AuctionAssumptions
from experiments.ida2_forward_spread import POLICIES, ROOT, edge_value, fit_before, predict


class Ida2ForwardSpreadTests(unittest.TestCase):
    def test_fit_excludes_outcomes_at_the_gate_and_future_delivery(self):
        decision = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(ROOT.auction_gate(decision.date()))
        quarters = np.array([68, 80, 88])
        features = np.ones((3, 1))
        raw = np.zeros(3)
        history = []
        for days_earlier in range(34, 1, -1):
            day = decision - pd.Timedelta(days=days_earlier)
            issue = gate - pd.Timedelta(days=days_earlier - 1)
            outcome = np.array([1., 2., 3.]) + days_earlier / 60.
            history.append((day, issue, quarters, features, raw, outcome))
        valid = fit_before(history, decision)
        self.assertEqual(valid["training_days"], 21)
        self.assertEqual(valid["calibration_days"], 12)
        for delayed_day, issue in ((decision - pd.Timedelta(days=1), gate),
                                   (decision - pd.Timedelta(days=1), gate + pd.Timedelta(seconds=1)),
                                   (decision, gate - pd.Timedelta(seconds=1))):
            excluded = (delayed_day, issue, quarters, features, raw, np.full(3, 1000.))
            self.assertEqual(fit_before([*history, excluded], decision), valid)

    def test_quantiles_stay_ordered_and_apply_the_matching_delivery_band(self):
        model = {"coefficients": [4.], "band_offsets": [[-2., 0., 2.], [-3., 1., 4.], [-5., 2., 5.]]}
        estimate = predict(model, np.array([71, 72, 87, 88]), np.full(4, 10.), np.ones((4, 1)))
        np.testing.assert_array_equal(estimate, [[12., 14., 16.], [11., 15., 18.], [11., 15., 18.], [9., 16., 19.]])

    def test_edge_requires_opposite_depth_in_the_later_auction(self):
        quantiles = [[8., 10., 12.], [-12., -10., -8.], [8., 10., 12.], [-12., -10., -8.], [-12., -10., 2.]]
        current = np.full((5, 2), 500.)
        later = np.array([[0., 500.], [500., 0.], [500., 0.], [0., 500.], [500., 0.]])
        assumptions = AuctionAssumptions(fee_eur_mwh=.5, opposing_volume_share=.01)
        simple = edge_value(POLICIES[1], quantiles, current, later, assumptions)
        guarded = edge_value(POLICIES[2], quantiles, current, later, assumptions)
        np.testing.assert_allclose(simple, [5.55, -5.55, 0., 0., -4.425])
        np.testing.assert_allclose(guarded, [4.5, -4.5, 0., 0., 0.])
        np.testing.assert_array_equal(edge_value(POLICIES[1], quantiles, current, np.zeros_like(later), assumptions),
                                      np.zeros(5))
