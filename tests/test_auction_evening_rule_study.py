import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_evening_rule_study import adjust_paths, evening_bias


class AuctionEveningRuleStudyTest(unittest.TestCase):
    def test_bias_uses_only_earlier_results_published_strictly_before_the_gate(self):
        day = pd.Timestamp("2026-05-15")
        gate = pd.Timestamp("2026-05-15T08:00Z")
        history = pd.DataFrame({"date": pd.date_range("2026-05-01", periods=7).repeat(2),
                                "published": gate - pd.Timedelta(minutes=1), "hour": [20, 21] * 7,
                                "error": [0., 8.] * 7})
        late = pd.DataFrame({"date": [day - pd.Timedelta(days=1), day], "published": [gate, gate - pd.Timedelta(minutes=1)],
                             "hour": [20, 21], "error": [900., -900.]})
        observations = pd.concat([history, late], ignore_index=True)
        result = evening_bias(observations, day, gate, np.array([20, 21]), hourly=True)
        np.testing.assert_allclose(result, [2., 6.])

    def test_rule_changes_the_evening_price_scenarios_only(self):
        original = np.array([[1., 2., 3.], [4., 5., 6.]])
        quantiles = np.full((3, 9), 10.)
        hours = np.array([19, 20, 23])
        result = adjust_paths(original, quantiles, hours, np.array([100., 2., -2.]),
                              {"width": .5, "bias": 1., "hourly": False})
        np.testing.assert_allclose(result, [[1., 8., 4.5], [4., 9.5, 6.]])
        np.testing.assert_allclose(original, [[1., 2., 3.], [4., 5., 6.]])


if __name__ == "__main__":
    unittest.main()
