import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.ida2_replacement_attribution import actual_values, bid_from_changes, contributions
from experiments.ida2_value_waterfall import describe_changes


class IDA2ReplacementAttributionTests(unittest.TestCase):
    def test_archived_replacement_reuses_old_quotes_and_places_standard_new_quotes(self):
        timeline = pd.date_range("2026-03-01 20:00", periods=4, freq="15min", tz="UTC")
        initial = np.array([-1., 0., 2., 0.])
        limits = np.array([43., np.nan, 70., np.nan])
        proposed = np.array([0., -1., 2., 0.])
        context = SimpleNamespace(timeline=timeline, offered=initial, limits=limits)
        changes = describe_changes(timeline, initial, proposed)
        offered, quotes = bid_from_changes(context, changes, (np.full(4, 50.), np.full(4, 60.)))
        np.testing.assert_array_equal(offered, proposed)
        np.testing.assert_allclose(quotes, [np.nan, 50., 70., np.nan])
        with self.assertRaisesRegex(ValueError, "different original bids"):
            bid_from_changes(context, changes.replace("-1.0 ->", "-2.0 ->", 1), (np.full(4, 50.), np.full(4, 60.)))

    def test_repricing_changes_only_the_correct_signed_delivery_cash(self):
        result = pd.DataFrame({"deviation_mwh": [0., .5, -1.], "net_eur": [70., 60., -70.], "imbalance_eur": [0., 60., -70.]})
        expected = np.array([[100., 110.]]), np.array([[90., 100.]])
        actual = np.array([[120., 140.]]), np.array([[60., 70.]])
        np.testing.assert_allclose(actual_values(result, 1, expected, actual), [20., 60.])

    def test_the_two_contributions_share_the_interaction_and_reconcile(self):
        price, response = contributions(20., 10., 4., -12.)
        self.assertEqual(price, -13.)
        self.assertEqual(response, -19.)
        self.assertEqual(price + response, -12. - 20.)


if __name__ == "__main__":
    unittest.main()
