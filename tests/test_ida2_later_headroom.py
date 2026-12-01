import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery
from experiments.ida2_later_headroom import fits_both_offers, preserve_headroom
from experiments.ida2_policy_response import conditioned_stage


class Ida2LaterHeadroomTests(unittest.TestCase):
    def setUp(self):
        self.battery = Battery(20., 20., 40., 20., .95, .95, 20.)

    def test_orders_do_not_cancel_each_other_in_a_partial_fill_check(self):
        position = np.array([4.75, -5., 0.25, 0.])
        early = np.array([2., 0., 0., 0.])
        later = np.array([-2., 0., 0., 0.])
        self.assertFalse(fits_both_offers(position, early, later, self.battery, 3))

    def test_reserves_earlier_and_later_sales_in_terminal_charge(self):
        position = np.zeros(8)
        now, later = np.zeros(8), np.zeros(8)
        now[4], later[5] = 4., 4.
        self.assertFalse(fits_both_offers(position, now, later, self.battery, 6))
        kept = preserve_headroom(position, now, later, self.battery, 6)
        self.assertAlmostEqual(kept[4], 3.6)
        self.assertTrue(fits_both_offers(position, kept, later, self.battery, 6))
        kept[4] += .1
        self.assertFalse(fits_both_offers(position, kept, later, self.battery, 6))

    def test_leaves_nonconflicting_orders_intact(self):
        position = np.zeros(8)
        now, later = np.zeros(8), np.zeros(8)
        now[4], later[5] = -4., 4.
        np.testing.assert_array_equal(preserve_headroom(position, now, later, self.battery, 6), now)

    def test_projected_ida3_uses_only_earlier_features_and_the_simulated_ida2_report(self):
        delivery = pd.date_range("2026-03-01T10:00Z", periods=3, freq="15min")
        gate = pd.Timestamp("2026-02-28T21:00Z")
        root = (pd.DataFrame({"gate": gate}, index=delivery), None, None)
        rows = pd.DataFrame({"gate": gate, "da_price": [50., 60.], "quarter": [45, 46],
                             "ida_price": [999., 998.]}, index=delivery[1:])
        model = Mock(features=["da_price", "ida2_known_spread"])
        model.predict.return_value = np.tile([[5.], [6.]], (1, 9))
        model.scenarios.return_value = np.array([[54., 63.]])
        future = rows, None, (np.ones((2, 2)), np.zeros(2), None)
        _, offers, _ = conditioned_stage(model, root, future, [40., 42., 72.], 1, 20260301)
        inputs = model.predict.call_args.args[0]
        self.assertEqual(inputs.columns.tolist(), ["da_price", "ida2_known_spread"])
        np.testing.assert_array_equal(inputs["ida2_known_spread"], [-8., 12.])
        np.testing.assert_array_equal(offers[:, 4], [55., 66.])
        rows["ida2_known_spread"] = 999.
        with self.assertRaisesRegex(ValueError, "inputs must come from the IDA2 gate"):
            conditioned_stage(model, root, future, [40., 42., 72.], 1, 20260301)
