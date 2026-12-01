import unittest

import numpy as np

from bess_optimizer.dispatch import Battery
from experiments.ida2_later_headroom import fits_both_offers, preserve_headroom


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
