import unittest

import numpy as np

from experiments.auction_timing_alignment import QUARTERS, align_price_curves


class AuctionTimingAlignmentTests(unittest.TestCase):
    def test_alignment_moves_the_price_peak_in_the_direction_of_the_demand_change(self):
        quarter = QUARTERS
        price = np.exp(-((quarter - 54.) / 6.) ** 2)
        demand = 8_000. * price + 6_500. * np.exp(-((quarter - 82.) / 5.) ** 2)
        unchanged, offsets = align_price_curves(quarter, price[None], demand[None], demand)
        np.testing.assert_array_equal(unchanged, price[None])
        np.testing.assert_array_equal(offsets, np.zeros((3, 1)))

        earlier_demand = np.interp(quarter + 3, quarter, demand)
        earlier_price, offsets = align_price_curves(quarter, price[None], demand[None], earlier_demand)
        self.assertLess(earlier_price[0].argmax(), price.argmax())
        self.assertLessEqual(np.abs(offsets).max(), 4)
        np.testing.assert_array_equal(earlier_price[0, [0, -1]], price[[0, -1]])
