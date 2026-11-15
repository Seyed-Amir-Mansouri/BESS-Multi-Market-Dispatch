import unittest
from itertools import product

import numpy as np

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change
from bess_optimizer.reserve_repair import corrective_bids


class CorrectiveTradingTest(unittest.TestCase):
    def test_independent_partial_fills_never_worsen_any_charge_checkpoint(self):
        battery = Battery(8, 8, 4, 2, .9, .92)
        hours, recovery, tolerance = np.full(6, .25), 5, .2
        forecasts = np.full((len(hours), len(QUANTILES)), 100.)
        volume = np.array([[0., 0.], [3., 3.], [3., 3.], [0., 0.], [0., 0.], [0., 0.]])
        economics = estimate_bid_economics(np.full(6, 100.), forecasts, forecasts.T, volume, np.zeros(2),
                                            battery, TradingCosts(), AuctionAssumptions(opposing_volume_share=1.))
        solver = make_solver("highs")

        for side in (1, -1):
            with self.subTest(observed_change=side):
                position = np.array([side * 1.2, 0., 0., 0., 0., 0.])
                reserve = ReserveCommitment(np.array([0., 2., 0., 0., 0., 0.]), np.array([0., 0., 2., 0., 0., 0.]),
                                            1, .8, allow_mode_switch=True)

                def violations(schedule):
                    lower, upper, loss, gain = reserve.protection(schedule, hours, battery)
                    np.testing.assert_array_less(lower - 1e-8, schedule)
                    np.testing.assert_array_less(schedule, upper + 1e-8)
                    minimum, maximum = reserve.inventory_limits(hours, battery, loss, gain, recovery, tolerance)
                    soc = battery.initial_soc_mwh + np.cumsum(charge_change(schedule, battery))
                    return np.stack([np.maximum(minimum - soc, 0.), np.maximum(soc - maximum, 0.)])

                order, _ = corrective_bids(position, hours, battery, economics, reserve, recovery, tolerance, solver)
                indices = np.flatnonzero(order)
                self.assertEqual(indices.tolist(), [1, 2])
                self.assertTrue(np.all(side * order[indices] < 0))
                before = violations(position)
                self.assertGreater(before.sum(), 0.)
                for fraction in product((0., .25, 1.), repeat=len(indices)):
                    updates = np.zeros(len(order))
                    updates[indices] = order[indices] * hours[indices] * fraction
                    np.testing.assert_array_less(violations(position + updates), before + 1e-7)
                self.assertAlmostEqual(violations(position + order * hours).sum(), 0.)
