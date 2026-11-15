import unittest

import numpy as np

from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.reserve import reserve_plan, stress_margins


class ReservePlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_larger_burst_reduces_joint_reserve_offer(self):
        battery = Battery(usable_mwh=10, initial_soc_mwh=5, charge_efficiency=1, discharge_efficiency=1)
        schedule = np.zeros(8)
        prices = np.ones((8, 2))
        short = reserve_plan(schedule, prices, battery, 1, 2., self.solver)
        long = reserve_plan(schedule, prices, battery, 4, 2., self.solver)
        np.testing.assert_allclose(short[0], 8.)
        np.testing.assert_allclose(short[1], 8.)
        self.assertAlmostEqual(long[0].mean(), 2.)
        self.assertAlmostEqual(long[1].mean(), 2.)
        self.assertLess(stress_margins(schedule, short[0], short[1], battery, 4, 2.)[0], 0.)

    def test_charge_shift_can_hit_a_limit_after_activation(self):
        battery = Battery(usable_mwh=2, initial_soc_mwh=1, charge_efficiency=1, discharge_efficiency=1)
        prices = np.ones((3, 2))
        up, _, margins = reserve_plan([0., 1., -1.], prices, battery, 1, 2., self.solver)
        self.assertAlmostEqual(up[0], 0.)
        self.assertGreater(up[2], 0.)
        self.assertGreaterEqual(min(margins), -1e-7)

    def test_mode_switch_is_optional_and_uses_both_efficiencies(self):
        battery = Battery(usable_mwh=16, initial_soc_mwh=5)
        schedule = [0.5, -0.5 / (battery.discharge_efficiency * battery.charge_efficiency)]
        prices = [[0., 1.], [0., 0.]]
        _, restricted, _ = reserve_plan(schedule, prices, battery, 1, 10., self.solver)
        _, permitted, margins = reserve_plan(schedule, prices, battery, 1, 10., self.solver, allow_mode_switch=True)
        self.assertAlmostEqual(restricted[0], 2.)
        self.assertAlmostEqual(permitted[0], 20.)
        self.assertGreaterEqual(min(margins), -1e-7)

    def test_directional_qualification_is_respected_in_whole_megawatts(self):
        up, down, _ = reserve_plan([0., 0.], np.ones((2, 2)), Battery(), 1, 2., self.solver, qualified_mw=(0., 3.9))
        np.testing.assert_array_equal(up, [0., 0.])
        np.testing.assert_array_equal(down, [3., 3.])
