import unittest
from itertools import product

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions, make_bids, scheduled_dispatch
from bess_optimizer.reserve import reserve_plan, stress_margins
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import burst_recovery_cost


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

    def test_recovery_prices_only_the_correction_beyond_awarded_activation(self):
        rows = pd.DataFrame({"scheduled_mwh": np.zeros(3), "imbalance_up": [1000., 100., 100.],
                             "imbalance_down": [1000., 50., 50.]})
        battery = Battery(charge_efficiency=1, discharge_efficiency=1)
        reserve = ReserveCommitment(np.array([4., 0., 0.]), np.zeros(3), 1, 2.)
        stress = burst_recovery_cost(rows, reserve, battery, TradingCosts(import_eur_mwh=2.), self.solver, 2)
        self.assertAlmostEqual(stress.worst_recovery_eur, 52.)
        self.assertAlmostEqual(stress.max_recovery_mwh, 1.)
        self.assertEqual(stress.activation_cases, 1)
        self.assertAlmostEqual(stress.worst_additional_cost_eur, 57.)

    def test_reserve_survives_later_orders_with_independent_partial_fills(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=4, initial_soc_mwh=2)
        hours = np.full(4, .25)
        schedule = np.zeros(4)
        base = scheduled_dispatch(schedule, hours, battery, self.solver)
        reserve = ReserveCommitment(np.array([2., 2., 0., 0.]), np.zeros(4), 2, 1.5)
        quantiles = np.tile(np.array([120., 100., -30., -20.])[:, None], (1, 9))
        offered, _ = make_bids(base, hours, quantiles, battery, TradingCosts(), AuctionAssumptions(), self.solver,
                               reserve=reserve)
        self.assertGreater(offered[0], 0.)
        self.assertLessEqual(offered[0], 6.)
        for fraction in product((0, .5, 1.), repeat=4):
            cleared = offered * hours * fraction
            margins = stress_margins(cleared, reserve.up_mw, reserve.down_mw, battery, 2, 1.5)
            self.assertGreaterEqual(min(margins), -1e-7)
