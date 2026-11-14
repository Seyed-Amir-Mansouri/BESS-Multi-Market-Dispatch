import unittest
from datetime import date

import numpy as np

from bess_optimizer.balancing import reserve_headroom
from bess_optimizer.continuous import execute_order
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.ida1 import dispatch_after_fills
from bess_optimizer.market import Market


class MarketExecutionTest(unittest.TestCase):
    def test_auction_gates_and_ida3_eligible_periods_on_clock_change(self):
        day = date(2026, 10, 25)
        self.assertEqual(Market.IDA2.intraday_gate(day).isoformat(), "2026-10-24T22:00:00+02:00")
        self.assertEqual(Market.IDA3.intraday_gate(day).isoformat(), "2026-10-25T10:00:00+01:00")
        self.assertEqual(list(Market.IDA3.eligible_periods(day)), list(range(53, 101)))

    def test_terminal_correction_cannot_change_locked_delivery(self):
        battery = Battery()
        solver = make_solver("highs")
        schedule = np.array([1.0, 4.0, -3.0, 3.0])
        physical = dispatch_after_fills(schedule, np.full(4, .25), battery, solver, first_period=2)
        net = physical.exported_mwh - physical.imported_mwh
        np.testing.assert_allclose(net[:2], schedule[:2])
        self.assertAlmostEqual(physical.soc_mwh[-1], battery.initial_soc_mwh)

    def test_continuous_fill_uses_limit_volume_and_mw_to_mwh_conversion(self):
        tape = [(None, 95, 40), (None, 99, 80), (None, 102, 120)]
        self.assertAlmostEqual(execute_order(tape, -2, 100, .01, 2), -0.1)
        self.assertAlmostEqual(execute_order(tape, 1, 100, .01, 2), 0.25)

    def test_reserve_headroom_checks_inventory_and_net_dispatch(self):
        battery = Battery()
        up, down = reserve_headroom(np.array([0., 10., 0.]), np.array([0., 20., 40.]), battery, .25)
        np.testing.assert_allclose(up, [0., 10., 20.])
        np.testing.assert_allclose(down, [20., 30., 0.])
