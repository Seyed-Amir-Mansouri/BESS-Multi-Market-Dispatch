import unittest

import numpy as np
import pyomo.environ as pyo

from bess_optimizer.dispatch import Battery, load_solution, make_solver
from experiments.ida2_inventory_limits import enforce_bid_lots, inventory_slack, use_exact_buy_inventory


class Ida2InventoryLimitsTests(unittest.TestCase):
    def test_exact_buy_guard_applies_charging_efficiency_after_reversal(self):
        battery = Battery()
        model = pyo.ConcreteModel()
        model.period = pyo.RangeSet(0, 0)
        model.buy = pyo.Var(model.period, bounds=(0., 3.))
        model.soc_high = pyo.Var(model.period, bounds=(0., 20.75))
        model.upper_soc = pyo.Constraint(model.period, rule=lambda m, t: m.soc_high[t] == 20. + (m.buy[t] - 1.) / .95)
        model.obj = pyo.Objective(expr=model.buy[0], sense=pyo.maximize)
        self.assertEqual(use_exact_buy_inventory(model, np.array([1.]), battery), 1)
        self.assertFalse(model.upper_soc[0].active)
        load_solution(model, make_solver("highs"))
        self.assertAlmostEqual(pyo.value(model.buy[0]), 1. + .75 / .95)
        self.assertAlmostEqual(pyo.value(model.crossing_buy[0].discharge), 0.)
        self.assertAlmostEqual(pyo.value(model.soc_high[0]), 20.75)

    def test_lot_constraints_floor_subperiod_volume_inside_the_solve(self):
        model = pyo.ConcreteModel()
        model.period = pyo.RangeSet(0, 1)
        model.buy = pyo.Var(model.period, bounds=(0., .062))
        model.sell = pyo.Var(model.period, bounds=(0., .019))
        model.obj = pyo.Objective(expr=sum(model.buy.values()) + sum(model.sell.values()), sense=pyo.maximize)
        enforce_bid_lots(model)
        load_solution(model, make_solver("highs"))
        self.assertAlmostEqual(pyo.value(model.buy[0]), .05)
        self.assertAlmostEqual(pyo.value(model.buy[1]), .05)
        self.assertEqual(pyo.value(model.sell[0]), 0.)

    def test_selling_against_a_scheduled_import_reserves_less_charge(self):
        result = inventory_slack(np.array([-2., 2.]), np.array([4., 0.]), Battery())
        self.assertAlmostEqual(result["excess_sell_reservation_mwh"], 1. / .95 - .95)
        self.assertEqual(result["excess_buy_reservation_mwh"], 0.)
