import unittest

import numpy as np

from bess_optimizer.day_ahead_revenue_tax import export_levy, optimize
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch


class DayAheadRevenueTaxTest(unittest.TestCase):
    def test_tax_on_export_value_can_remove_a_profitable_cycle(self):
        battery = Battery(4., 4., 1., 0., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        prices, hours = np.array([97., 100.]), np.array([.25, .25])
        solver = make_solver("highs")
        base = solve_dispatch(prices, hours, battery, costs, solver)
        pre_tax = optimize(prices, hours, 0., battery, costs, solver)
        taxed = optimize(prices, hours, .049, battery, costs, solver)
        np.testing.assert_allclose(pre_tax.exported_mwh, base.exported_mwh, atol=1e-7)
        np.testing.assert_allclose(pre_tax.exported_mwh, [0., 1.], atol=1e-7)
        np.testing.assert_allclose(taxed.exported_mwh, [0., 0.], atol=1e-7)
        np.testing.assert_allclose(export_levy(np.array([-100., 100.]), .049), [0., 4.9])
