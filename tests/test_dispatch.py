import unittest

import numpy as np

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch


class DispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_power_inventory_and_fee_accounting(self):
        battery = Battery(import_mw=5, export_mw=3, usable_mwh=6, initial_soc_mwh=2)
        costs = TradingCosts(2, 3, 5)
        prices = np.array([-40., 140., 170., 120.])
        hours = np.full(4, 0.25)
        decision = solve_dispatch(prices, hours, battery, costs, self.solver)
        self.assertTrue(np.all(decision.imported_mwh <= hours * 5 + 1e-8))
        self.assertTrue(np.all(decision.exported_mwh <= hours * 3 + 1e-8))
        np.testing.assert_allclose(decision.imported_mwh * decision.exported_mwh, 0, atol=1e-8)
        np.testing.assert_allclose(decision.soc_mwh, 2 + np.cumsum(
            decision.imported_mwh * 0.95 - decision.exported_mwh / 0.95))
        self.assertAlmostEqual(decision.soc_mwh[-1], 2)
        net = (np.dot(prices, decision.exported_mwh - decision.imported_mwh)
               - 8 * decision.exported_mwh.sum() - 2 * decision.imported_mwh.sum())
        self.assertAlmostEqual(decision.settle(prices, costs).sum(), net)

    def test_cvar_can_avoid_trade_with_negative_tail(self):
        prices = np.array([[20., 180.], [20., 0.]])
        costs = TradingCosts()
        risk_neutral = solve_dispatch(prices, np.ones(2), Battery(), costs, self.solver)
        defensive = solve_dispatch(prices, np.ones(2), Battery(), costs, self.solver, risk_weight=1)
        self.assertGreater(risk_neutral.exported_mwh.sum(), 1)
        np.testing.assert_allclose(defensive.exported_mwh, 0, atol=1e-8)

    def test_marginal_import_and_export_taxes_change_the_dispatch(self):
        prices = np.array([20., 40.])
        hours = np.ones(2)
        battery = Battery(charge_efficiency=1, discharge_efficiency=1)
        untaxed = solve_dispatch(prices, hours, battery, TradingCosts(), self.solver)
        self.assertAlmostEqual(untaxed.exported_mwh.sum(), 20)
        for charges in ({"import_tax_eur_mwh": 16.}, {"export_tax_eur_mwh": 16.}):
            with self.subTest(charges=charges):
                taxed = solve_dispatch(prices, hours, battery, TradingCosts(**charges), self.solver)
                np.testing.assert_allclose(taxed.exported_mwh, 0, atol=1e-8)

    def test_hindsight_dispatch_respects_energy_budget(self):
        battery = Battery()
        costs = TradingCosts()
        prices = np.array([10., 240., 10., 240.])
        hours = np.ones(len(prices))
        full = solve_dispatch(prices, hours, battery, costs, self.solver)
        matched = solve_dispatch(prices, hours, battery, costs, self.solver, max_discharge_mwh=4)
        self.assertAlmostEqual(matched.exported_mwh.sum(), 4)
        self.assertAlmostEqual(matched.soc_mwh[-1], battery.initial_soc_mwh)
        self.assertLess(matched.settle(prices, costs).sum(), full.settle(prices, costs).sum())
