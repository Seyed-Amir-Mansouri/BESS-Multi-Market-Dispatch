import unittest
from types import SimpleNamespace

import numpy as np

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from experiments.ida2_replacement_surplus import sale_cash, sale_order


class IDA2SurplusRepairTests(unittest.TestCase):
    def setUp(self):
        self.study = SimpleNamespace(auction=AuctionAssumptions(fee_eur_mwh=.5, opposing_volume_share=.01),
                                     costs=TradingCosts(revenue_tax_fraction=.1, revenue_tax_markets=("IDA3",)))
        self.battery = Battery()
        self.nominal = np.array([-1., 0., 0., 0.])
        self.products = np.array([1, 2])
        self.depth = np.full((2, 2, 2), 1000.)
        self.rates = np.full((1, 2), 40.), np.full((1, 2), 70.)

    def order(self, prices, depth):
        pool = AuctionScenarios(np.asarray(prices), depth)
        return sale_order(self.study, self.nominal, self.battery, 2, self.products, np.full(2, 20.),
                          np.full(2, 1000.), pool, self.rates)

    def test_sells_the_surplus_in_a_feasible_lot_at_the_better_contract(self):
        product, amount = self.order([[35., 100.], [38., 90.]], self.depth)

        self.assertEqual(product, 1)
        self.assertAlmostEqual(amount, .9)
        self.assertLessEqual(amount / self.battery.discharge_efficiency, self.battery.charge_efficiency)

    def test_repair_needs_opposing_buy_volume_and_more_value_than_delivery(self):
        no_buyers = self.depth.copy()
        no_buyers[..., 1] = 0.

        self.assertIsNone(self.order([[90., 100.], [95., 90.]], no_buyers))
        self.assertIsNone(self.order([[25., 30.], [25., 30.]], self.depth))

    def test_tax_is_due_on_positive_eligible_sale_revenue(self):
        amounts = sale_cash(self.study, np.array([1., 1.]), np.array([100., -50.]))
        np.testing.assert_array_equal(amounts, [89.5, -50.5])


if __name__ == "__main__":
    unittest.main()
