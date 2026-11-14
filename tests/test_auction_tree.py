import unittest
from itertools import product

import numpy as np

from bess_optimizer.auction_tree import AuctionPaths, decision_nodes, solve_auction_tree
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions


class AuctionTreeTest(unittest.TestCase):
    def test_path_decisions_share_prior_information(self):
        caps = np.ones(2)
        first = AuctionPaths(np.array([[20, 20], [20, 20], [40, 40], [40, 40]]), caps, caps, caps)
        second = AuctionPaths(np.array([[5, 10], [100, 20], [10, 10], [80, 20]]), caps, caps, caps)
        last = AuctionPaths(np.array([[0, 0], [0, 0], [0, 0], [80, 10]]), caps, caps, caps)
        nodes = decision_nodes([first, second, last])
        np.testing.assert_array_equal(nodes, [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 2, 3]])

    def test_tree_can_buy_for_future_auction_and_protect_against_no_fill(self):
        battery = Battery(import_mw=8., export_mw=8., usable_mwh=4., initial_soc_mwh=2.,
                          charge_efficiency=1., discharge_efficiency=1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        assumptions = AuctionAssumptions(fee_eur_mwh=0, final_import_fee_eur_mwh=0)
        solver = make_solver("highs")
        schedule = np.array([0., 0.])
        root = AuctionPaths(np.array([[10., 60.], [15., 60.]]), np.array([20., 60.]),
                            np.array([2., 0.]), np.zeros(2))
        later = AuctionPaths(np.array([[30., 100.], [40., 120.]]), np.array([30., 85.]),
                             np.zeros(2), np.array([0., 2.]))

        def plan(auctions, risk=0.1):
            return solve_auction_tree(schedule, auctions, battery, costs, assumptions, solver, risk, 1.,
                                      deficit_eur_soc=80, surplus_eur_soc=80)[0]

        np.testing.assert_allclose(plan([root]), [0., 0.])
        offered = plan([root, later])
        self.assertLess(offered[0], -3.9)
        self.assertEqual(offered[1], 0.)
        for fills in product((0, 1), repeat=2):
            soc = battery.initial_soc_mwh - np.cumsum(offered * np.asarray(fills) * 0.25)
            self.assertTrue(np.all((0 <= soc) & (soc <= battery.usable_mwh)))
            self.assertLessEqual(abs(soc[-1] - battery.initial_soc_mwh), 1.)

        risky_later = AuctionPaths(np.array([[30., 200.], [40., 10.]]), later.median,
                                   later.buy_cap_mwh, later.sell_cap_mwh)
        self.assertLess(plan([root, risky_later], risk=0)[0], -3.9)
        np.testing.assert_allclose(plan([root, risky_later], risk=1), [0., 0.])
