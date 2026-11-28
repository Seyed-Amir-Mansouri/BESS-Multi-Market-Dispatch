import unittest
from itertools import product

import numpy as np

from bess_optimizer.auction_tree import AuctionPaths, DayAheadGuard, decision_nodes, solve_auction_tree
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions


class AuctionTreeTest(unittest.TestCase):
    def test_day_ahead_branch_uses_only_already_observed_prices(self):
        caps = np.ones(2)
        prices = np.array([[20, 20], [1000, 1000], [30, 30], [-40, -40]])
        first = AuctionPaths(prices, caps, caps, caps)
        second = AuctionPaths(-prices, caps, caps, caps)
        day_ahead = np.array([[10, 10], [10, 10], [40, 40], [40, 40]])
        nodes = decision_nodes([first, second], day_ahead)
        np.testing.assert_array_equal(nodes, [[0, 0, 1, 1], [0, 0, 2, 2]])

    def test_day_ahead_schedule_can_leave_power_for_a_later_sale(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=4, initial_soc_mwh=2,
                          charge_efficiency=1, discharge_efficiency=1)
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        assumptions = AuctionAssumptions(fee_eur_mwh=0, final_import_fee_eur_mwh=0)
        day_ahead = np.tile([0., 30., 25.], (4, 1))
        later = AuctionPaths(np.tile([2., 120., 2.], (4, 1)), np.array([20., 95., 20.]),
                             np.array([0., 0., 1.]), np.array([0., 2., 0.]))
        result = solve_auction_tree(np.array([-2., 2., 0.]), [later], battery, costs, assumptions, make_solver("highs"),
                                    0.10, 1., deficit_eur_soc=80, surplus_eur_soc=80, day_ahead_prices=day_ahead)
        self.assertEqual(result.status, "Optimal")
        np.testing.assert_allclose(result.schedule_mwh, [-2., 1., 1.])

    def test_path_decisions_share_prior_information(self):
        caps = np.ones(2)
        first = AuctionPaths(np.array([[20, 20], [20, 20], [40, 40], [40, 40]]), caps, caps, caps)
        second = AuctionPaths(np.array([[5, 10], [100, 20], [10, 10], [80, 20]]), caps, caps, caps)
        last = AuctionPaths(np.array([[0, 0], [0, 0], [0, 0], [80, 10]]), caps, caps, caps)
        nodes = decision_nodes([first, second, last])
        np.testing.assert_array_equal(nodes, [[0, 0, 0, 0], [0, 0, 1, 1], [0, 1, 2, 3]])

    def test_day_ahead_tree_prices_high_power_on_each_auction_path(self):
        battery = Battery(8., 8., 2., 0., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0., high_power_wear_mw=4., high_power_wear_eur_mwh=20.)
        assumptions = AuctionAssumptions(fee_eur_mwh=0., final_import_fee_eur_mwh=0.)
        prices = np.tile([0., 100., 90.], (2, 1))
        stage = AuctionPaths(np.tile([0., 80., 90.], (2, 1)), np.array([0., 70., 90.]),
                             np.zeros(3), np.array([0., .025, 0.]))
        plan = solve_auction_tree(np.array([-2., 2., 0.]), [stage], battery, costs, assumptions, make_solver("highs"),
                                  .1, 0., deficit_eur_soc=100., surplus_eur_soc=100., day_ahead_prices=prices)
        np.testing.assert_allclose(plan.schedule_mwh, [-2., 1., 1.], atol=1e-7)
        guarded = solve_auction_tree(np.array([-2., 2., 0.]), [stage], battery, costs, assumptions, make_solver("highs"),
                                     .1, 0., deficit_eur_soc=100., surplus_eur_soc=100., day_ahead_prices=prices,
                                     day_ahead_guard=DayAheadGuard(.5, 0., .1))
        np.testing.assert_allclose(guarded.schedule_mwh, [-2., 1.75, .25], atol=1e-7)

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
