import unittest
from itertools import product

import numpy as np

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change
from bess_optimizer.reserve_repair import corrective_bids, economic_correction


class CorrectiveTradingTest(unittest.TestCase):
    def test_lower_tail_risk_can_rule_out_a_profitable_average_correction(self):
        battery = Battery(4, 4, 4, 2, 1, 1)
        position, hours = np.array([.75, 0., 0., 0.]), np.full(4, .25)
        reserve = ReserveCommitment(np.zeros(4), np.zeros(4), 1, .25)
        forecasts = np.full((4, len(QUANTILES)), 100.)
        paths = np.array([[100., 50., 100., 100.], [100., 120., 100., 100.]])
        volume = np.array([[0., 0.], [4., 4.], [0., 0.], [0., 0.]])
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        assumptions = AuctionAssumptions(quote_buffer_eur_mwh=40., opposing_volume_share=1.)
        economics = estimate_bid_economics(forecasts[:, 4], forecasts, paths, volume, [0., 0.],
                                           battery, costs, assumptions)
        args = position, hours, battery, economics, reserve, 3, .25, make_solver("highs"), costs, assumptions, np.full((4, 2), 90.)
        mean_offer, _ = economic_correction(*args, 0.)
        risk_offer, _ = economic_correction(*args, .25)
        self.assertAlmostEqual(mean_offer[1], -3.)
        self.assertFalse(risk_offer.any())

    def test_two_early_orders_share_the_remaining_charge_target(self):
        battery = Battery(4, 4, 4, 2, 1, 1)
        hours, position = np.full(4, .25), np.array([.75, 0., 0., 0.])
        reserve = ReserveCommitment(np.zeros(4), np.zeros(4), 1, .25)
        estimates = np.full((4, len(QUANTILES)), 100.)
        paths = np.array([[100., 50., 120., 100.], [100., 120., 50., 100.]])
        volume = np.array([[0., 0.], [2., 2.], [2., 2.], [0., 0.]])
        assumptions = AuctionAssumptions(quote_buffer_eur_mwh=40., opposing_volume_share=1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        economics = estimate_bid_economics(estimates[:, 4], estimates, paths, volume, [0., 0.], battery, costs, assumptions)
        offered, _ = economic_correction(position, hours, battery, economics, reserve, 3, .25, make_solver("highs"),
                                         costs, assumptions, np.full((4, 2), 100.), .25)
        np.testing.assert_allclose(offered, [0., -2., -1., 0.])
        self.assertAlmostEqual(np.dot(-offered, hours), .75)

    def test_buffer_only_correction_compares_signed_recovery_prices_in_both_directions(self):
        battery = Battery(4, 4, 4, 2, 1, 1)
        hours = np.full(4, .25)
        reserve = ReserveCommitment(np.zeros(4), np.zeros(4), 1, .25)
        costs = TradingCosts(import_eur_mwh=3., wear_eur_mwh_discharged=5.)
        assumptions = AuctionAssumptions(opposing_volume_share=1., final_import_fee_eur_mwh=.5)
        prices = np.tile([-10., 90.], (4, 1))
        volume = np.array([[0., 0.], [4., 4.], [0., 0.], [0., 0.]])
        solver = make_solver("highs")
        for side, market_price, expected in ((1, 50., -3.), (1, 91., 0.), (-1, 50., 3.), (-1, -15., 0.)):
            with self.subTest(side=side, market_price=market_price):
                position = np.array([side * .75, 0., 0., 0.])
                self.assertEqual(reserve.position_status(position, hours, battery, 3, .25), (False, True))
                quantiles = np.full((4, len(QUANTILES)), market_price)
                econ = estimate_bid_economics(quantiles[:, 4], quantiles, quantiles.T, volume, [0., 0.],
                                               battery, costs, assumptions, settle_at_limit=True)
                offered, _ = economic_correction(position, hours, battery, econ, reserve, 3, .25, solver,
                                                 costs, assumptions, prices, .1)
                np.testing.assert_allclose(offered, [0., expected, 0., 0.])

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
