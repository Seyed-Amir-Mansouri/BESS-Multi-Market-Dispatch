import itertools
import unittest
from datetime import date

import numpy as np

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import (
    AuctionAssumptions, clear_bids, dispatch_after_fills, estimate_bid_economics, gate_for_delivery, make_bids,
)


class IntradayReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_quantile_price_limits_apply_to_the_bids_and_fill_model(self):
        battery = Battery()
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        assumptions = AuctionAssumptions()
        hours = np.ones(2)
        baseline = solve_dispatch(np.zeros(2), hours, battery, costs, self.solver)
        quantiles = np.array([[-80, -70, -60, -50, -40, -30, -20, -10, 0],
                              [10, 20, 30, 40, 50, 60, 70, 80, 90]])
        paths = np.array([[-40., 50.], [-20., 30.]])
        economics = estimate_bid_economics(np.zeros(2), quantiles, paths, np.full((2, 2), 100.),
                                           [0., 0.], battery, costs, assumptions, acceptance_quantile=.75)
        np.testing.assert_allclose(economics.buy_fill, [.5, 1.])
        np.testing.assert_allclose(economics.sell_fill, [1., .5])
        offered, limits = make_bids(baseline, hours, quantiles, battery, costs, assumptions, self.solver, economics)
        self.assertLess(offered[0], 0)
        self.assertGreater(offered[1], 0)
        np.testing.assert_allclose(limits, [-30., 40.])

    def test_gate_is_previous_local_day_even_on_clock_change(self):
        self.assertEqual(gate_for_delivery(date(2026, 10, 25)).isoformat(), "2026-10-24T15:00:00+02:00")
        self.assertEqual(gate_for_delivery(date(2026, 10, 26)).isoformat(), "2026-10-25T15:00:00+01:00")

    def test_fills_respect_price_limit_marginal_fraction_volume_and_cancellation(self):
        bids = np.array([8., -8., 8., -8., 8., -8.])
        limits = np.full(len(bids), 40.)
        prices = np.array([45., 35., 40., 41., np.nan, 40.])
        buy = np.array([350., 800., 900., 900., 900., 900.])
        sell = np.array([800., 800., 800., 800., 800., 900.])
        fills = clear_bids(bids, limits, prices, buy, sell, np.full(len(bids), 0.25), AuctionAssumptions())
        np.testing.assert_allclose(fills, [0.875, -2, 1, 0, 0, -1])

    def test_bids_keep_all_partial_schedules_feasible_and_restore_inventory(self):
        battery = Battery(import_mw=8, export_mw=6, usable_mwh=10, initial_soc_mwh=5)
        costs = TradingCosts()
        hours = np.full(6, 0.5)
        baseline = solve_dispatch(np.array([80., 90., 100., 100., 85., 80.]), hours, battery, costs, self.solver)
        median = np.array([100., -40., 15., 180., 220., 50.])
        quantiles = np.tile(median[:, None], (1, 9))
        offered, limit = make_bids(baseline, hours, quantiles, battery, costs, AuctionAssumptions(), self.solver)
        self.assertTrue((offered > 0).any() and (offered < 0).any())
        self.assertTrue(np.isfinite(limit[offered != 0]).all())
        np.testing.assert_allclose(offered * 10, np.round(offered * 10))
        for fractions in itertools.product((0, 0.5, 1), repeat=len(hours)):
            schedule = baseline.exported_mwh - baseline.imported_mwh + offered * hours * fractions
            physical = dispatch_after_fills(schedule, hours, battery, self.solver)
            self.assertAlmostEqual(physical.soc_mwh[-1], battery.initial_soc_mwh)
            np.testing.assert_allclose(physical.soc_mwh, battery.initial_soc_mwh + np.cumsum(
                physical.imported_mwh * battery.charge_efficiency - physical.exported_mwh / battery.discharge_efficiency,
            ))
            self.assertTrue(np.all(physical.soc_mwh >= -1e-7))
            self.assertTrue(np.all(physical.soc_mwh <= battery.usable_mwh + 1e-7))
            self.assertTrue(np.all(physical.imported_mwh <= battery.import_mw * hours + 1e-7))
            self.assertTrue(np.all(physical.exported_mwh <= battery.export_mw * hours + 1e-7))

    def test_recovery_prices_imbalanced_fills_even_when_average_inventory_is_balanced(self):
        battery = Battery(import_mw=1, export_mw=1, usable_mwh=2, initial_soc_mwh=1,
                          charge_efficiency=1, discharge_efficiency=1)
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        assumptions = AuctionAssumptions(quote_buffer_eur_mwh=0)
        hours = np.ones(2)
        baseline = solve_dispatch(np.zeros(2), hours, battery, costs, self.solver)
        quantiles = np.tile(np.array([-20., 100.])[:, None], (1, 9))
        # The cheap buy clears on the first path and the high sale on the second.
        paths = np.array([[-30., 90.], [-10., 110.]])
        volumes = np.full((2, 2), 100.)

        def bids(premiums):
            economics = estimate_bid_economics(np.zeros(2), quantiles, paths, volumes, premiums,
                                               battery, costs, assumptions)
            offered, _ = make_bids(baseline, hours, quantiles, battery, costs, assumptions, self.solver, economics)
            return offered

        np.testing.assert_allclose(bids([0., 0.]), [-1., 1.])
        np.testing.assert_allclose(bids([120., 120.]), [0., 0.])

        economics = estimate_bid_economics(np.zeros(2), quantiles, paths, volumes, [0., 0.],
                                           battery, costs, assumptions)
        offered, _ = make_bids(baseline, hours, quantiles, battery, costs, assumptions, self.solver,
                               economics, max_terminal_error_mwh=0.3)
        np.testing.assert_allclose(offered, [-0.3, 0.3])
