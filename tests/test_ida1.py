import itertools
import unittest
from dataclasses import replace
from datetime import date
from unittest.mock import patch

import numpy as np
from pyomo.opt import SolverResults, TerminationCondition

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import (
    AuctionAssumptions, clear_bids, dispatch_after_fills, estimate_bid_economics, gate_for_delivery, make_bids,
    scheduled_dispatch,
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

    def test_adaptive_quotes_select_acceptance_for_the_underlying_price_paths(self):
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        assumptions = AuctionAssumptions(opposing_volume_share=1.)
        hours = np.full(2, .25)
        baseline = solve_dispatch(np.zeros(2), hours, battery, costs, self.solver)
        for distribution, price, expected in (([-50, -48, -45, -43, -40, -25, -15, -10, -5], [-40., -20.], -15.),
                                               ([-100, -80, -60, -15, 55, 78, 90, 110, 150], [-60., 50.], -15.)):
            with self.subTest(paths=price):
                estimates = np.array([distribution, np.zeros(9)])
                inputs = np.zeros(2), estimates, np.column_stack([price, np.zeros(2)]), np.array([[4., 0.], [0., 0.]]), [0., 0.]
                economics = estimate_bid_economics(*inputs, battery, costs, assumptions)
                alternatives = tuple(estimate_bid_economics(*inputs, battery, costs, assumptions, acceptance_quantile=q)
                                     for q in (.25, .90))
                audit = {}
                offered, limits = make_bids(baseline, hours, estimates, battery, costs, assumptions, self.solver, economics,
                                           .2, 1., quote_options=alternatives, quote_audit=audit)
                np.testing.assert_allclose(offered, [-4., 0.])
                self.assertEqual(limits[0], expected)
                self.assertEqual(audit["status"], "optimal")
                complete = baseline.exported_mwh - baseline.imported_mwh + offered * hours
                self.assertTrue((dispatch_after_fills(complete, hours, battery, self.solver).soc_mwh <= battery.usable_mwh).all())

    def test_adaptive_timeout_without_a_solution_uses_the_fixed_policy(self):
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        costs, assumptions = TradingCosts(), AuctionAssumptions(opposing_volume_share=1.)
        hours = np.full(2, .25)
        baseline = solve_dispatch(np.zeros(2), hours, battery, costs, self.solver)
        estimates = np.repeat(np.linspace(-50., -10., 9)[None, :], 2, axis=0)
        inputs = np.zeros(2), estimates, estimates.T, np.array([[4., 0.], [0., 0.]]), [0., 0.]
        fixed = estimate_bid_economics(*inputs, battery, costs, assumptions)
        extra = estimate_bid_economics(*inputs, battery, costs, assumptions, acceptance_quantile=.90)
        args = baseline, hours, estimates, battery, costs, assumptions, self.solver, fixed, .1, 1.
        expected = make_bids(*args)
        timeout = SolverResults()
        timeout.solver.termination_condition = TerminationCondition.maxTimeLimit
        backend = self.solver[1]
        actual_solve = backend.solve
        audit = {}
        with patch.object(backend, "solve") as mocked:
            mocked.side_effect = lambda *a, **k: timeout if mocked.call_count == 1 else actual_solve(*a, **k)
            submitted = make_bids(*args, quote_options=(extra,), quote_audit=audit)
        self.assertEqual(audit["status"], "fixed quotes used")
        for realized, reference in zip(submitted, expected, strict=True):
            np.testing.assert_allclose(realized, reference, equal_nan=True)

    def test_continuous_quote_keeps_a_better_limit_with_the_same_fills(self):
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        costs, assumptions = TradingCosts(wear_eur_mwh_discharged=0), AuctionAssumptions(opposing_volume_share=1.)
        hours = np.full(2, .25)
        baseline = solve_dispatch(np.zeros(2), hours, battery, costs, self.solver)
        estimates = np.array([[0., 0., 10., 20., 30., 40., 50., 60., 70.], np.zeros(9)])
        inputs = (np.zeros(2), estimates, np.array([[65., 0.], [65., 0.]]), np.array([[0., 4.], [0., 0.]]), [0., 0.])
        fixed = estimate_bid_economics(*inputs, battery, costs, assumptions, settle_at_limit=True, execution_buffer=2.)
        better = estimate_bid_economics(*inputs, battery, costs, assumptions, settle_at_limit=True, execution_buffer=2.,
                                       acceptance_quantile=.25)
        np.testing.assert_array_equal(fixed.sell_paths[:, 0], better.sell_paths[:, 0])
        offered, prices = make_bids(baseline, hours, estimates, battery, costs, assumptions, self.solver, fixed, .2, 1.,
                                    quote_options=(better,))
        np.testing.assert_array_equal(offered, [4., 0.])
        self.assertAlmostEqual(prices[0], 40.)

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

    def test_sell_inventory_bound_prices_an_import_offset_and_crossing_separately(self):
        battery = Battery(import_mw=4, export_mw=4, usable_mwh=8, initial_soc_mwh=3,
                          terminal_soc_mwh=4.6, charge_efficiency=.8, discharge_efficiency=.8)
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        assumptions = AuctionAssumptions()
        hours = np.ones(2)
        position = np.array([-2., 0.])
        baseline = scheduled_dispatch(position, hours, battery, self.solver)
        estimates = np.zeros((2, 9))
        economics = estimate_bid_economics(np.zeros(2), estimates, np.array([[100., 0.]]),
                                          np.array([[0., 400.], [0., 0.]]), [0., 0.], battery, costs, assumptions)
        exact = replace(economics, exact_sell_soc=np.array([True, False]))
        for tolerance, old_sell, new_sell in ((1.6, 1.2, 2.), (2.85, 2.2, 3.)):
            with self.subTest(tolerance=tolerance):
                for values, expected in ((economics, old_sell), (exact, new_sell)):
                    offered, _ = make_bids(baseline, hours, estimates, battery, costs, assumptions, self.solver,
                                           values, max_terminal_error_mwh=tolerance)
                    np.testing.assert_allclose(offered, [expected, 0.])
                    for fraction in (0., .25, .5, .75, 1.):
                        applied = scheduled_dispatch(position + fraction * offered * hours, hours, battery, self.solver)
                        self.assertGreaterEqual(applied.soc_mwh[-1] + 1e-8, battery.target_soc_mwh - tolerance)

    def test_incremental_future_value_changes_bid_sizing_within_the_original_limits(self):
        battery = Battery(1., 1., 2., 1., 1., 1.)
        costs, assumptions = TradingCosts(wear_eur_mwh_discharged=0.), AuctionAssumptions()
        hours = np.ones(2)
        estimates = np.zeros((2, 9))
        baseline = scheduled_dispatch(np.zeros(2), hours, battery, self.solver)
        values = estimate_bid_economics(np.full(2, 100.), estimates, np.array([[30., 0.]]),
                                       np.array([[0., 100.], [0., 0.]]), [0., 0.], battery, costs, assumptions)
        original, _ = make_bids(baseline, hours, estimates, battery, costs, assumptions, self.solver, values,
                                max_terminal_error_mwh=.5)
        advised = replace(values, continuation_eur_per_mwh=np.array([150., 0.]))
        reviewed, limit = make_bids(baseline, hours, estimates, battery, costs, assumptions, self.solver, advised,
                                    max_terminal_error_mwh=.5)
        np.testing.assert_allclose(original, [0., 0.])
        np.testing.assert_allclose(reviewed, [.5, 0.])
        self.assertEqual(limit[0], values.sell_limit[0])
        self.assertTrue(np.isnan(limit[1]))

    def test_correlated_depth_limits_scenario_fills_without_raising_submission_caps(self):
        battery, assumptions, costs = Battery(), AuctionAssumptions(), TradingCosts()
        prices = np.array([[60.], [60.], [43.], [60.]])
        depth = np.array([[[100., 0.]], [[100., 30.]], [[100., 200.]], [[100., 200.]]])
        forecasts = np.full((1, 9), 50.)
        original = estimate_bid_economics(np.array([50.]), forecasts, prices, np.array([[100., 100.]]),
                                         [0., 0.], battery, costs, assumptions)
        modeled = estimate_bid_economics(np.array([50.]), forecasts, prices, np.array([[100., 100.]]),
                                        [0., 0.], battery, costs, assumptions, opposing_volume_paths=depth)
        np.testing.assert_allclose(modeled.sell_cap, original.sell_cap)
        np.testing.assert_allclose(modeled.sell_paths[:, 0], [0., .3, 0., 1.])
        np.testing.assert_allclose(modeled.buy_paths[:, 0], [0., 0., 1., 0.])
