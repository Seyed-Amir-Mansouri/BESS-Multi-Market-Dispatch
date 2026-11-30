import unittest
import json
from itertools import product
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from bess_optimizer.backtest import asset_settings
from bess_optimizer.day_ahead_horizon import ALIGNED_CARRY, CARRY, GUARDED_CARRY, RESET, simulate
from bess_optimizer.day_ahead_fill_study import cleared_position
from bess_optimizer.dispatch import Battery, Dispatch, PrefixCashLimit, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from bess_optimizer.ida1 import dispatch_after_fills
from bess_optimizer.overnight_replay import value_overnight_inventory


class DispatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_asset_config_preserves_reference_defaults_and_explicit_zero_overrides(self):
        args = SimpleNamespace(asset_config=None, import_mw=None, export_mw=None, usable_mwh=None, import_cost=None,
                               export_cost=None, import_tax=None, export_tax=None, wear_cost=None)
        battery, costs, assumptions, continuous = asset_settings(args)
        self.assertEqual((battery, costs, assumptions, continuous), (Battery(), TradingCosts(), None, None))
        args.asset_config = Mock()
        args.asset_config.read_text.return_value = json.dumps({
            "battery": {"usable_mwh": 32, "terminal_soc_mwh": 15, "charge_efficiency": .91},
            "costs": {"export_eur_mwh": .5, "revenue_tax_fraction": .049},
            "auction_assumptions": {"final_import_fee_eur_mwh": .27},
            "continuous_assumptions": {"fee_eur_mwh": .17, "opposing_volume_share": .015},
        })
        args.export_cost = 0.
        battery, costs, assumptions, continuous = asset_settings(args)
        self.assertEqual((battery.initial_soc_mwh, battery.target_soc_mwh, battery.charge_efficiency), (16., 15., .91))
        self.assertEqual((costs.export_eur_mwh, costs.revenue_tax_fraction), (0., .049))
        self.assertEqual(assumptions.final_import_fee_eur_mwh, .27)
        self.assertEqual((continuous.fee_eur_mwh, continuous.opposing_volume_share, continuous.slippage_eur_mwh), (.17, .015, 2.))

    def test_automatic_solver_skips_size_limited_gurobi(self):
        gurobi = SimpleNamespace(available=lambda **_: True, options={})
        highs = SimpleNamespace(available=lambda **_: True, options={})
        solvers = {"gurobi_direct": gurobi, "highs": highs}
        with patch("bess_optimizer.dispatch.pyo.SolverFactory", side_effect=solvers.__getitem__), \
                patch("bess_optimizer.dispatch.gurobi_supports_replay", return_value=False) as probe:
            self.assertEqual(make_solver("auto"), ("highs", highs))
            self.assertEqual(make_solver("gurobi"), ("gurobi", gurobi))
        probe.assert_called_once_with(gurobi)

    def test_automatic_solver_falls_back_when_license_is_unavailable_during_probe(self):
        class GurobiError(Exception):
            def __init__(self, errno):
                self.errno = errno

        codes = SimpleNamespace(NO_LICENSE=10009, SIZE_LIMIT_EXCEEDED=10010)
        module = SimpleNamespace(GurobiError=GurobiError, GRB=SimpleNamespace(Error=codes))
        gurobi = SimpleNamespace(available=lambda **_: True, options={}, solve=Mock())
        solvers = {"gurobi_direct": gurobi, "highs": self.solver[1]}
        with patch.dict("sys.modules", {"gurobipy": module}), \
                patch("bess_optimizer.dispatch.pyo.SolverFactory", side_effect=solvers.__getitem__):
            for code in (codes.NO_LICENSE, codes.SIZE_LIMIT_EXCEEDED):
                gurobi.solve.side_effect = GurobiError(code)
                self.assertEqual(make_solver("auto")[0], "highs")
            gurobi.solve.side_effect = GurobiError(10014)
            with self.assertRaises(GurobiError):
                make_solver("auto")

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

    def test_forecast_agreement_keeps_each_models_expected_cash_above_the_reference(self):
        battery = Battery(1., 1., 1., 0., 1., 1.)
        hours, costs = np.ones(2), TradingCosts(wear_eur_mwh_discharged=0.)
        prices = np.array([[0., 1000.], [200., 0.]])
        zero = np.zeros(2)
        reference = Dispatch(zero, zero, zero, self.solver[0])
        pooled = solve_dispatch(prices, hours, battery, costs, self.solver)
        agreed = solve_dispatch(prices, hours, battery, costs, self.solver, risk_reference=reference, forecast_group_sizes=(1, 1))
        self.assertGreater(pooled.exported_mwh.sum(), .5)
        self.assertTrue(np.all(agreed.settle(prices, costs).sum(axis=1) >= -1e-7))
        np.testing.assert_allclose(agreed.exported_mwh, 0., atol=1e-8)

    def test_three_day_dispatch_enforces_bounds_at_both_midnights(self):
        battery = Battery(10., 10., 10., 5., 1., 1.)
        prices = np.array([80., 80., 0., 0., 100., 100.])
        plan = solve_dispatch(prices, np.ones(6), battery, TradingCosts(wear_eur_mwh_discharged=0.), self.solver,
                              interim_soc_bounds=((1, 2., 3.), (3, 6., 7.)))
        np.testing.assert_allclose(plan.soc_mwh[[1, 3, 5]], [2., 7., 5.], atol=1e-8)

    def test_day_ahead_fill_guard_protects_every_independent_fill_path(self):
        battery = Battery(5, 5, 2, 1, .9, .95)
        prices, hours, costs = np.array([0., 100., 0., 100.]), np.ones(4), TradingCosts()
        unguarded = solve_dispatch(prices, hours, battery, costs, self.solver)
        guarded = solve_dispatch(prices, hours, battery, costs, self.solver, minimum_day_ahead_fill=.8)

        def charge_paths(dispatch):
            change = dispatch.imported_mwh * battery.charge_efficiency - dispatch.exported_mwh / battery.discharge_efficiency
            return battery.initial_soc_mwh + np.cumsum(np.array(list(product((.8, 1.), repeat=4))) * change, axis=1)

        self.assertLess(charge_paths(unguarded).min(), 0.)
        guarded_paths = charge_paths(guarded)
        self.assertGreaterEqual(guarded_paths.min(), -1e-8)
        self.assertLessEqual(guarded_paths.max(), battery.usable_mwh + 1e-8)
        self.assertAlmostEqual(guarded.soc_mwh[-1], battery.target_soc_mwh)
        self.assertGreater(guarded.exported_mwh.sum(), 0.)

    def test_day_ahead_fill_guard_keeps_the_target_reachable_after_the_cutoff(self):
        battery = Battery(2, 2, 20, 10, 1., 1.)
        prices, hours, costs = np.tile([0., 100.], 5), np.ones(10), TradingCosts()
        protected_charge = solve_dispatch(prices, hours, battery, costs, self.solver, minimum_day_ahead_fill=.5)
        protected_recovery = solve_dispatch(prices, hours, battery, costs, self.solver, minimum_day_ahead_fill=.5,
                                            day_ahead_recovery_periods=1)
        full_schedule = protected_charge.exported_mwh - protected_charge.imported_mwh
        reduced_buys = np.where(full_schedule < 0, full_schedule * .5, full_schedule)
        with self.assertRaisesRegex(RuntimeError, "Terminal SOC cannot be restored"):
            dispatch_after_fills(reduced_buys, hours, battery, self.solver, first_period=9)

        guarded_schedule = protected_recovery.exported_mwh - protected_recovery.imported_mwh
        for fill in product((.5, 1.), repeat=len(hours)):
            physical = dispatch_after_fills(guarded_schedule * fill, hours, battery, self.solver, first_period=9)
            self.assertAlmostEqual(physical.soc_mwh[-1], battery.target_soc_mwh)

    def test_day_ahead_fill_study_keeps_unsafe_days_out_of_profit_comparisons(self):
        battery = Battery(8, 8, 4, 2, 1., 1.)
        rows = pd.DataFrame({"imported_mwh": [0., 2., 2., 0.], "exported_mwh": [2., 0., 0., 2.], "duration_minutes": 15})
        _, unsafe = cleared_position(rows, battery, .75, "sell", 2, 2.)
        self.assertEqual(unsafe["status"], "Charge outside limits")

        cleared, physical = cleared_position(rows, battery, .75, "buy", 2, 2.)
        self.assertEqual(physical["status"], "Replay")
        np.testing.assert_allclose(cleared["imported_mwh"], [0., 1.5, 1.5, 0.])
        np.testing.assert_allclose(cleared["exported_mwh"], rows["exported_mwh"])
        _, out_of_tolerance = cleared_position(rows, battery, .75, "buy", 2, .5)
        self.assertEqual(out_of_tolerance["status"], "Closing schedule outside intraday tolerance")

    def test_single_negative_price_interval_cannot_make_money_by_cycling_in_place(self):
        decision = solve_dispatch(np.array([-150.]), np.full(1, 0.25), Battery(), TradingCosts(), self.solver,
                                  risk_weight=0.1)
        np.testing.assert_allclose(decision.imported_mwh, 0, atol=1e-8)
        np.testing.assert_allclose(decision.exported_mwh, 0, atol=1e-8)

    def test_relative_cvar_protects_profit_against_the_reference_in_each_path(self):
        prices = np.array([[0., 2., 20.], [0., 100., 12.]])
        battery = Battery(import_mw=1, export_mw=1, usable_mwh=1, initial_soc_mwh=0,
                          charge_efficiency=1, discharge_efficiency=1)
        hours = np.ones(3)
        costs = TradingCosts(wear_eur_mwh_discharged=0)
        reference = solve_dispatch(prices[0], hours, battery, costs, self.solver)
        absolute = solve_dispatch(prices, hours, battery, costs, self.solver, risk_weight=1)
        relative = solve_dispatch(prices, hours, battery, costs, self.solver, risk_weight=1,
                                  risk_reference=reference)
        self.assertGreater(absolute.exported_mwh[1], 0)
        np.testing.assert_allclose(relative.settle(prices, costs), reference.settle(prices, costs), atol=1e-8)

    def test_first_day_cash_limit_restricts_buying_for_the_next_day(self):
        battery = Battery(import_mw=1, export_mw=1, usable_mwh=1, initial_soc_mwh=.5,
                          charge_efficiency=1, discharge_efficiency=1)
        forecast = np.array([10., 100.])
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        unrestricted = solve_dispatch(forecast, np.ones(2), battery, costs, self.solver)
        limit = PrefixCashLimit(np.array([[50.], [20.]]), np.zeros(2), max_shortfall_eur=20.)
        limited = solve_dispatch(forecast, np.ones(2), battery, costs, self.solver, cash_limit=limit)
        self.assertAlmostEqual(unrestricted.imported_mwh[0], .5)
        self.assertAlmostEqual(limited.imported_mwh[0], .4)
        self.assertAlmostEqual(limited.soc_mwh[-1], .5)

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

    def test_expected_revenue_tax_is_calculated_before_averaging_prices(self):
        battery = Battery(1., 1., 1., 0., 1., 1.)
        prices = np.array([[9., 100.], [9., -80.]])
        hours = np.ones(2)
        untaxed = solve_dispatch(prices, hours, battery, TradingCosts(wear_eur_mwh_discharged=0.), self.solver)
        self.assertAlmostEqual(untaxed.exported_mwh.sum(), 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0., revenue_tax_fraction=.049)
        self.assertAlmostEqual(untaxed.settle(prices, costs, hours=hours).sum(axis=1).mean(), -1.45)
        taxed = solve_dispatch(prices, hours, battery, costs, self.solver)
        np.testing.assert_allclose(taxed.exported_mwh, 0, atol=1e-8)

    def test_power_wear_can_make_slower_discharge_more_profitable(self):
        prices = np.array([0., 100., 90.])
        hours = np.ones(3)
        battery = Battery(4., 4., 2., 0., 1., 1.)
        flat = TradingCosts(wear_eur_mwh_discharged=0.)
        wear = TradingCosts(wear_eur_mwh_discharged=0., high_power_wear_mw=1., high_power_wear_eur_mwh=20.)
        fast = solve_dispatch(prices, hours, battery, flat, self.solver)
        slower = solve_dispatch(prices, hours, battery, wear, self.solver)
        np.testing.assert_allclose(fast.exported_mwh, [0., 2., 0.])
        np.testing.assert_allclose(slower.exported_mwh, [0., 1., 1.])
        self.assertAlmostEqual(fast.settle(prices, wear, hours=hours).sum(), 180.)
        self.assertAlmostEqual(slower.settle(prices, wear, hours=hours).sum(), 190.)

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

    def test_two_day_plan_carries_state_and_restores_the_shared_final_charge(self):
        battery = Battery(import_mw=1, export_mw=1, usable_mwh=1, initial_soc_mwh=0.5,
                          charge_efficiency=1, discharge_efficiency=1)
        data = pd.DataFrame({"date": ["2026-08-01"] * 2 + ["2026-08-02"] * 2, "duration_minutes": 60,
                             "price_eur_mwh": [0., 100., 0., 100.], "forecast_eur_mwh": [0., 100., 0., 100.],
                             "forward_price_eur_mwh": [0., 100., 0., 100.]})
        result = simulate(data, battery, TradingCosts(wear_eur_mwh_discharged=0), self.solver)
        carry = result.loc[result["strategy"].eq(CARRY)]
        self.assertAlmostEqual(carry["net_eur"].sum(), 150.)
        self.assertAlmostEqual(result.loc[result["strategy"].eq(RESET), "net_eur"].sum(), 100.)
        self.assertAlmostEqual(carry["soc_mwh"].iloc[1], carry["opening_soc_mwh"].iloc[2])
        self.assertAlmostEqual(carry["soc_mwh"].iloc[-1], battery.initial_soc_mwh)
        shifted = data.assign(forward_price_eur_mwh=data["forward_price_eur_mwh"] + 1000.)
        result = simulate(shifted, battery, TradingCosts(wear_eur_mwh_discharged=0), self.solver)
        aligned = result.loc[result["strategy"].eq(ALIGNED_CARRY)]
        self.assertAlmostEqual(aligned["net_eur"].sum(), 150.)
        self.assertAlmostEqual(aligned["second_day_level_correction_eur_mwh"].iat[0], -1000.)
        guarded = result.loc[result["strategy"].eq(GUARDED_CARRY)]
        self.assertAlmostEqual(guarded["soc_mwh"].iloc[1], 0.25)
        self.assertAlmostEqual(guarded["net_eur"].sum(), 125., delta=1e-5)
        self.assertAlmostEqual(guarded["soc_mwh"].iloc[-1], battery.initial_soc_mwh)

    def test_overnight_settlement_reaches_recorded_target_after_a_partial_fill(self):
        asset = Battery(import_mw=4, export_mw=4, usable_mwh=4, initial_soc_mwh=2,
                        charge_efficiency=1, discharge_efficiency=1)
        day = battery_for_delivery(asset, pd.DataFrame({"opening_soc_mwh": [2, 2, 2], "target_soc_mwh": [3, 3, 3]}))
        physics = dispatch_after_fills(np.array([-1., 0., .5]), np.full(3, .25), day, self.solver, first_period=2)
        np.testing.assert_allclose(physics.soc_mwh, [3., 3., 3.])
        np.testing.assert_allclose(physics.imported_mwh, [1., 0., 0.])
        np.testing.assert_allclose(physics.exported_mwh, [0., 0., 0.])
        with self.assertRaises(ValueError):
            battery_for_delivery(asset, pd.DataFrame({"opening_soc_mwh": [2, 2], "target_soc_mwh": [2, 3]}))

    def test_overnight_inventory_uses_prior_forecast_and_preserves_total_cash(self):
        dates = ["2026-08-01", "2026-08-02"]
        daily = pd.DataFrame({"date": dates, "strategy": GUARDED_CARRY, "net_eur": [-50., 80.],
                              "closing_soc_mwh": [3., 2.]})
        plan = pd.DataFrame({"date": dates, "strategy": GUARDED_CARRY, "forward_price_eur_mwh": [200., 60.],
                             "second_day_level_correction_eur_mwh": [-10., 0.]})
        asset = Battery(initial_soc_mwh=2, discharge_efficiency=.9)
        marked = value_overnight_inventory(daily, plan, asset, TradingCosts(wear_eur_mwh_discharged=10))
        np.testing.assert_allclose(marked["inventory_value_change_eur"], [36., -36.])
        self.assertAlmostEqual(marked["net_with_inventory_eur"].sum(), daily["net_eur"].sum())
