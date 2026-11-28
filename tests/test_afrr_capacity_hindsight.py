import unittest
from dataclasses import replace

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus, capacity_segments
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import verify_curves
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import build_benchmark, solve_benchmark, solve_benchmark_model


class JointCapacityHindsightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_capacity_segments_preserve_repricing_and_missing_offer_sizes(self):
        results = [(0, 0, 0.), (1, 1, 5.), (2, 2, 10.), (4, 3, 12.), (5, 3, 11.)]
        reconstructed = [(span.first_mw + x, span.first_award + span.award_step * x, span.first_cash + span.cash_step * x)
                         for span in capacity_segments(results) for x in range(span.last_mw - span.first_mw + 1)]
        self.assertEqual(reconstructed, results)

    def test_public_menu_reproduces_the_causal_award_and_marginal_price(self):
        timeline = pd.date_range("2026-08-05", periods=2, freq="15min", tz="UTC")
        key = timeline[0], "up"
        curves = {key: pd.DataFrame({"offer_eur_mw": [1., 3.], "offered_mw": [3., 7.], "indicator": ["", ""]})}
        saved = pd.DataFrame({"matched": [True], "quote_eur_mw": [2.], "offer_mw": [1.], "public_award_mw": [5.],
                              "public_price_eur_mw": [3.], "simulated_award_mw": [1.], "simulated_capacity_eur": [3.]},
                             index=pd.MultiIndex.from_tuples([key]))
        causal = np.zeros((2, 2))
        causal[0, 0] = 1
        menu = capacity_menus(timeline, curves, saved, causal, (3, 3), 1)
        seen = [(span.first_mw + x, span.first_award + span.award_step * x, span.first_cash + span.cash_step * x)
                for span in menu[0, 0] for x in range(span.last_mw - span.first_mw + 1)]
        self.assertEqual(seen, [(0, 0, 0.), (1, 1, 3.), (2, 2, 4.), (3, 2, 4.)])
        saved.at[key, "simulated_capacity_eur"] = 2.
        with self.assertRaisesRegex(ValueError, "reproduce the original"):
            capacity_menus(timeline, curves, saved, causal, (3, 3), 1)

    def test_public_menu_and_replay_use_the_same_rounded_award(self):
        timeline = pd.date_range("2026-08-05", periods=2, freq="15min", tz="UTC")
        key = timeline[0], "up"
        book = pd.DataFrame({"delivery_utc": key[0], "direction": "up",
                             "offer_eur_mw": [5., 10., 12.], "offered_mw": [5., 5., 20.], "indicator": ""})
        market = pd.DataFrame({"afrr_reserve_up_mw": [8.], "afrr_reserve_up_price": [10.]}, index=timeline[:1])
        bids = pd.DataFrame({"reserve_up_mw": [4.], "afrr_reserve_up_price_q50": [10.]}, index=timeline[:1])
        replay = verify_curves(book, market, bids, round_awards=True).set_index(["delivery_utc", "direction"])
        self.assertAlmostEqual(replay.at[key, "unrounded_award_mw"], 4 / 3)
        self.assertEqual(replay.at[key, "simulated_award_mw"], 1)
        self.assertEqual(replay.at[key, "simulated_capacity_eur"], 10.)
        causal = np.array([[4., 0.], [0., 0.]])
        menu = capacity_menus(timeline, {key: book}, replay, causal, (5, 0), 1)
        seen = [(span.first_mw + x, span.first_award + span.award_step * x, span.first_cash + span.cash_step * x)
                for span in menu[0, 0] for x in range(span.last_mw - span.first_mw + 1)]
        self.assertEqual(seen, [(0, 0, 0.), (1, 1, 10.), (2, 1, 10.), (3, 1, 10.), (4, 1, 10.), (5, 2, 20.)])

    def test_common_quotes_include_real_causal_prices_and_other_possible_awards(self):
        timeline = pd.date_range("2026-08-05T00:00Z", periods=2, freq="15min")
        key = timeline[0], "up"
        curves = {key: pd.DataFrame({"offer_eur_mw": [1., 3.], "offered_mw": [3., 7.], "indicator": ""})}
        saved = pd.DataFrame({"matched": [True], "quote_eur_mw": [4.], "offer_mw": [1.], "public_award_mw": [5.],
                              "public_price_eur_mw": [3.], "simulated_award_mw": [0.], "simulated_capacity_eur": [0.]},
                             index=pd.MultiIndex.from_tuples([key]))
        causal = np.array([[1., 0.], [0., 0.]])
        self.assertEqual(capacity_menus(timeline, curves, saved, causal, (1, 0), 1), {})
        combined = capacity_menus(timeline, curves, saved, causal, (1, 0), 1, {key: (2., 4.)})
        self.assertEqual(combined[0, 0], capacity_segments([(0, 0, 0.), (1, 1, 3.)]))
        with self.assertRaisesRegex(ValueError, "common forecast menu"):
            capacity_menus(timeline, curves, saved, causal, (1, 0), 1, {key: (2.,)})

    def test_joint_repeated_call_limits_cover_the_full_offered_amount(self):
        zeros = np.zeros(3)
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5,
                          charge_efficiency=1, discharge_efficiency=1)
        menu = {(t, 0): capacity_segments([(mw, mw, 10. * mw) for mw in range(5)]) for t in range(2)}
        reserve = JointReserve(pd.Timestamp("2026-08-04T14:00Z"), menu, np.zeros((3, 2)), np.zeros((3, 2)),
                               EnergyPriceLimits(-1000., 1000.), True, False, terminal_margin_mwh=1.)
        options = zeros, zeros, zeros, (), 2, 0., battery, TradingCosts(), 0., self.solver
        original = solve_benchmark(*options, joint_reserve=reserve)
        guarded = replace(reserve, repeat_fractions=np.tile([.75, 0.], (3, 1)))
        updated = solve_benchmark(*options, joint_reserve=guarded)
        self.assertAlmostEqual(original.feasible_eur, 80.)
        self.assertAlmostEqual(updated.feasible_eur, 50.)

    def test_joint_benchmark_credits_charging_efficiency_for_downward_calls(self):
        zeros = np.zeros(3)
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=8,
                          charge_efficiency=.8, discharge_efficiency=.8)
        menu = {(t, 1): capacity_segments([(mw, mw, 15. * mw) for mw in range(9)]) for t in range(2)}
        reserve = JointReserve(pd.Timestamp("2026-08-04T14:00Z"), menu, np.zeros((3, 2)), np.zeros((3, 2)),
                               EnergyPriceLimits(-1000., 1000.), True, False, terminal_margin_mwh=2.,
                               repeat_fractions=np.tile([0., .5], (3, 1)), combine_full_call=True)
        values = []
        for mode_specific in (False, True):
            policy = replace(reserve, mode_specific_efficiency=mode_specific)
            model = build_benchmark(zeros, zeros, zeros, (), 2, 0., battery, TradingCosts(), 0., self.solver,
                                    joint_reserve=policy)
            for t in model.period:
                model.da.charge[t].fix(0.)
                model.da.discharge[t].fix(0.)
            model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
            values.append(solve_benchmark_model(model, self.solver).feasible_eur)
        np.testing.assert_allclose(values, [120., 195.])

    def test_joint_clearing_changes_day_ahead_to_leave_capacity_for_a_call(self):
        battery = Battery(4, 4, 2, 1, 1, 1)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        gate = pd.Timestamp("2026-08-04T14:00Z")
        reserve = JointReserve(gate, {(0, 0): capacity_segments([(0, 0, 0.), (1, 1, 25.), (2, 2, 50.)])},
                               np.array([[1., 0.], [0., 0.]]), np.array([[150., 0.], [0., 0.]]),
                               EnergyPriceLimits(-1000., 1000.), True, False)
        prices = np.array([100., 10.])
        shared = prices, prices, prices, (), 1, 0., battery, costs, 0., self.solver
        solution = solve_benchmark(*shared, joint_reserve=reserve)
        self.assertAlmostEqual(solution.feasible_eur, 165.)
        self.assertAlmostEqual(solution.upper_eur, 165.)
        model = build_benchmark(*shared, joint_reserve=reserve)
        model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
        solve_benchmark_model(model, self.solver)
        self.assertAlmostEqual(pyo.value(model.capacity[0, 0].award), 2.)
        self.assertAlmostEqual(pyo.value(model.nominal[0]), .5)
        restricted = solve_benchmark(*shared, joint_reserve=replace(reserve, terminal_margin_mwh=.25))
        self.assertAlmostEqual(restricted.feasible_eur, 127.5)

    def test_recovery_only_repairs_charge_when_imbalances_offers_would_pay_to_cycle(self):
        zeros = np.zeros(4)
        battery = Battery(4, 4, 2, 1, 1, 1)
        reserve = JointReserve(pd.Timestamp("2026-08-04T14:00Z"), {}, np.zeros((4, 2)), np.zeros((4, 2)),
                               EnergyPriceLimits(-1000., 1000.), True, False)
        result = solve_benchmark(zeros, np.full(4, 1000.), np.full(4, -1000.), (), 2, 0., battery,
                                 TradingCosts(wear_eur_mwh_discharged=0.), 0., self.solver, joint_reserve=reserve)
        self.assertAlmostEqual(result.feasible_eur, 0.)
        self.assertAlmostEqual(result.upper_eur, 0.)

    def test_downward_award_can_reverse_export_only_when_configured(self):
        zero = np.zeros(2)
        battery = Battery(4, 4, 2, 1, 1, 1)
        menu = {(0, 1): capacity_segments([(mw, mw, 10. * mw) for mw in range(4)])}
        reserve = JointReserve(pd.Timestamp("2026-08-04T14:00Z"), menu, np.array([[0., 1.], [0., 0.]]),
                               np.array([[0., -100.], [0., 0.]]), EnergyPriceLimits(-1000., 1000.), True, False)
        options = zero, zero, zero, (), 1, 0., battery, TradingCosts(wear_eur_mwh_discharged=0.), 0., self.solver
        for permitted, expected_mw, expected_cash in ((False, 2., 70.), (True, 3., 105.)):
            model = build_benchmark(*options, joint_reserve=replace(reserve, allow_mode_switch=permitted))
            for t, (charge, discharge) in enumerate(((0., .5), (.5, 0.))):
                model.da.charge[t].fix(charge)
                model.da.discharge[t].fix(discharge)
            model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
            result = solve_benchmark_model(model, self.solver)
            self.assertAlmostEqual(pyo.value(model.capacity[0, 1].award), expected_mw)
            self.assertAlmostEqual(result.feasible_eur, expected_cash)
