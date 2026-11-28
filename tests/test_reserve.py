import unittest
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import SolverResults

from bess_optimizer.activation_risk import REPEAT_FIELDS, repeat_call_fractions
from bess_optimizer.balancing import capacity_features, expected_capacity_payment
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import AuctionAssumptions, make_bids, scheduled_dispatch
from bess_optimizer.reserve_activation import activation_dispatch
from bess_optimizer.reserve import reserve_plan, stress_margins
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change
from bess_optimizer.reserve_planning_study import verify_capacity_positions
from bess_optimizer.reserve_replay import burst_recovery_cost


class ReservePlanTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_time_limit_retains_an_independently_verified_bid(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5)
        schedule, prices = np.zeros(4), np.ones((4, 2))
        options = {"recovery_periods": 1, "repeat_fractions": np.full((4, 2), .25), "combine_full_call": True}
        expected = reserve_plan(schedule, prices, battery, 1, 2., self.solver, **options)
        backend = self.solver[1]
        solve = backend.solve

        def stop_with_bid(model, **settings):
            self.assertEqual(settings["options"], {"time_limit": 1.})
            result = solve(model, load_solutions=False)
            result.solver.termination_condition = pyo.TerminationCondition.maxTimeLimit
            return result

        audit = {}
        with patch.object(backend, "solve", side_effect=stop_with_bid):
            actual = reserve_plan(schedule, prices, battery, 1, 2., self.solver, **options, solve_seconds=1., solve_audit=audit)
        np.testing.assert_array_equal(actual[:2], expected[:2])
        self.assertGreater(np.sum(actual[:2]), 0)
        self.assertEqual(audit["solver_status"], "time limit with a bid")

    def test_time_limit_without_a_verified_bid_leaves_energy_position_unencumbered(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5)
        schedule, prices = np.zeros(4), np.ones((4, 2))
        options = {"recovery_periods": 1, "repeat_fractions": np.ones((4, 2)), "combine_full_call": True,
                   "solve_seconds": .1}
        result = SolverResults()
        result.solver.termination_condition = pyo.TerminationCondition.maxTimeLimit
        audit = {}
        with patch.object(self.solver[1], "solve", return_value=result):
            actual = reserve_plan(schedule, prices, battery, 1, 2., self.solver, **options, solve_audit=audit)
        np.testing.assert_array_equal(actual[:2], np.zeros((2, 4)))
        self.assertEqual(audit["solver_status"], "time limit without a bid")

        def unsafe_incumbent(model, *_):
            for t in model.period:
                model.up[t].value = 5 if t < 3 else 0
                model.down[t].value = 0
            return "time limit with a bid"

        audit = {}
        with patch("bess_optimizer.reserve.solve_reserve_model", side_effect=unsafe_incumbent):
            actual = reserve_plan(schedule, prices, battery, 1, 2., self.solver, **options, solve_audit=audit)
        np.testing.assert_array_equal(actual[:2], np.zeros((2, 4)))
        self.assertEqual(audit["solver_status"], "time limit with a bid that failed verification")
        self.assertIn("reserve and recovery", audit["rejected_bid_reason"])

    def test_larger_burst_reduces_joint_reserve_offer(self):
        battery = Battery(usable_mwh=10, initial_soc_mwh=5, charge_efficiency=1, discharge_efficiency=1)
        schedule = np.zeros(8)
        prices = np.ones((8, 2))
        short = reserve_plan(schedule, prices, battery, 1, 2., self.solver)
        long = reserve_plan(schedule, prices, battery, 4, 2., self.solver)
        np.testing.assert_allclose(short[0], 8.)
        np.testing.assert_allclose(short[1], 8.)
        self.assertAlmostEqual(long[0].mean(), 2.)
        self.assertAlmostEqual(long[1].mean(), 2.)
        self.assertLess(stress_margins(schedule, short[0], short[1], battery, 4, 2.)[0], 0.)

    def test_repeated_calls_allow_less_capacity_in_one_direction(self):
        battery = Battery(usable_mwh=10, initial_soc_mwh=5, charge_efficiency=1, discharge_efficiency=1)
        schedule = np.zeros(8)
        prices = np.ones((8, 2))
        duty = np.tile([.5, 0.], (8, 1))
        up, down, _ = reserve_plan(schedule, prices, battery, 1, 2., self.solver, repeat_fractions=duty)
        self.assertAlmostEqual(.25 * (duty[:, 0] @ up), 2.)
        np.testing.assert_allclose(down, 8.)
        one_call = ReserveCommitment(np.full(8, 8), down, 1, 2., repeat_fractions=duty)
        self.assertEqual(one_call.position_status(schedule, np.full(8, .25), battery, 0, None), (False, False))

    def test_combined_guard_holds_energy_for_a_full_call_after_repeated_calls(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=4, initial_soc_mwh=1.2,
                          charge_efficiency=1, discharge_efficiency=1)
        schedule = np.zeros(3)
        hours = np.full(3, .25)
        duty = np.tile([.4, 0.], (3, 1))
        prices = np.tile([1., 0.], (3, 1))
        original, _, _ = reserve_plan(schedule, prices, battery, 1, 1.25, self.solver,
                                      recovery_periods=1, repeat_fractions=duty)
        protected, down, _ = reserve_plan(schedule, prices, battery, 1, 1.25, self.solver,
                                         recovery_periods=1, repeat_fractions=duty, combine_full_call=True)
        self.assertEqual(original.sum(), 8)
        self.assertEqual(protected.sum(), 6)
        guard = ReserveCommitment(original, down, 1, 1.25, repeat_fractions=duty, combine_full_call=True)
        self.assertEqual(guard.position_status(schedule, hours, battery, 2, None), (False, False))
        safe = ReserveCommitment(protected, down, 1, 1.25, repeat_fractions=duty, combine_full_call=True)
        self.assertEqual(safe.position_status(schedule, hours, battery, 2, None), (True, True))
        for t in range(2):
            activation = duty.copy()
            activation[t, 0] = 1.
            actual = activation_dispatch(schedule, np.column_stack((protected, down)), activation, battery, 2,
                                         export_first=True)
            np.testing.assert_allclose(actual[3], actual[4])
            self.assertAlmostEqual(actual[2][-1], battery.target_soc_mwh)

    def test_combined_call_can_use_the_recovery_window_beyond_the_nominal_cash_buffer(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5,
                          charge_efficiency=1, discharge_efficiency=1)
        schedule = np.zeros(3)
        duty = np.tile([.5, 0.], (3, 1))
        accepted, _, _ = reserve_plan(schedule, np.tile([1., 0.], (3, 1)), battery, 1, 1., self.solver,
                                      recovery_periods=1, repeat_fractions=duty, combine_full_call=True)
        self.assertEqual(accepted.tolist(), [4, 4, 0])

    def test_fixed_charging_efficiency_recovers_capacity_with_the_same_stress(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=8,
                          charge_efficiency=.8, discharge_efficiency=.8)
        schedule = np.zeros(3)
        duty = np.tile([0., .5], (3, 1))
        prices = np.tile([0., 15.], (3, 1))
        options = dict(recovery_periods=1, repeat_fractions=duty, combine_full_call=True)
        old = reserve_plan(schedule, prices, battery, 1, 2., self.solver, **options)
        new = reserve_plan(schedule, prices, battery, 1, 2., self.solver,
                           mode_specific_efficiency=True, **options)
        self.assertEqual(old[1].sum(), 8)
        self.assertEqual(new[1].sum(), 13)
        for full in range(2):
            fractions = duty.copy()
            fractions[full, 1] = 1.
            for export_first in (True, False):
                _, _, energy, requested, delivered, _, _ = activation_dispatch(
                    schedule, np.column_stack(new[:2]), fractions, battery, 2, export_first=export_first)
                np.testing.assert_allclose(requested, delivered)
                self.assertAlmostEqual(energy[-1], battery.target_soc_mwh)

    def test_mode_specific_charge_shifts_remain_valid_after_partial_energy_fills(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5,
                          charge_efficiency=.8, discharge_efficiency=.85)
        position = np.array([-.8, .8, 0., 0., 0.])
        duration = np.full(len(position), .25)
        up, down = np.array([1., 1., 2., 0., 2.]), np.array([1., 1., 0., 2., 2.])
        guard = ReserveCommitment(up, down, 1, 2., repeat_fractions=np.full((len(position), 2), .2),
                                  combine_full_call=True, mode_specific_efficiency=True)
        lower, upper, _, _ = guard.protection(position, duration, battery)
        expected = guard.full_call_shifts(position, duration, battery)
        for share in (0., .35, 1.):
            partial = lower + share * (upper - lower)
            base = charge_change(partial, battery)
            actual = np.column_stack((base - charge_change(partial + duration * up, battery),
                                      charge_change(partial - duration * down, battery) - base))
            np.testing.assert_allclose(expected, actual, atol=1e-9)

    def test_activation_forecast_excludes_recent_and_future_days(self):
        day = pd.Timestamp("2026-10-25")
        periods = pd.date_range("2026-10-25 00:00", periods=100, freq="15min", tz="Europe/Madrid").tz_convert("UTC")
        quarters = np.tile(np.arange(96), 12)
        dates = np.repeat(pd.date_range(day - pd.Timedelta(days=10), periods=12).to_numpy(), 96)
        history = pd.DataFrame({"date": dates, "quarter": quarters, REPEAT_FIELDS[0]: .25, REPEAT_FIELDS[1]: .125})
        history.loc[history["date"].gt(day - pd.Timedelta(days=3)), list(REPEAT_FIELDS)] = 1.
        fractions = repeat_call_fractions(history, periods)
        np.testing.assert_allclose(fractions, np.tile([.25, .125], (100, 1)))
        self.assertIsNone(repeat_call_fractions(history.loc[history["quarter"].ne(3)], periods))
        older_peak = history["date"].eq(day - pd.Timedelta(days=4))
        history.loc[older_peak, REPEAT_FIELDS[0]] = .8
        higher = repeat_call_fractions(history, periods, quantile=.95)
        ordinary = repeat_call_fractions(history, periods)
        np.testing.assert_allclose(ordinary[:, 0], .415)
        np.testing.assert_allclose(higher[:, 0], .6075)
        with self.assertRaises(ValueError):
            repeat_call_fractions(history, periods, quantile=1.01)

    def test_tighter_quantile_comparison_rejects_weaker_fractions_or_changed_schedule(self):
        before = pd.DataFrame({"delivery_utc": ["2026-10-05T00:00Z"], "duration_minutes": [15],
                               "scheduled_mwh": [1.], REPEAT_FIELDS[0]: [.2], REPEAT_FIELDS[1]: [.3]})
        after = before.assign(**{REPEAT_FIELDS[0]: .25, REPEAT_FIELDS[1]: .32})
        offers = (Path("reference"), Path("candidate"))
        with patch("bess_optimizer.reserve_planning_study.pd.read_csv", side_effect=[before, after]):
            verify_capacity_positions(offers, 15, tighter_quantile=True)
        invalid = (after.assign(**{REPEAT_FIELDS[1]: .29}), after.assign(scheduled_mwh=-1.),
                   after.drop(columns="scheduled_mwh"))
        for candidate in invalid:
            with patch("bess_optimizer.reserve_planning_study.pd.read_csv", side_effect=[before, candidate]):
                with self.assertRaises(ValueError):
                    verify_capacity_positions(offers, 15, tighter_quantile=True)

    def test_capacity_forecast_uses_auction_results_released_before_the_date_specific_gate(self):
        dates = pd.to_datetime(["2026-08-06", "2026-08-06", "2026-08-06", "2026-11-06"])
        stamps = pd.to_datetime(["2026-08-06T00:00Z", "2026-08-06T00:15Z", "2026-08-06T00:30Z", "2026-11-06T00:00Z"])
        frame = pd.DataFrame({"date": dates, "delivery_utc": stamps})
        da = frame.assign(market="DA", status="cleared", price_eur_mwh=60.,
                          volume_report_issued_at=["2026-08-05T13:00+02:00"] * 3 + ["2026-11-05T13:00+01:00"])
        ida = frame.assign(market="IDA1", status="cleared", price_eur_mwh=73., volume_report_issued_at=[
            "2026-08-05T15:45+02:00", "2026-08-05T16:00+02:00", "2026-08-05T15:45", "2026-11-05T16:15+01:00",
        ])
        features = capacity_features(frame, pd.concat([da, ida], ignore_index=True))
        np.testing.assert_allclose(features["da_known_price"], 60.)
        np.testing.assert_allclose(features["ida1_known_spread"], [13., np.nan, np.nan, 13.])
        da.at[0, "status"] = "cancelled"
        cancelled = capacity_features(frame, pd.concat([da, ida], ignore_index=True))
        self.assertTrue(np.isnan(cancelled["ida1_known_spread"].iat[0]))

    def test_capacity_payment_weights_marginal_prices_above_the_quote(self):
        quantiles = np.vstack((np.full(len(QUANTILES), 20.), 20. + 40. * QUANTILES))
        np.testing.assert_allclose(expected_capacity_payment(quantiles), [10., 24.998])

    def test_charge_shift_can_hit_a_limit_after_activation(self):
        battery = Battery(usable_mwh=2, initial_soc_mwh=1, charge_efficiency=1, discharge_efficiency=1)
        prices = np.ones((3, 2))
        up, _, margins = reserve_plan([0., 1., -1.], prices, battery, 1, 2., self.solver)
        self.assertAlmostEqual(up[0], 0.)
        self.assertGreater(up[2], 0.)
        self.assertGreaterEqual(min(margins), -1e-7)

    def test_mode_switch_is_optional_and_uses_both_efficiencies(self):
        battery = Battery(usable_mwh=16, initial_soc_mwh=5)
        schedule = [0.5, -0.5 / (battery.discharge_efficiency * battery.charge_efficiency)]
        prices = [[0., 1.], [0., 0.]]
        _, restricted, _ = reserve_plan(schedule, prices, battery, 1, 10., self.solver)
        _, permitted, margins = reserve_plan(schedule, prices, battery, 1, 10., self.solver, allow_mode_switch=True)
        self.assertAlmostEqual(restricted[0], 2.)
        self.assertAlmostEqual(permitted[0], 20.)
        self.assertGreaterEqual(min(margins), -1e-7)

    def test_directional_qualification_is_respected_in_whole_megawatts(self):
        up, down, _ = reserve_plan([0., 0.], np.ones((2, 2)), Battery(), 1, 2., self.solver, qualified_mw=(0., 3.9))
        np.testing.assert_array_equal(up, [0., 0.])
        np.testing.assert_array_equal(down, [3., 3.])

    def test_recovery_prices_only_the_correction_beyond_awarded_activation(self):
        rows = pd.DataFrame({"scheduled_mwh": np.zeros(3), "imbalance_up": [1000., 100., 100.],
                             "imbalance_down": [1000., 50., 50.]})
        battery = Battery(charge_efficiency=1, discharge_efficiency=1)
        reserve = ReserveCommitment(np.array([4., 0., 0.]), np.zeros(3), 1, 2.)
        stress = burst_recovery_cost(rows, reserve, battery, TradingCosts(import_eur_mwh=2.), self.solver, 2)
        self.assertAlmostEqual(stress.worst_recovery_eur, 52.)
        self.assertAlmostEqual(stress.max_recovery_mwh, 1.)
        self.assertEqual(stress.activation_cases, 1)
        self.assertAlmostEqual(stress.worst_additional_cost_eur, 57.)

    def test_reserve_survives_later_orders_with_independent_partial_fills(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=4, initial_soc_mwh=2)
        hours = np.full(4, .25)
        schedule = np.zeros(4)
        base = scheduled_dispatch(schedule, hours, battery, self.solver)
        reserve = ReserveCommitment(np.array([2., 2., 0., 0.]), np.zeros(4), 2, 1.5)
        quantiles = np.tile(np.array([120., 100., -30., -20.])[:, None], (1, 9))
        offered, _ = make_bids(base, hours, quantiles, battery, TradingCosts(), AuctionAssumptions(), self.solver,
                               reserve=reserve)
        self.assertGreater(offered[0], 0.)
        self.assertLessEqual(offered[0], 6.)
        for fraction in product((0, .5, 1.), repeat=4):
            cleared = offered * hours * fraction
            margins = stress_margins(cleared, reserve.up_mw, reserve.down_mw, battery, 2, 1.5)
            self.assertGreaterEqual(min(margins), -1e-7)
