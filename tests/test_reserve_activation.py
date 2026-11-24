import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import Market
from bess_optimizer.overnight_reserve import compare
from bess_optimizer.reserve_activation import ActivationObserver, activation_dispatch, provider_profiles, replay_profile, system_profiles
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import activation_comparison, replayed_awards


class ReserveActivationTest(unittest.TestCase):
    def test_two_directions_keep_gross_flows_and_inventory_extremes(self):
        battery = Battery(4, 4, 4, 2, .8, .8)
        awards = np.array([[4, 4], [0, 0]])
        fractions = np.array([[.5, .5], [0, 0]])
        expected_soc = [1.775, 2.]
        for export_first, minimum, maximum in ((True, 1.375, 2.), (False, 1.775, 2.4)):
            imported, exported, soc, requested, delivered, low, high = activation_dispatch(
                np.zeros(2), awards, fractions, battery, 1, export_first=export_first,
            )
            np.testing.assert_allclose(imported, [.5, .28125])
            np.testing.assert_allclose(exported, [.5, 0.])
            np.testing.assert_allclose(soc, expected_soc)
            np.testing.assert_allclose(requested, delivered)
            self.assertAlmostEqual(low, minimum)
            self.assertAlmostEqual(high, maximum)

    def test_separated_cash_for_activations_recovery_and_nominal_metering(self):
        rows = pd.DataFrame({"scheduled_mwh": [0., 0.], "imbalance_up": 80., "imbalance_down": 40.,
                             "grid_charge_eur": 0., "energy_tax_eur": 0., "wear_eur": 0., "imbalance_eur": 0.,
                             "delivery_utc": pd.date_range("2026-08-01", periods=2, freq="15min", tz="UTC")})
        battery = Battery(4, 4, 4, 2, .8, .8)
        costs = TradingCosts(import_eur_mwh=2, import_tax_eur_mwh=3, export_eur_mwh=4, wear_eur_mwh_discharged=5)
        result, ledger = replay_profile(rows, np.array([[4., 4.], [0., 0.]]),
                                       (np.array([[.5, .5], [0., 0.]]), np.array([[200., 50.], [0., 0.]])),
                                       battery, costs, 1, export_first=True)
        np.testing.assert_allclose(ledger["imbalance_eur"], [0, -.28125 * 40])
        self.assertAlmostEqual(result["activation_eur"], 75)
        self.assertAlmostEqual(result["energy_delta_eur"], 75 - .28125 * 40 - .78125 * 5 - .5 * 9)
        self.assertTrue(result["fully_delivered"])

        rows.loc[1, "imbalance_eur"] = -3
        result_with_nominal, _ = replay_profile(rows, np.array([[4., 4.], [0., 0.]]),
                                                (np.array([[.5, .5], [0., 0.]]), np.array([[200., 50.], [0., 0.]])),
                                                battery, costs, 1, export_first=True)
        self.assertAlmostEqual(result_with_nominal["energy_delta_eur"], result["energy_delta_eur"] + 3)

    def test_repeated_calls_can_exhaust_storage_and_recovery_power(self):
        imported, exported, soc, requested, delivered, _, _ = activation_dispatch(
            np.zeros(3), np.array([[4, 0], [4, 0], [0, 0]]), np.array([[1, 0], [1, 0], [0, 0]]),
            Battery(2, 4, 4, 1, 1, 1), 2, export_first=True,
        )
        np.testing.assert_allclose(imported, [0, 0, .5])
        np.testing.assert_allclose(exported, [1, 0, 0])
        np.testing.assert_allclose(soc, [0, 0, .5])
        np.testing.assert_allclose(requested - delivered, [[0, 0], [1, 0], [0, 0]])

    def test_activation_recovery_respects_the_next_delivery_days_opening_commitment(self):
        battery = Battery(4, 4, 4, 2, 1, 1, terminal_soc_mwh=2.5)
        awards = np.array([[4., 0.], [0., 0.], [0., 0.]])
        fractions = np.array([[1., 0.], [0., 0.], [0., 0.]])
        _, _, soc, requested, delivered, _, _ = activation_dispatch(
            np.array([-.5, 0., 0.]), awards, fractions, battery, 1, export_first=True,
        )
        np.testing.assert_allclose(requested, delivered)
        np.testing.assert_allclose(soc, [1.5, 1.5, 2.5])

    def test_planning_uses_only_completed_activation_and_keeps_original_commitments(self):
        battery = Battery(6, 4, 4, 2, .8, .8)
        timeline = pd.date_range("2026-08-01T12:00:00Z", periods=4, freq="15min")
        commitment = ReserveCommitment(np.array([4., 0., 1., 0.]), np.zeros(4), 1, 2.)
        schedule = np.zeros(4)
        cases = [np.array([[.5, 0], [0, 0], [fraction, 0], [0, 0]]) for fraction in (0., 1.)]
        for fractions in cases:
            observer = ActivationObserver(commitment, fractions, np.zeros((4, 2)), True)
            earlier, _, _ = observer.planning_position(schedule, timeline, timeline[1], battery, 3, 2., "IDA3")
            np.testing.assert_array_equal(earlier, schedule)
            decision = timeline[1] + pd.Timedelta(seconds=1)
            position, future, feasible = observer.planning_position(schedule, timeline, decision, battery, 3, 2., "Continuous")
            np.testing.assert_allclose(position, [.5, 0, 0, 0])
            np.testing.assert_array_equal(future.up_mw, [0, 0, 1, 0])
            self.assertTrue(feasible)
            self.assertEqual(observer.records[-1]["observed_soc_mwh"], 1.375)
            self.assertLess(observer.records[-1]["soc_observed_at"], decision)
        np.testing.assert_array_equal(commitment.up_mw, [4, 0, 1, 0])
        np.testing.assert_array_equal(schedule, np.zeros(4))

    def test_full_clock_change_day_and_weighted_provider_rates(self):
        day = date(2026, 10, 25)
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        first = pd.DataFrame({"delivery_utc": timeline, "provider": "A", "up_mwh": 0, "down_mwh": 0,
                              "up_eur_mwh": 0, "down_eur_mwh": 0})
        first.loc[0, ["up_mwh", "up_eur_mwh", "down_mwh", "down_eur_mwh"]] = [1, 100, 2, -10]
        records = pd.concat([first, first.iloc[:1].assign(provider="B", up_mwh=3, up_eur_mwh=20, down_mwh=0)])
        capacity = pd.concat([pd.DataFrame({"delivery_utc": timeline, "direction": side, "public_award_mw": 20})
                              for side in ("up", "down")])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "providers.csv"
            records.to_csv(path, index=False)
            profiles, excluded, compressed = provider_profiles(path, capacity)
            fractions, prices = profiles[day.isoformat()]
            self.assertEqual(fractions.shape, (100, 2))
            np.testing.assert_allclose(fractions[0], [2 / 3, 1 / 3])
            np.testing.assert_allclose(prices[0], [40, -10])
            self.assertEqual(excluded, [])
            self.assertEqual(compressed, 1)

    def test_failed_profile_has_no_cash_claim(self):
        cases = pd.DataFrame({"date": ["2026-08-01"] * 2, "profile_date": ["2026-08-01", "2026-08-02"],
                              "fully_delivered": [True, False], "missed_mwh": [0., .2], "terminal_error_mwh": [0., -.3],
                              "margin_eur": [10., None]})
        result = activation_comparison(cases, 1)
        self.assertEqual(result["failed_cases"], 1)
        self.assertEqual(result["matched_profile_margin_eur"], 10)
        self.assertIsNone(result["worst_case_by_delivery_day_margin_eur"])

    def test_overnight_reserve_comparison_requires_both_activation_orders(self):
        dates = ["2026-08-01"] * 2 + ["2026-08-02"] * 2
        reset = pd.DataFrame({"date": dates, "profile_date": dates, "export_first": [True, False] * 2,
                              "fully_delivered": True, "reserve_margin_eur": [10., 15., 10., 20.]})
        carry = reset.assign(fully_delivered=[True, True, True, False], reserve_margin_eur=[16., 17., 40., 40.])
        pairs, report = compare(reset, carry)
        self.assertEqual(report["common_days"], 2)
        self.assertEqual(report["cash_comparison_days"], 1)
        self.assertEqual(report["carry_failed_cases"], 1)
        self.assertEqual(report["cash_ranges_eur"]["carry_delta_eur"], [2., 6.])
        self.assertEqual(int(pairs["eligible_for_cash_comparison"].sum()), 2)

    def test_awards_require_verified_prices_only_where_a_bid_was_submitted(self):
        timeline = pd.date_range("2026-11-02", periods=2, freq="15min", tz="UTC")
        booked = pd.DataFrame({"delivery_utc": timeline, "reserve_up_mw": [2., 0.], "reserve_down_mw": 0.})
        clears = pd.DataFrame({"delivery_utc": timeline[:1], "direction": "up", "matched": True,
                               "offer_mw": 2., "simulated_award_mw": 1.5, "simulated_capacity_eur": 15.})
        awards, cash = replayed_awards(clears, booked)
        np.testing.assert_allclose(awards, [[1.5, 0], [0, 0]])
        self.assertEqual(cash, 15)
        self.assertIsNone(replayed_awards(clears.assign(matched=False), booked))

    def test_system_profiles_skip_incomplete_history_and_keep_signed_rates(self):
        complete, incomplete = date(2026, 11, 2), date(2026, 11, 3)
        timeline = list(Market.DAY_AHEAD.periods(complete)) + list(Market.DAY_AHEAD.periods(incomplete))[1:]
        market = pd.DataFrame({"delivery_utc": timeline, "afrr_activation_up_mwh": 1., "afrr_activation_down_mwh": 0.,
                               "afrr_reserve_up_mw": 20., "afrr_reserve_down_mw": 0.,
                               "afrr_energy_up_price": -3., "afrr_energy_down_price": np.nan})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "market.csv"
            market.to_csv(path, index=False)
            profiles, excluded, compressed = system_profiles(path, complete, incomplete)
            fractions, rates = profiles[complete.isoformat()]
            np.testing.assert_allclose(fractions[0], [.2, 0])
            np.testing.assert_allclose(rates[0], [-3, 0])
            self.assertEqual(excluded, [incomplete.isoformat()])
            self.assertEqual(compressed, 0)
