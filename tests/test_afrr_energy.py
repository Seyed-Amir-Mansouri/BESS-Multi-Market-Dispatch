import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, effective_price_profile, offer_updates, rolling_offer_profile
from bess_optimizer.afrr_public import delivery_periods
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import afrr_backup_deadline, afrr_capacity_times, afrr_energy_gate


class AFRREnergyTest(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 11, 6)
        self.timeline = delivery_periods(self.day)
        cutoff, award = afrr_capacity_times(self.day)
        self.times = {"award_received_at": award, "position_known_at": cutoff - timedelta(minutes=1),
                      "decision_at": afrr_backup_deadline(self.day) - timedelta(minutes=5)}
        self.battery = Battery(charge_efficiency=.8, discharge_efficiency=.8)
        self.costs = TradingCosts(import_eur_mwh=2, import_tax_eur_mwh=3, export_eur_mwh=4,
                                  wear_eur_mwh_discharged=5, high_power_wear_mw=1, high_power_wear_eur_mwh=10)
        self.awards = np.zeros((len(self.timeline), 2))
        self.awards[0] = 2.

    def plan(self, limits=EnergyPriceLimits(-1000., 1000.), **times):
        return backup_offers(self.day, self.timeline, np.zeros(len(self.timeline)), self.awards, self.battery, self.costs,
                             np.array([[80., 40.]]), limits, **{**self.times, **times})

    def test_backup_prices_cover_signed_inventory_costs_and_whole_awards(self):
        quotes, ledger = self.plan()
        np.testing.assert_allclose(quotes[0], [84.32, 34.04])
        self.assertTrue(np.isnan(quotes[1:]).all())
        self.assertEqual([(entry["mandatory_mw"], entry["offered_mw"]) for entry in ledger], [(2., 2.), (2., 2.)])
        limited, offers = self.plan(EnergyPriceLimits(-50., 50.))
        self.assertEqual(limited[0, 0], 50.)
        self.assertTrue(offers[0]["price_was_clipped"])

    def test_offer_rejects_late_or_unconfirmed_inputs_and_fractional_volume(self):
        with self.assertRaisesRegex(ValueError, "precede the backup deadline"):
            self.plan(decision_at=afrr_backup_deadline(self.day))
        with self.assertRaisesRegex(ValueError, "follow the known award"):
            self.plan(position_known_at=self.times["decision_at"])
        self.awards[0, 0] = 1.5
        with self.assertRaisesRegex(ValueError, "whole-MW"):
            self.plan()

    def test_price_proxy_uses_opposite_thresholds_and_preserves_partial_activation(self):
        fractions = np.array([[.2, .5], [.4, .4], [0., .75]])
        prices = np.array([[90., 35.], [-12., -20.], [0., 35.]])
        quote = np.array([[84.32, 34.04], [-10., -10.], [np.nan, 35.]])
        accepted, settlement = effective_price_profile((fractions, prices), quote)
        np.testing.assert_allclose(accepted, [[.2, 0.], [0., .4], [0., .75]])
        np.testing.assert_array_equal(settlement, prices)

    def empty_settlement(self):
        frame = pd.DataFrame({"scheduled_mwh": np.zeros(len(self.timeline))})
        for market in ("ida2", "ida3"):
            frame[f"{market}_bid_mw"] = 0.
            frame[f"{market}_filled_mwh"] = 0.
            frame[f"{market}_position_known_at"] = pd.Series(pd.NaT, index=frame.index, dtype="datetime64[ns, UTC]")
        return frame

    def test_rolling_update_uses_continuous_fill_only_after_its_window_expires(self):
        active = self.awards.copy()
        active[4] = [2., 0.]
        settled = self.empty_settlement()
        settled.loc[4, "scheduled_mwh"] = 1.
        first_gate = afrr_energy_gate(self.timeline[0]) - pd.Timedelta(minutes=1)
        order = {"delivery_utc": self.timeline[4], "decision_utc": first_gate - pd.Timedelta(minutes=5),
                 "expiry_utc": first_gate + pd.Timedelta(minutes=5), "filled_mwh": 1.}
        known = self.times["position_known_at"]
        initial = np.zeros(len(self.timeline))
        first, second = offer_updates(self.day, self.timeline, initial, settled, [order], active, known)
        self.assertEqual(first.schedule[4], 0.)
        self.assertEqual(second.schedule[4], 1.)
        self.assertEqual(second.last_confirmation, order["expiry_utc"])

    def test_unconfirmed_auction_keeps_backup_quote_at_the_exact_update_time(self):
        settled = self.empty_settlement()
        now = afrr_energy_gate(self.timeline[0]) - pd.Timedelta(minutes=1)
        settled.loc[0, ["scheduled_mwh", "ida2_bid_mw", "ida2_filled_mwh"]] = [1., 4., 1.]
        settled.loc[0, "ida2_position_known_at"] = now
        backup, _ = self.plan()
        update, = offer_updates(self.day, self.timeline, np.zeros(len(self.timeline)), settled, [], self.awards,
                                self.times["position_known_at"])
        self.assertIsNone(update.schedule)
        _, ledger = rolling_offer_profile([update], self.timeline, (np.zeros_like(self.awards), np.zeros_like(self.awards)),
                                          backup, self.awards, self.battery, self.costs, np.array([[80., 40.]]),
                                          EnergyPriceLimits(-1000., 1000.), export_first=True)
        self.assertTrue(ledger[0]["used_backup"])
        self.assertEqual(ledger[0]["limit_eur_mwh"], backup[0, 0])

    def test_initial_fill_cannot_change_energy_offer_without_confirmation(self):
        position = np.zeros(len(self.timeline))
        position[0] = 1.
        settled = self.empty_settlement().assign(scheduled_mwh=position)
        decision = pd.Timestamp(afrr_energy_gate(self.timeline[0])) - pd.Timedelta(minutes=1)
        for issue in (pd.NaT, decision, decision + pd.Timedelta(minutes=1)):
            update, = offer_updates(self.day, self.timeline, position, settled, [], self.awards, issue)
            self.assertIsNone(update.schedule)
        update, = offer_updates(self.day, self.timeline, position, settled, [], self.awards, decision - pd.Timedelta(minutes=1))
        np.testing.assert_array_equal(update.schedule, position)

    def test_rolling_offer_only_uses_prior_accepted_calls_for_battery_charge(self):
        self.awards[4] = [0., 2.]
        backup, _ = self.plan()
        updates = offer_updates(self.day, self.timeline, np.zeros(len(self.timeline)), self.empty_settlement(), [], self.awards,
                                self.times["position_known_at"])
        fractions, prices = np.zeros_like(self.awards), np.zeros_like(self.awards)
        fractions[0, 0] = fractions[4, 1] = 1.
        prices[0, 0], prices[4, 1] = 90., 36.

        def replay():
            return rolling_offer_profile(updates, self.timeline, (fractions, prices), backup, self.awards, self.battery, self.costs,
                                         np.array([[80., 40.]]), EnergyPriceLimits(-1000., 1000.), export_first=True)

        (requested, _), ledger = replay()
        self.assertEqual(ledger[-1]["limit_eur_mwh"], 40.)
        self.assertAlmostEqual(ledger[-1]["observed_soc_mwh"], 19.375)
        self.assertLess(ledger[-1]["soc_observed_utc"], ledger[-1]["decision_utc"])
        self.assertEqual(requested[4, 1], 1.)
        prices[4, 1] = 1000.
        self.assertEqual(replay()[1][-1]["limit_eur_mwh"], 40.)
        fractions[0, 0] = 0.
        self.assertEqual(replay()[1][-1]["limit_eur_mwh"], backup[4, 1])
