import unittest
from datetime import date, timedelta

import numpy as np

from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, effective_price_profile
from bess_optimizer.afrr_public import delivery_periods
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.market import afrr_backup_deadline, afrr_capacity_times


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
