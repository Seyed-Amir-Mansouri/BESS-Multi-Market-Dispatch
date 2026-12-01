import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery
from experiments.ida2_observed_continuation import FEATURES, fit_before, state_basis


class Ida2ObservedContinuationTests(unittest.TestCase):
    def test_gate_model_cannot_learn_unreleased_or_recent_settlement_outcomes(self):
        days = pd.date_range("2026-03-01", periods=30)
        date = pd.Timestamp("2026-04-01")
        n = len(days)
        samples = pd.DataFrame(np.random.default_rng(42).normal(size=(n, len(FEATURES))), columns=FEATURES)
        samples["date"] = days
        samples["target_eur"] = 4. * samples["shortage"]
        samples["latest_auction_issue_utc"] = days.tz_localize("UTC")
        delayed = samples["date"].eq(pd.Timestamp("2026-03-17"))
        samples.loc[delayed, "latest_auction_issue_utc"] = pd.Timestamp("2026-04-01T22:00Z")

        model, audit = fit_before(samples, date)
        samples.loc[delayed | samples["date"].ge("2026-03-28"), "target_eur"] = 100000.
        revised, _ = fit_before(samples, date)
        np.testing.assert_array_equal(model, revised)
        self.assertEqual(audit["latest_delivery_date"], "2026-03-27")
        self.assertEqual(audit["days"], 26)

    def test_charge_shortage_values_only_the_liquidity_that_can_help_buy_energy(self):
        battery = Battery()
        positions = np.array([[0., 0., 1., 0.], [-1., 0., 0., 0.]])
        forecast = np.array([2, 3]), np.array([[1.5, 0.], [0., 2.]]), np.array([[0., 1.], [1., 1.]])
        result = pd.DataFrame(state_basis(positions, battery, forecast), columns=FEATURES)
        self.assertAlmostEqual(result.at[0, "shortage"], 1. / battery.discharge_efficiency)
        self.assertAlmostEqual(result.at[0, "shortage_price_relief"], 0.)
        self.assertAlmostEqual(result.at[1, "excess"], battery.charge_efficiency)
        self.assertAlmostEqual(result.at[1, "excess_price_relief"], 2. * battery.charge_efficiency)
