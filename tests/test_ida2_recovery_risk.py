import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from experiments.ida2_buyback_guard import LATER, ROOT, portfolio_value
from experiments.ida2_recovery_risk import (
    cash_under_prices, earlier_prices, risk_adjusted_gain, selected_trim_with_recovery_guard, settlement_exposure,
)
from experiments.ida2_recovery_signal import CONTEXT


class Ida2RecoveryRiskTests(unittest.TestCase):
    def test_published_settlement_buffer_excludes_recent_and_future_outcomes(self):
        prior = pd.date_range("2026-03-01", "2026-03-27")
        library = pd.DataFrame(np.broadcast_to(np.arange(len(prior))[:, None], (len(prior), 16)), index=prior)
        day = pd.Timestamp("2026-03-25")
        blocks, weights, latest = earlier_prices(day, library, pd.DataFrame(columns=CONTEXT))
        self.assertEqual(latest, pd.Timestamp("2026-03-22"))
        self.assertEqual(blocks.shape, (22, 2, 8))
        self.assertEqual(blocks.max(), 21.)
        self.assertAlmostEqual(weights.sum(), 1.)

    def test_cash_prices_different_directions_with_negative_settlements_preserved(self):
        prior = np.array([3., 6.])
        changes = np.array([[0., -2.], [1., 0.]])
        release = np.array([[10., 50.], [-60., 55.]])
        purchase = np.array([[1., 80.], [2., -70.]])
        np.testing.assert_allclose(cash_under_prices(prior, changes, release, purchase), [[-157., 143.], [16., -54.]])

    def test_weighted_tail_uses_only_the_required_mass_of_a_mixed_path(self):
        gains = np.array([[3., -100.], [3., -100.]])
        weights = np.array([.95, .05])
        self.assertAlmostEqual(risk_adjusted_gain(gains, weights, 0.), -2.15)
        self.assertAlmostEqual(risk_adjusted_gain(gains, weights, 1.), -48.5)
        self.assertAlmostEqual(risk_adjusted_gain(gains, weights, .1), .9 * -2.15 + .1 * -48.5)

    def test_fixed_prices_match_existing_cash_and_recovery_with_buyback(self):
        index = pd.date_range("2026-03-11T21:00Z", periods=4, freq="15min")
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(import_eur_mwh=.5, export_eur_mwh=.75,
                                                                                 revenue_tax_fraction=.049))
        battery = Battery()
        stage = pd.DataFrame({"da_price": 50.}, index=index), None, (None, (30., 10.), None)
        q = np.tile([30., 30., 40., 50., 55., 60., 65., 70., 75.], (2, 1))
        future_volume = np.full((2, 2), 1000.)
        future = pd.DataFrame(index=index[1:3]), q, (future_volume, None, None)
        paths = {ROOT: AuctionScenarios(np.full((2, 4), 80.), np.full((2, 4, 2), 1000.)),
                 LATER: AuctionScenarios(np.array([[30., 85.], [90., 85.]]), np.broadcast_to(future_volume, (2, 2, 2)))}
        pool = AuctionScenarios(np.array([[35., 85.], [40., 85.]]), paths[LATER].opposing_volume_mw)
        proposed, limits = np.array([4., 0., 0., 0.]), np.array([65., np.nan, np.nan, np.nan])
        inputs = study, np.zeros(4), battery, 2, stage, future, paths, pool, proposed, limits
        cash, changes = settlement_exposure(*inputs, {})
        prior, _, _, recovery = portfolio_value(*inputs)
        value = cash_under_prices(cash, changes, np.full((1, 2), 40.), np.full((1, 2), 80.))
        np.testing.assert_allclose(value.ravel(), prior)
        self.assertAlmostEqual(np.abs(changes).sum(axis=1).mean(), recovery)

    def test_selected_trim_is_vetoed_if_foregone_charge_credits_make_downside_too_large(self):
        study = SimpleNamespace(settings={"risk_weight": .1})
        original = np.array([4.]), np.array([65.])
        trimmed = np.array([2.]), np.array([65.])
        initial_audit = {"choice": "trim", "forecast_gain_eur": 10., "reference_recovery_mwh": 1.,
                         "selected_recovery_mwh": .5, "changed_orders": "trim"}
        model = "experiments.ida2_recovery_risk"
        with patch(f"{model}.move_or_trim_order", return_value=(trimmed, initial_audit)), \
             patch(f"{model}.recovery_index", return_value=0), \
             patch(f"{model}.recovery_prices", return_value=(np.zeros((2, 1)), np.array([[100.], [-140.]]), np.array([.8, .2]))), \
             patch(f"{model}.settlement_exposure", side_effect=[(np.array([60.]), np.array([[-1.]])),
                                                               (np.array([45.]), np.array([[-.5]]))]):
            revised, audit = selected_trim_with_recovery_guard(study, None, None, None, None, None, None, None, None, *original)
        self.assertIs(revised[0], original[0])
        self.assertEqual(audit["choice"], "current")
        self.assertTrue(audit["rejected_trim"])
        self.assertNotIn("changed_orders", audit)
