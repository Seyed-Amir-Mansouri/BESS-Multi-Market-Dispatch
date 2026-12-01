import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from experiments.ida2_fill_balance import reference_fill_diagnostics, select_order


class Ida2FillBalanceTests(unittest.TestCase):
    def test_inventory_diagnostic_uses_the_physical_effect_of_the_cleared_leg(self):
        examples = pd.DataFrame({
            "date": ["2026-03-01"] * 2,
            "pre_gate_position_mwh": [-2., 2.],
            "current_bid_mw": [4., -4.],
            "actual_fill_mwh": [1., 0.],
            "pre_gate_closing_soc_mwh": [20., 20.],
            "overnight_target_mwh": [20., 20.],
        })
        row = reference_fill_diagnostics(examples, Battery()).iloc[0]
        self.assertTrue(row["both_offered"])
        self.assertEqual(row["sides_filled"], 1)
        self.assertAlmostEqual(row["full_fill_error_mwh"], 1. / .95 - .95)
        self.assertAlmostEqual(row["actual_error_mwh"], -.95)

    def test_joint_fill_score_can_skip_or_choose_a_viable_replacement_at_the_same_quotes(self):
        timeline = pd.date_range("2026-03-01", periods=96, freq="15min", tz="UTC")
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), solver=("test", None))
        battery = Battery()
        estimates = np.full((96, 9), 50.)
        depth = np.zeros((96, 2))
        depth[[0, 2], 0] = 1000.
        depth[1, 1] = 1000.
        stage = pd.DataFrame({"da_price": 100.}, index=timeline), estimates, (depth, (20., 20.), None)
        prices = np.full((4, 96), 70.)
        prices[:, 1] = 60.
        prices[:, 2] = 10.
        scenarios = AuctionScenarios(prices, np.broadcast_to(depth, (4, *depth.shape)))
        position = np.zeros(96)
        offered = np.zeros(96)
        offered[:2] = [-4., 4.]
        limits = np.full(96, np.nan)
        limits[:2] = [55., 45.]

        (trimmed, _), trim = select_order(study, timeline, position, battery, stage, scenarios, offered, limits, False)
        self.assertEqual(trim["action"], "skip")
        self.assertFalse(trimmed.any())
        (moved, quotes), audit = select_order(study, timeline, position, battery, stage, scenarios, offered, limits, True)
        self.assertEqual(audit["action"], "move")
        np.testing.assert_array_equal(moved[:3], [0., 4., -4.])
        np.testing.assert_array_equal(quotes[1:3], [45., 55.])
        self.assertTrue(np.isnan(quotes[0]))
        self.assertLess(audit["expected_error_mwh"], audit["original_expected_error_mwh"])

    def test_fill_alignment_changes_the_decision_even_with_identical_marginal_prices(self):
        timeline = pd.date_range("2026-03-01", periods=96, freq="15min", tz="UTC")
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), solver=("test", None))
        estimates = np.full((96, 9), 50.)
        depth = np.full((96, 2), 1000.)
        stage = pd.DataFrame({"da_price": 50.}, index=timeline), estimates, (depth, (100., 100.), None)
        offered = np.zeros(96)
        offered[:2] = [-4., 4.]
        limits = np.full(96, np.nan)
        limits[:2] = [55., 45.]
        prices = np.full((2, 96), 50.)
        prices[:, :2] = [[25., 80.], [70., 30.]]
        volumes = np.broadcast_to(depth, (2, *depth.shape))
        linked = AuctionScenarios(prices, volumes)
        unpaired_prices = prices.copy()
        unpaired_prices[:, 1] = prices[::-1, 1]
        unpaired = AuctionScenarios(unpaired_prices, volumes)

        for scenarios, action in ((linked, "current"), (unpaired, "skip")):
            _, audit = select_order(study, timeline, np.zeros(96), Battery(), stage, scenarios, offered, limits, False)
            self.assertEqual(audit["action"], action)
