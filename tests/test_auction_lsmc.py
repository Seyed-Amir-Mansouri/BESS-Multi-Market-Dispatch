import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import (
    CONDITIONAL_PATHS, POOL_PATHS, TRAIN_PATHS, next_information, robust_portfolio, shadow_price, value_basis, windows,
)
from bess_optimizer.dispatch import Battery
from bess_optimizer.ida1 import AuctionScenarios
from bess_optimizer.market import Market


class AuctionContinuationTest(unittest.TestCase):
    def test_quote_for_simulated_next_gate_never_reads_that_paths_next_outcome(self):
        timeline = pd.date_range("2026-08-01 10:00", periods=6, freq="15min", tz="UTC")
        root = pd.DataFrame({"da_price": 50.}, index=timeline)
        future = pd.DataFrame({"da_price": 50., "ida_price": -999.}, index=timeline)
        stage = np.full((6, 9), 55.), (np.full((6, 2), 100.), [5., 7.], None)
        phases = np.arange(TRAIN_PATHS + POOL_PATHS, dtype=float)[:, None] + np.ones((1, 6))
        volume = np.repeat(phases[:, :, None], 2, axis=2) + 100.
        paths = {Market.IDA2: AuctionScenarios(phases, volume), Market.IDA3: AuctionScenarios(phases + 90., volume)}
        forecast = {Market.IDA2: (root, *stage), Market.IDA3: (future, *stage)}
        conditioned, inner = next_information(Market.IDA2, Market.IDA3, 0, paths, forecast)
        alternative = paths[Market.IDA3].prices.copy()
        alternative[:TRAIN_PATHS] = 999.
        paths[Market.IDA3] = AuctionScenarios(alternative, volume)
        other, new_inner = next_information(Market.IDA2, Market.IDA3, 0, paths, forecast)
        np.testing.assert_array_equal(inner, new_inner)
        self.assertGreaterEqual(inner.min(), TRAIN_PATHS)
        self.assertEqual(len(inner), CONDITIONAL_PATHS)
        np.testing.assert_allclose(conditioned[2][2].prices, other[2][2].prices)
        np.testing.assert_allclose(conditioned[0]["ida2_known_spread"], phases[0] - 50.)
        self.assertNotIn("ida_price", conditioned[0])

    def test_shadow_price_uses_only_the_marginal_change_in_battery_commitments(self):
        timeline = pd.date_range("2026-08-02 00:00", periods=96, freq="15min", tz="Europe/Madrid")
        position = np.zeros(96)
        battery = Battery()
        indicators = windows(timeline)
        signals = np.zeros(9)
        coefficients = np.zeros(value_basis(position, indicators, battery, signals).shape[1])
        coefficients[2] = battery.usable_mwh * 3.
        actual = shadow_price(coefficients, position, indicators, battery, signals)
        np.testing.assert_allclose(actual, indicators[:, 2] * 3.)
        self.assertTrue(robust_portfolio(position, np.full(96, .05), battery, 93))
        self.assertFalse(robust_portfolio(position, np.full(96, 1.5), battery, 93))
