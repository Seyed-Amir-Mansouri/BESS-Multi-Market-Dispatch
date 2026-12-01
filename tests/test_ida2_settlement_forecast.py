import unittest

import numpy as np
import pandas as pd

from experiments.ida2_recovery_risk import RECOVERY_QUARTERS
from experiments.ida2_recovery_signal import CONTEXT, PUBLICATION_BUFFER_DAYS, SETTLEMENT
from experiments.ida2_settlement_forecast import CALIBRATED, POLICIES, UPDATED, WEATHER, forecasts, prices_for_gate
from experiments.ida2_weather_recovery import WEATHER_SIGNALS


class IDA2SettlementForecastTests(unittest.TestCase):
    def test_future_settlements_do_not_change_either_fit_or_error_paths(self):
        dates = pd.date_range("2025-11-01", periods=75)
        numbers = np.arange(len(dates))
        market = pd.DataFrame({name: np.sin(numbers / (i + 2.)) for i, name in enumerate(CONTEXT)}, index=dates)
        conditions = pd.DataFrame({"spread": numbers / 5.}, index=dates)
        weather = pd.DataFrame({name: np.cos(numbers / (i + 3.)) for i, name in enumerate(WEATHER_SIGNALS)}, index=dates)
        columns = pd.MultiIndex.from_product([SETTLEMENT, RECOVERY_QUARTERS], names=[None, "quarter"])
        library = pd.DataFrame(numbers[:, None] + np.arange(len(columns))[None, :], index=dates, columns=columns)
        day = dates[-1]
        valid, last, _, residual_count = forecasts(library, market, conditions, weather)[day]
        cutoff = day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)
        self.assertEqual(last, cutoff)
        self.assertGreater(residual_count, 14)
        library.loc[library.index > cutoff] = -500.
        changed, _, _, _ = forecasts(library, market, conditions, weather)[day]
        for policy in POLICIES:
            np.testing.assert_array_equal(valid[policy][0], changed[policy][0])
            np.testing.assert_array_equal(valid[policy][1], changed[policy][1])
        errors, weights = valid[CALIBRATED]
        np.testing.assert_allclose(weights @ errors, valid[WEATHER][0][0], atol=1e-10)
        afternoon = weather.loc[[day]].copy() + 2.0
        updated, _, _, _ = forecasts(library, market, conditions, weather, afternoon)[day]
        for policy in POLICIES:
            np.testing.assert_allclose(valid[policy][0], updated[policy][0], atol=1e-10)
        self.assertFalse(np.allclose(updated[WEATHER][0], updated[UPDATED][0]))

    def test_signed_prices_preserve_recovery_quarter_and_direction(self):
        spreads = np.arange(16)[None, :]
        row = {name: (spreads, np.ones(1)) for name in POLICIES}, pd.Timestamp("2026-03-01"), 50, 25
        up, down, _ = prices_for_gate(row, np.array([45., 80.]), np.array([94, 95]))[WEATHER]
        np.testing.assert_array_equal(up, [[51., 87.]])
        np.testing.assert_array_equal(down, [[59., 95.]])


if __name__ == "__main__":
    unittest.main()
