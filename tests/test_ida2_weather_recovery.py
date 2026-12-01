import unittest

import numpy as np
import pandas as pd

from experiments.ida2_recovery_risk import RECOVERY_QUARTERS
from experiments.ida2_recovery_signal import CONTEXT, PUBLICATION_BUFFER_DAYS, SETTLEMENT
from experiments.ida2_weather_recovery import AFTERNOON, AUCTION, MORNING, WEATHER_SIGNALS, analog_ensembles


class IDA2WeatherRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.dates = pd.date_range("2026-03-01", periods=35)
        self.day = self.dates[-4]
        self.context = pd.DataFrame(0., index=self.dates, columns=CONTEXT)
        columns = pd.MultiIndex.from_product([SETTLEMENT, RECOVERY_QUARTERS])
        self.history = pd.DataFrame(np.arange(len(self.dates) * len(columns)).reshape(len(self.dates), -1),
                                    index=self.dates, columns=columns)
        self.morning = pd.DataFrame(np.repeat((np.arange(len(self.dates)) / 3.)[:, None], len(WEATHER_SIGNALS), axis=1),
                                    index=self.dates, columns=WEATHER_SIGNALS)

    def test_weather_changes_weights_on_identical_eligible_settlement_days(self):
        afternoon = self.morning.loc[[self.day]] + 4.
        forecast, eligible = analog_ensembles(self.day, self.history, self.context, {MORNING: self.morning, AFTERNOON: afternoon})
        self.assertEqual(eligible[-1], self.day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS))
        for blocks, weights, last in forecast.values():
            np.testing.assert_array_equal(blocks.reshape(len(eligible), -1), self.history.loc[eligible].to_numpy())
            self.assertAlmostEqual(weights.sum(), 1.)
            self.assertEqual(last, eligible[-1])
        self.assertFalse(np.allclose(forecast[AUCTION][1], forecast[MORNING][1]))
        self.assertFalse(np.allclose(forecast[MORNING][1], forecast[AFTERNOON][1]))

    def test_missing_afternoon_uses_morning_and_missing_morning_keeps_reference(self):
        forecasts, _ = analog_ensembles(self.day, self.history, self.context,
                                       {MORNING: self.morning, AFTERNOON: self.morning.iloc[0:0]})
        np.testing.assert_array_equal(forecasts[AFTERNOON][1], forecasts[MORNING][1])
        forecasts, _ = analog_ensembles(self.day, self.history, self.context,
                                       {MORNING: self.morning.drop(self.day), AFTERNOON: self.morning.loc[[self.day]]})
        self.assertEqual(forecasts, {})


if __name__ == "__main__":
    unittest.main()
