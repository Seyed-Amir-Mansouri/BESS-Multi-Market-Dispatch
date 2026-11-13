import unittest

import numpy as np
import pandas as pd

from bess_optimizer.forecast import Forecast, QUANTILES


class ConstantModel:
    def predict(self, frame, *, num_threads):
        return np.full(len(frame), 10.0)


class ForecastTest(unittest.TestCase):
    def test_rolling_calibration_cannot_see_current_or_future_outcomes(self):
        calibration = pd.DataFrame({
            "date": pd.date_range("2026-07-22", periods=10).repeat(96),
            "price_anchor": 0.0, "price_eur_mwh": 15.0,
        })
        test = pd.DataFrame({
            "date": pd.date_range("2026-08-01", periods=2).repeat(96),
            "price_anchor": 0.0, "price_eur_mwh": 50.0,
        })
        forecast = Forecast([ConstantModel()] * len(QUANTILES), [], np.zeros(len(QUANTILES)),
                            np.empty((0, 96)), rolling=True)
        original = forecast.predict(test, calibration)
        test.loc[:95, "price_eur_mwh"] = 100.0
        revised = forecast.predict(test, calibration)
        np.testing.assert_array_equal(original[:96], revised[:96])
        self.assertGreater(revised[96, -1], original[96, -1])
