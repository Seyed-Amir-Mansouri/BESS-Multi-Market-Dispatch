import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.auction_timing_peak_calibration import QUARTERS, corrected_paths


class AuctionTimingPeakCalibrationTests(unittest.TestCase):
    def test_only_earlier_price_publications_can_change_the_forecast(self):
        day = pd.Timestamp("2026-03-20")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        curve = 70. * np.sin(2. * np.pi * QUARTERS / 96.)
        paths = np.stack((curve - 3., curve + 3.))
        observations = [
            {"date": day - pd.Timedelta(days=elapsed), "issued": gate - pd.Timedelta(days=elapsed - 1),
             "curve": curve, "error": .4 * curve}
            for elapsed in range(2, 20)
        ]
        result, audit = corrected_paths(day, QUARTERS, paths, observations)
        late = {"date": day - pd.Timedelta(days=1), "issued": gate, "curve": curve, "error": -1000. * curve}
        with_late, late_audit = corrected_paths(day, QUARTERS, paths, [*observations, late])
        self.assertEqual(audit, late_audit)
        self.assertEqual(audit["previous_dates"], len(observations))
        np.testing.assert_array_equal(result, with_late)
        self.assertFalse(np.allclose(result, paths))
        np.testing.assert_allclose(result[1] - result[0], paths[1] - paths[0])
