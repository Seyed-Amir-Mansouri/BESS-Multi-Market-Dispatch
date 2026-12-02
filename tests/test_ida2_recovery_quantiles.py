import unittest

import pandas as pd

from experiments.ida2_recovery_quantiles import MARKET, QUANTILE_COLUMNS, calibrate


class IDA2RecoveryQuantileTests(unittest.TestCase):
    def test_calibration_excludes_current_future_and_recent_unreleased_values(self):
        older = pd.date_range("2026-02-13", periods=14).strftime("%Y-%m-%d").tolist()
        raw = pd.DataFrame({"date": [*older, "2026-02-27", "2026-03-01", "2026-03-02"], "quarter": 95,
                            "side": "imbalance_down", "forecast": MARKET, "p10": -4., "p50": 0., "p90": 4.,
                            "spread_eur_mwh": [10.] * 14 + [-999., -999., 999.]})

        adjusted = calibrate(raw).query("date == '2026-03-01' and calibration_days > 0").iloc[0]

        self.assertEqual(adjusted["latest_calibration_label"], "2026-02-26")
        self.assertEqual(adjusted["calibration_days"], 14)
        self.assertEqual(adjusted[QUANTILE_COLUMNS].tolist(), [10., 10., 10.])


if __name__ == "__main__":
    unittest.main()
