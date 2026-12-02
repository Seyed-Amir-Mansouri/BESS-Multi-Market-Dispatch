import unittest

import pandas as pd

from experiments.ida2_neighbor_weight_review import learned_scale


class IDA2PrintCalibrationTests(unittest.TestCase):
    def test_scale_excludes_unpublished_results_and_separates_delivery_windows(self):
        older = pd.date_range("2026-02-01", periods=8)
        rows = pd.DataFrame({"day": older, "published": older.tz_localize("UTC"), "late": False,
                             "shift": 10., "error": 6.})
        future = rows.assign(day=older + pd.Timedelta(days=10), published=pd.Timestamp("2026-03-02", tz="UTC"), error=-100.)
        few = rows.iloc[:3].assign(late=True, error=15.)
        sample = pd.concat([rows, future, few], ignore_index=True)

        fit = learned_scale(sample, pd.Timestamp("2026-03-01"), pd.Timestamp("2026-02-28T21:00:00Z"))

        self.assertAlmostEqual(fit[False][0], .6)
        self.assertEqual(fit[False][1], 8)
        self.assertEqual(fit[True], (1., 3, None))


if __name__ == "__main__":
    unittest.main()
