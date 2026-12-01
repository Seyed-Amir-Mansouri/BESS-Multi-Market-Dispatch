import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery
from experiments.ida2_pair_execution import BASE, CALIBRATED, PAIRED, STOCK, calibrate, fill_statistics, guarded_scores, pair_locations


class IDA2PairExecutionTests(unittest.TestCase):
    def test_locations_track_each_old_and_new_side_and_preserve_remaining_orders(self):
        original = np.array([-.8, 0., 1.2, 0., .3])
        revised = np.array([0., -.4, 0., 1., .3])
        self.assertEqual(pair_locations(original, revised), ((0, 2), (1, 3)))
        revised[-1] = .2
        with self.assertRaisesRegex(ValueError, "exactly one buy and one sale"):
            pair_locations(original, revised)

    def test_joint_fill_and_charge_are_computed_from_the_same_scenarios(self):
        battery = Battery(charge_efficiency=.8, discharge_efficiency=.8)
        forecast = np.array([[0., -1., .5], [0., -1., 0.], [0., 0., .5], [0., 0., 0.]])
        result = fill_statistics(forecast, np.zeros(3), battery, (1, 2))
        self.assertEqual(result["both"], .25)
        self.assertEqual(result["independent_both"], .25)
        self.assertEqual(result["one_side"], .5)
        self.assertAlmostEqual(result["matched_mwh"], .625 / 4.)
        self.assertAlmostEqual(result["unmatched_mwh"], (.175 + .8 + .625) / 4.)

    def test_coupled_filter_requires_better_matched_charge_as_well_as_less_exposure(self):
        original = {"matched_mwh": .8, "unmatched_mwh": .5}
        less_trade = {"matched_mwh": .2, "unmatched_mwh": .1}
        self.assertEqual(guarded_scores(10., original, less_trade), {BASE: 10., STOCK: 10., PAIRED: 0.})
        more_risk = {"matched_mwh": 1., "unmatched_mwh": .6}
        self.assertEqual(guarded_scores(10., original, more_risk), {BASE: 10., STOCK: 0., PAIRED: 0.})

    def test_fill_calibration_cannot_use_unpublished_or_too_recent_outcomes(self):
        days = pd.date_range("2026-03-01", periods=24)
        frame = pd.DataFrame({"date": days, "gate_utc": days.tz_localize("UTC") - pd.Timedelta(hours=3),
                              "outcome_published_utc": days.tz_localize("UTC") - pd.Timedelta(hours=2), BASE: 10., PAIRED: 0.})
        fields = {"both": .3, "one_side": .5, "independent_both": .25, "matched_mwh": .4, "unmatched_mwh": .3,
                  "max_matched_mwh": 1., "max_unmatched_mwh": 1.1}
        for role, name in (("old", "left"), ("new", "right")):
            frame[f"{role}_forecast_pair_key"] = name
            for key, value in fields.items():
                frame[f"{role}_forecast_{key}"] = value
            frame[f"{role}_actual_matched_mwh"] = .2
            frame[f"{role}_actual_unmatched_mwh"] = .4
        frame.loc[0, "outcome_published_utc"] = frame["gate_utc"].iloc[-1] + pd.Timedelta(hours=1)
        result = calibrate(frame)
        latest = days[-1] - pd.Timedelta(days=3)
        self.assertEqual(result["latest_calibration_date"].iat[-1], latest)
        self.assertEqual(result["calibration_days"].iat[-1], 20)
        excluded = frame["date"].gt(latest) | frame["outcome_published_utc"].ge(frame["gate_utc"].iat[-1])
        frame.loc[excluded, "new_actual_unmatched_mwh"] = 1.
        self.assertEqual(calibrate(frame)[CALIBRATED].iat[-1], result[CALIBRATED].iat[-1])


if __name__ == "__main__":
    unittest.main()
