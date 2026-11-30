import unittest

import pandas as pd

from bess_optimizer.day_ahead_forecast_replay import CALIBRATION_DAYS, TRAINING_DAYS, recent_quarters
from bess_optimizer.market import Market


class DayAheadForecastReplayTest(unittest.TestCase):
    def test_refit_excludes_hourly_days_and_outcomes_at_the_decision_cutoffs(self):
        first = pd.Timestamp("2026-05-01")
        calibration_start = first - pd.Timedelta(days=CALIBRATION_DAYS)
        dates = pd.date_range(first - pd.Timedelta(days=TRAINING_DAYS + 3), first)
        history = pd.DataFrame({"date": dates, "duration_minutes": 15,
                                "known_at": dates.tz_localize("UTC") - pd.Timedelta(hours=6)})
        old_hourly = pd.Timestamp("2026-01-01")
        late_training = pd.Timestamp("2026-03-20")
        late_calibration = pd.Timestamp("2026-04-16")
        history.loc[history.date.eq(old_hourly), "duration_minutes"] = 60
        history.loc[history.date.eq(late_training), "known_at"] = pd.Timestamp(Market.DAY_AHEAD.auction_gate(calibration_start.date()))
        history.loc[history.date.eq(late_calibration), "known_at"] = pd.Timestamp(Market.DAY_AHEAD.auction_gate(first.date()))
        train, calibration, audit = recent_quarters(history, first)
        self.assertEqual(train.date.min(), first - pd.Timedelta(days=TRAINING_DAYS))
        self.assertNotIn(old_hourly, train.date.to_list())
        self.assertNotIn(late_training, train.date.to_list())
        self.assertNotIn(late_calibration, calibration.date.to_list())
        self.assertNotIn(first, calibration.date.to_list())
        self.assertGreater(audit["calibration_days"], 10)


if __name__ == "__main__":
    unittest.main()
