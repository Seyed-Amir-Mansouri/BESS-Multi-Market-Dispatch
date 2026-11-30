import unittest

import pandas as pd

from bess_optimizer.day_ahead_adaptation import available_error_days
from bess_optimizer.day_ahead_forecast_replay import CALIBRATION_DAYS, TRAINING_DAYS, recent_quarters
from bess_optimizer.market import Market


class DayAheadForecastReplayTest(unittest.TestCase):
    def test_adaptation_needs_both_an_earlier_delivery_date_and_publication_before_the_gate(self):
        upcoming = pd.Timestamp("2026-05-12")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(upcoming.date()))
        days = pd.DatetimeIndex(["2026-03-27", "2026-05-08", "2026-05-09", "2026-05-10", "2026-05-12"])
        errors = pd.DataFrame({0: [1., 2., 3., 4., 5.]}, index=days)
        issued = pd.Series([gate - pd.Timedelta(days=46), gate, gate - pd.Timedelta(hours=2),
                            gate + pd.Timedelta(hours=2), gate - pd.Timedelta(minutes=1)], index=days)
        self.assertEqual(available_error_days(upcoming, errors, issued).to_list(), [pd.Timestamp("2026-05-09")])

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
