import unittest
from datetime import UTC, date, datetime

import pandas as pd

from bess_optimizer.market import Market
from bess_optimizer.weather import WEATHER_COLUMNS, snapshots, weather_features


class WeatherTest(unittest.TestCase):
    def test_madrid_cutoffs_choose_the_00_and_06_utc_runs_in_both_seasons(self):
        for day in (date(2026, 7, 12), date(2026, 11, 12)):
            runs = snapshots(day, 405)
            self.assertEqual(runs[Market.DAY_AHEAD], datetime(2026, day.month, 11, 0, tzinfo=UTC))
            self.assertEqual(runs[Market.IDA1], datetime(2026, day.month, 11, 6, tzinfo=UTC))
        self.assertEqual(snapshots(date(2026, 7, 12), 450)[Market.IDA1].hour, 0)

    def test_reject_weather_released_at_or_after_the_bid_cutoff(self):
        delivery = pd.to_datetime(["2026-11-11T23:15Z", "2026-11-11T23:30Z"], utc=True)
        frame = pd.DataFrame({"date": pd.Timestamp("2026-11-12"), "delivery_utc": delivery})
        archive = pd.DataFrame({"market": [Market.DAY_AHEAD], "delivery_hour_utc": delivery[:1].floor("h"),
                                "run_utc": [pd.Timestamp("2026-11-11T00:00Z")],
                                "eligible_utc": [pd.Timestamp("2026-11-11T06:45Z")],
                                "cutoff_utc": [pd.Timestamp("2026-11-11T10:00Z")],
                                **{column: [1.0] for column in WEATHER_COLUMNS}})
        self.assertEqual(weather_features(frame, archive, Market.DAY_AHEAD)[WEATHER_COLUMNS[0]].tolist(), [1, 1])
        archive["eligible_utc"] = archive["cutoff_utc"]
        with self.assertRaisesRegex(ValueError, "not available before"):
            weather_features(frame, archive, Market.DAY_AHEAD)
