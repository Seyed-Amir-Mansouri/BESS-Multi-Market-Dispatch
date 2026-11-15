import unittest

import pandas as pd

from bess_optimizer.auction_history import intraday_fit_history
from bess_optimizer.forecast import verified_day_ahead_lags
from bess_optimizer.market import Market


class AuctionHistoryTest(unittest.TestCase):
    def test_fitting_cuts_off_each_partition_at_its_first_possible_decision(self):
        frame = pd.DataFrame([
            ("2026-05-30", "2026-05-29T22:20:00+02:00", True, "cleared"),
            ("2026-05-30", "2026-05-29T21:59:00+02:00", True, "cleared"),
            ("2026-05-31", "2026-05-31T15:00:00+02:00", True, "cleared"),
            ("2026-05-31", "2026-05-30T22:20:00", True, "cleared"),
            ("2026-07-31", "2026-07-30T22:19:00+02:00", True, "cleared"),
            ("2026-07-31", "2026-08-01T12:00:00+02:00", True, "cleared"),
            ("2026-08-01", "2026-07-31T22:18:00+02:00", True, "cleared"),
            ("2026-07-31", "2026-07-30T22:19:00+02:00", False, "cleared"),
            ("2026-07-31", "2026-07-30T22:19:00+02:00", True, "cancelled"),
        ], columns=["date", "ida_issued_at", "da_known", "ida_status"])
        frame["date"] = pd.to_datetime(frame["date"])
        train, calibration, audit = intraday_fit_history(frame, Market.IDA2, Market.IDA1, "2026-05-31", "2026-07-31")
        self.assertEqual(train.index.tolist(), [0])
        self.assertEqual(calibration.index.tolist(), [4])
        self.assertEqual(audit["training"]["cutoff_utc"], "2026-05-31T13:00:00+00:00")
        self.assertEqual(audit["training"]["before_auction_gate_periods"], 1)
        self.assertEqual(audit["training"]["at_or_after_fit_cutoff_periods"], 1)
        self.assertEqual(audit["training"]["missing_issue_time_periods"], 1)
        self.assertEqual(audit["calibration"]["at_or_after_fit_cutoff_periods"], 1)

    def test_day_ahead_lags_only_use_prices_available_at_each_intraday_gate(self):
        frame = pd.DataFrame([
            ("2026-11-01", "2026-10-31T11:00:00+01:00", 888., "cleared", 1),
            ("2026-11-02", "2026-11-02T19:00:00+01:00", 777., "cleared", 1),
            ("2026-11-03", "2026-11-02T12:45:00+01:00", 10., "cleared", 1),
        ], columns=["date", "volume_report_issued_at", "price_eur_mwh", "status", "quarter"], index=[6, 17, 93])
        frame["date"] = pd.to_datetime(frame["date"])
        first = verified_day_ahead_lags(frame, Market.IDA1)
        second = verified_day_ahead_lags(frame, Market.IDA2)
        self.assertTrue(pd.isna(first["lag_1d"][-1]))
        self.assertTrue(pd.isna(first["previous_daily_mean"][-1]))
        self.assertEqual(second["lag_1d"][-1], 777.)
        self.assertEqual(second["previous_daily_mean"][-1], 777.)
        self.assertTrue(pd.isna(second["lag_2d"][-1]))
