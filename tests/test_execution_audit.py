import unittest
from datetime import date

import pandas as pd

from bess_optimizer.reconcile_execution import (
    CONTINUOUS_KEYS, KEYS, MATCHED, VALUES, day_ahead_positions, reconcile, reconcile_day_ahead,
)


class ExecutionAuditTest(unittest.TestCase):
    def test_day_ahead_uses_the_pre_intraday_schedule_and_reports_missing_intervals(self):
        dispatch = pd.DataFrame([
            ("2026-11-12T00:00Z", "Day-ahead only", 1., 60.),
            ("2026-11-12T00:15Z", "Day-ahead only", -1., -70.),
            ("2026-11-12T00:30Z", "Day-ahead only", 0., 0.),
            ("2026-11-12T00:00Z", "Day-ahead + IDA1", 2., 60.),
        ], columns=["delivery_utc", "stage", "scheduled_mwh", "da_trade_eur"]).assign(strategy="Current forecast")
        actual = pd.DataFrame([
            ("2026-11-12T01:00+01:00", .5, 30.),
            ("2026-11-12T00:15Z", -.5, -40.),
            ("2026-11-12T00:45Z", 0., 0.),
        ], columns=["delivery_utc", "settled_mwh", "trade_eur"])

        rows, summary = reconcile_day_ahead(day_ahead_positions(dispatch, "Current forecast"), actual)
        self.assertEqual(summary["matched_intervals"], 2)
        self.assertEqual(summary["interval_counts"]["Missing operator interval"], 1)
        self.assertEqual(summary["interval_counts"]["Operator interval only"], 1)
        self.assertEqual(summary["matched_results"]["settled_mwh"]["difference"], 0.)
        self.assertEqual(summary["matched_results"]["settled_mwh"]["total_absolute_error"], 1.)
        self.assertEqual(summary["matched_results"]["trade_eur"]["total_absolute_error"], 60.)
        self.assertEqual(rows["settled_mwh_modeled"].iat[0], 1.)

    def test_day_ahead_fill_statistics_include_rejections_and_exclude_incomplete_days_from_daily_tail(self):
        timeline = pd.date_range("2026-10-25", "2026-10-26", tz="Europe/Madrid", freq="15min")
        actual = pd.DataFrame({"delivery_utc": timeline.map(pd.Timestamp.isoformat), "submitted_mwh": 0.,
                               "settled_mwh": 0., "trade_eur": 0.})
        actual.loc[[0, 1, 2, len(actual) - 1], "submitted_mwh"] = [-4., -2., 2., 2.]
        actual.loc[[0, 1, 2], "settled_mwh"] = [-2., -2., 1.5]
        modeled = actual.drop(columns="submitted_mwh").iloc[:-1]

        rows, summary = reconcile_day_ahead(modeled, actual)
        fills = summary["operator_fills"]
        self.assertEqual(fills["complete_days_with_orders"], 1)
        self.assertEqual(fills["minimum_daily_fill_fraction_p05"], .5)
        self.assertEqual(fills["sell"]["minimum_fraction"], 0.)
        self.assertEqual(fills["sell"]["zero_fill_intervals"], 1)
        self.assertAlmostEqual(fills["buy"]["volume_weighted_fraction"], 2. / 3.)
        self.assertTrue(pd.isna(rows["operator_fill_fraction"].iat[3]))

        for invalid in (3., -5.):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "fill exceeds.*wrong sign"):
                actual.loc[0, "settled_mwh"] = invalid
                reconcile_day_ahead(modeled, actual)

    def test_fill_and_cash_errors_use_only_identical_submitted_orders(self):
        modeled = pd.DataFrame([
            ("IDA1", "2026-11-12T00:00Z", -4., 50., -1., -45., .1),
            ("IDA2", "2026-11-12T00:15Z", 4., 50., .9, 45., .09),
        ], columns=KEYS + VALUES)
        actual = pd.DataFrame([
            ("IDA1", "2026-11-12T01:00+01:00", -4., 50., -.5, -22.5, .2),
            ("IDA2", "2026-11-12T00:15Z", 4., 51., 0., 0., 0.),
        ], columns=KEYS + VALUES)
        rows, summary = reconcile(modeled, actual)
        result = summary["matched_results"]
        self.assertEqual(summary["matched_orders"], 1)
        self.assertEqual(summary["order_counts"]["Different submitted order"], 1)
        self.assertEqual(result["absolute_fill_error_mwh"], .5)
        self.assertAlmostEqual(result["actual_net_trade_eur"], -22.7)
        self.assertEqual(rows.loc[rows["comparison"].eq(MATCHED), "filled_mwh_actual"].iat[0], -.5)

    def test_reject_fill_above_the_quarter_hour_order_size(self):
        invalid = pd.DataFrame([("IDA3", "2026-11-12T17:00Z", 4., 50., 1.1, 55., 0.)], columns=KEYS + VALUES)
        with self.assertRaisesRegex(ValueError, "fill exceeds its submitted size"):
            reconcile(invalid.iloc[:0], invalid)

    def test_continuous_orders_match_individual_decisions_for_the_same_contract(self):
        modeled = pd.DataFrame([
            ("2026-08-03T19:00Z", "2026-08-03T16:30Z", "2026-08-03T17:00Z", -4., 50., -1., -50., .10),
            ("2026-08-03T19:00Z", "2026-08-03T17:00Z", "2026-08-03T17:30Z", -4., 50., -.5, -25., .05),
        ], columns=CONTINUOUS_KEYS + ["expiry_utc", *VALUES])
        actual = modeled.copy()
        actual.loc[0, ["decision_utc", "expiry_utc", "filled_mwh", "trade_eur", "fee_eur"]] = [
            "2026-08-03T18:30+02:00", "2026-08-03T19:00+02:00", 0., 0., 0.,
        ]
        actual.loc[1, "expiry_utc"] = "2026-08-03T17:15Z"
        rows, summary = reconcile(modeled, actual, continuous=True)
        self.assertEqual(rows["comparison"].tolist(), [MATCHED, "Different submitted order"])
        self.assertEqual(summary["matched_results"]["absolute_fill_error_mwh"], 1.)
        self.assertAlmostEqual(rows["net_trade_difference_eur"].iat[0], 50.1)
        self.assertFalse(summary["operator_fill_timing"]["timestamps_supplied"])

    def test_continuous_fill_times_must_fit_the_actual_order_window(self):
        modeled = pd.DataFrame([
            ("2026-08-03T19:00Z", "2026-08-03T16:30Z", "2026-08-03T17:00Z", -4., 50., -1., -50., .10),
            ("2026-08-03T19:15Z", "2026-08-03T16:30Z", "2026-08-03T17:00Z", -4., 50., 0., 0., 0.),
        ], columns=CONTINUOUS_KEYS + ["expiry_utc", *VALUES])
        with self.assertRaisesRegex(ValueError, "Provide both first_fill_utc and last_fill_utc"):
            reconcile(modeled, modeled, continuous=True, require_fill_times=True)

        actual = modeled.assign(first_fill_utc=["2026-08-03T18:31+02:00", None], last_fill_utc=["2026-08-03T16:59Z", None])
        rows, summary = reconcile(modeled, actual, continuous=True, require_fill_times=True)
        self.assertEqual(summary["operator_fill_timing"], {"timestamps_supplied": True, "filled_orders": 1,
                                                           "orders_with_checked_timestamps": 1})
        self.assertEqual(rows["last_fill_utc"].iat[0], pd.Timestamp("2026-08-03T16:59Z"))
        for column, value in (("first_fill_utc", "2026-08-03T16:29Z"), ("first_fill_utc", "2026-08-03T16:59:01Z"),
                              ("last_fill_utc", "2026-08-03T17:00Z")):
            with self.subTest(column=column, value=value), self.assertRaisesRegex(ValueError, "fills must be ordered"):
                reconcile(modeled, actual.assign(**{column: [value, None]}), continuous=True)
        with self.assertRaisesRegex(ValueError, "must include UTC or an explicit offset"):
            reconcile(modeled, actual.assign(last_fill_utc=[None, None]), continuous=True)
        with self.assertRaisesRegex(ValueError, "zero fills must leave fill timestamps blank"):
            reconcile(modeled, actual.assign(last_fill_utc=["2026-08-03T16:59Z"] * 2), continuous=True)

    def test_day_ahead_strict_period_detects_missing_quarters_even_when_both_sides_omit_them(self):
        day = date(2026, 10, 25)
        timeline = pd.date_range("2026-10-25", "2026-10-26", tz="Europe/Madrid", freq="15min", inclusive="left")
        complete = pd.DataFrame({"delivery_utc": timeline.map(pd.Timestamp.isoformat), "settled_mwh": 0., "trade_eur": 0.})
        _, summary = reconcile_day_ahead(complete, complete.sample(frac=1, random_state=12), required_period=(day, day))
        self.assertEqual(summary["matched_intervals"], 100)
        self.assertEqual(summary["verified_delivery_period"]["last_delivery_date"], "2026-10-25")
        with self.assertRaisesRegex(ValueError, "Operator day-ahead period.*1 missing intervals"):
            reconcile_day_ahead(complete, complete.drop(index=8), required_period=(day, day))
        with self.assertRaisesRegex(ValueError, "Modeled day-ahead period.*1 missing intervals"):
            reconcile_day_ahead(complete.drop(index=8), complete.drop(index=8), required_period=(day, day))
