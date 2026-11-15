import unittest

import pandas as pd

from bess_optimizer.reconcile_execution import CONTINUOUS_KEYS, KEYS, MATCHED, VALUES, reconcile


class ExecutionAuditTest(unittest.TestCase):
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
