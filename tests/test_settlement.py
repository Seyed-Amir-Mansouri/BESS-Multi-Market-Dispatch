import unittest

import pandas as pd

from bess_optimizer.dispatch import TradingCosts
from bess_optimizer.reconcile_settlement import METER_FIELDS, PRICE_FIELDS, STATEMENT_FIELDS, reconcile


class SettlementAuditTest(unittest.TestCase):
    def setUp(self):
        self.actual = pd.DataFrame([
            ("2026-10-25T02:00+02:00", -2., 3., 0., -1.1, -60., 6., 9., 0.5),
            ("2026-10-25T02:00+01:00", 1., 0., 1.5, .5, -5., 6., 8., 0.),
        ], columns=["delivery_utc", *METER_FIELDS, *STATEMENT_FIELDS])
        self.prices = pd.DataFrame([
            ("2026-10-25T00:00Z", 42., 60.),
            ("2026-10-25T01:00Z", -10., 30.),
        ], columns=["delivery_utc", *PRICE_FIELDS])
        self.costs = TradingCosts(import_eur_mwh=2., export_eur_mwh=4.,
                                  import_tax_eur_mwh=3., export_tax_eur_mwh=5.)

    def test_recalculate_from_meter_preserves_both_occurrences_of_repeated_hour(self):
        ledger, summary = reconcile(self.actual, self.prices, self.costs, 0.25)
        self.assertEqual(summary["delivery_days"], 1)
        self.assertEqual(summary["missing_intervals_between_first_and_last"], 3)
        self.assertEqual(summary["totals"]["imbalance_eur"]["modeled"], -65.)
        self.assertEqual(summary["totals"]["net_adjustment_eur"]["difference"], -0.5)
        self.assertAlmostEqual(summary["totals"]["deviation_mwh"]["total_absolute_error"], 0.1)
        self.assertEqual(ledger["energy_tax_eur_modeled"].tolist(), [9., 7.5])
        self.assertEqual(ledger["final_import_fee_eur_modeled"].tolist(), [0.5, 0.])

    def test_missing_price_requires_nonzero_deviation_to_fail(self):
        actual = self.actual.copy()
        with self.assertRaisesRegex(ValueError, "nonzero metered deviation"):
            reconcile(actual, self.prices.iloc[1:], self.costs, 0.25)
        actual.loc[0, "imported_mwh"] = 2.
        ledger, _ = reconcile(actual, self.prices.iloc[1:], self.costs, 0.25)
        self.assertEqual(ledger["imbalance_eur_modeled"].iat[0], 0.)
