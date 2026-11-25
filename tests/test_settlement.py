import unittest

import pandas as pd

from bess_optimizer.dispatch import TradingCosts
from bess_optimizer.reconcile_settlement import AFRR_PRICES, AFRR_STATEMENT, AFRR_VOLUMES, METER_FIELDS, PRICE_FIELDS, STATEMENT_FIELDS, reconcile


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

    def test_afrr_adjusts_deviation_but_keeps_scheduled_import_fee_basis(self):
        actual = pd.DataFrame([
            ("2026-10-25T00:00Z", -2., 3., 0., 0., 0., 6., 9., .5, 2., 3., 0., 1., -30., -1., 32., -50., 5.),
            ("2026-10-25T01:00Z", 1., 0., 1.5, .1, 10., 6., 7.5, 0., 0., 0., .4, 0., 75., .4, 0., 80., 0.),
        ], columns=["delivery_utc", *METER_FIELDS, *STATEMENT_FIELDS, *AFRR_VOLUMES, *AFRR_STATEMENT])
        prices = pd.DataFrame([
            ("2026-10-25T00:00Z", None, None, 10., 4., None, 50.),
            ("2026-10-25T01:00Z", 100., None, None, None, 200., None),
        ], columns=["delivery_utc", *PRICE_FIELDS, *AFRR_PRICES])
        ledger, summary = reconcile(actual, prices, self.costs, .25, afrr=True)
        self.assertEqual(ledger["reserve_eur_modeled"].tolist(), [32., 0.])
        self.assertEqual(ledger["activation_eur_modeled"].tolist(), [-50., 80.])
        self.assertEqual(ledger["final_import_fee_eur_modeled"].tolist(), [.5, 0.])
        self.assertAlmostEqual(summary["totals"]["deviation_mwh"]["total_absolute_error"], 0.)
        self.assertEqual(summary["afrr"]["net_afrr_eur"], 57.)
        prices.loc[0, "activation_down_eur_mwh"] = None
        with self.assertRaisesRegex(ValueError, "Missing activation_down_eur_mwh price"):
            reconcile(actual, prices, self.costs, .25, afrr=True)

    def test_afrr_cash_comparison_requires_a_complete_local_day(self):
        start, end = pd.Timestamp("2026-10-25", tz="Europe/Madrid"), pd.Timestamp("2026-10-26", tz="Europe/Madrid")
        timeline = pd.date_range(start, end, inclusive="left", freq="15min")
        actual = pd.DataFrame(0., index=range(101), columns=METER_FIELDS + STATEMENT_FIELDS + AFRR_VOLUMES + AFRR_STATEMENT)
        actual["delivery_utc"] = [stamp.isoformat() for stamp in timeline.append(pd.DatetimeIndex([end]))]
        actual["energy_market_eur"] = 2.
        actual["settled_reserve_up_mw"], actual["reserve_eur"] = 1., 1.
        prices = actual[["delivery_utc"]].assign(**{name: 0. for name in PRICE_FIELDS + AFRR_PRICES})
        prices["reserve_up_eur_mw"] = 1.
        control = actual[["delivery_utc"]].assign(net_eur=2.5)
        _, summary = reconcile(actual, prices, self.costs, 0., afrr=True, counterfactual=control)
        comparison = summary["afrr"]["energy_only_comparison"]
        self.assertEqual(comparison["matched_days"], 1)
        self.assertEqual(comparison["excluded_days"], ["2026-10-26"])
        self.assertEqual(comparison["totals"]["net_afrr_required_eur"], 50.)
        self.assertEqual(comparison["totals"]["difference_eur"], 50.)

    def test_afrr_power_wear_prefers_the_subinterval_meter_when_supplied(self):
        fields = METER_FIELDS + STATEMENT_FIELDS + AFRR_VOLUMES + AFRR_STATEMENT
        actual = pd.DataFrame(0., index=range(1), columns=fields)
        actual["delivery_utc"] = ["2026-11-05T00:00Z"]
        actual["scheduled_mwh"] = actual["exported_mwh"] = .5
        prices = actual[["delivery_utc"]].assign(**{name: 0. for name in PRICE_FIELDS + AFRR_PRICES})
        costs = TradingCosts(high_power_wear_mw=3., high_power_wear_eur_mwh=20.)
        average, audit = reconcile(actual, prices, costs, 0., afrr=True)
        meter, subinterval = reconcile(actual.assign(high_power_export_mwh=.125), prices, costs, 0., afrr=True)
        self.assertEqual(audit["afrr"]["power_wear_basis"], "quarter-hour average power estimate")
        self.assertEqual(subinterval["afrr"]["power_wear_basis"], "metered subinterval energy")
        self.assertAlmostEqual(average["wear_eur"].iat[0], 2.5)
        self.assertAlmostEqual(meter["wear_eur"].iat[0], 5.)
