import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from bess_optimizer.market import Market
from experiments.pilot_da_prices import DAY, issue, planning_auctions, visible_updates


DA = Market.DAY_AHEAD


def report(day, issue, received, price):
    return pd.DataFrame({"market": "DA", "delivery_utc": list(DA.periods(day)), "status": "cleared",
                         "price_eur_mwh": price, "volume_report_issued_at": issue, "received_utc": received})


class PilotDayAheadPricesTest(unittest.TestCase):
    def setUp(self):
        self.first = date(2027, 3, 29)
        self.preceding = self.first - DAY
        self.opening = pd.Timestamp(DA.auction_gate(self.first)).tz_convert("UTC")
        self.previous_gate = pd.Timestamp(DA.auction_gate(self.preceding)).tz_convert("UTC")
        self.snapshot = self.opening - pd.Timedelta(minutes=2)
        self.calibration_end = pd.Timestamp("2025-10-31")

    def test_select_latest_complete_visible_revision_on_spring_clock_change(self):
        first = self.previous_gate + pd.Timedelta(hours=1)
        data = pd.concat([report(self.preceding, first, first, 11.),
                          report(self.preceding, first + pd.Timedelta(minutes=1), first + pd.Timedelta(minutes=1), 22.),
                          report(self.preceding, first + pd.Timedelta(minutes=2), first + pd.Timedelta(minutes=2), 33.).iloc[:-1],
                          report(self.preceding, first + pd.Timedelta(minutes=3), self.snapshot, 100.)])
        selected = visible_updates(data, pd.Timestamp(self.first), self.calibration_end + DAY, self.snapshot)
        self.assertEqual(len(selected), 92)
        self.assertTrue(selected.price_eur_mwh.eq(22.).all())

    def test_reject_conflicting_prices_in_the_same_visible_report(self):
        publication = self.previous_gate + pd.Timedelta(hours=1)
        data = report(self.preceding, publication, publication, 11.)
        revision = data.iloc[:1].assign(price_eur_mwh=44.)
        with self.assertRaisesRegex(ValueError, "Conflicting DA records"):
            visible_updates(pd.concat([data, revision]), pd.Timestamp(self.first), self.calibration_end + DAY, self.snapshot)

    def test_receipt_vintages_keep_same_minute_revisions_distinct(self):
        publication = self.previous_gate + pd.Timedelta(hours=1)
        initial = report(self.preceding, publication, publication, 11.).assign(report_vintage="original")
        revised = initial.assign(price_eur_mwh=44., report_vintage="revised", received_utc=self.snapshot)
        before_revision = visible_updates(pd.concat([initial, revised]), pd.Timestamp(self.first),
                                          self.calibration_end + DAY, self.snapshot)
        after_revision = visible_updates(pd.concat([initial, revised]), pd.Timestamp(self.first),
                                         self.calibration_end + DAY, self.snapshot + pd.Timedelta(seconds=1))
        self.assertTrue(before_revision.price_eur_mwh.eq(11.).all())
        self.assertTrue(after_revision.price_eur_mwh.eq(44.).all())
        auctions, _, _ = planning_auctions(initial, revised, self.first, self.calibration_end,
                                           self.snapshot + pd.Timedelta(seconds=1))
        self.assertTrue(auctions.loc[auctions["status"].eq("cleared"), "price_eur_mwh"].eq(44.).all())

    def test_targets_are_constructed_without_settlement_and_require_known_prior_day(self):
        published = self.previous_gate + pd.Timedelta(hours=1)
        preceding = report(self.preceding, published, published, 11.)
        future = report(self.first, self.opening, self.opening, 99999.)
        auctions, today, following = planning_auctions(pd.concat([preceding, future]), None,
                                                     self.first, self.calibration_end, self.snapshot)
        targets = auctions.loc[auctions.delivery_utc.isin(today.append(following))]
        self.assertEqual(len(targets), 192)
        self.assertTrue(targets["status"].eq("unsettled").all())
        self.assertTrue(targets["price_eur_mwh"].isna().all())
        self.assertTrue(targets["volume_report_issued_at"].isna().all())
        late = preceding.assign(volume_report_issued_at=self.opening)
        with self.assertRaisesRegex(ValueError, "previous delivery day"):
            planning_auctions(late, None, self.first, self.calibration_end, self.snapshot)

    def test_gate_checks_precede_source_access_and_late_results_leave_no_package(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            args = SimpleNamespace(command="issue", date=self.first, output=root / "package", receipts=root / "receipts",
                                   recent_auctions=None)
            with patch("experiments.pilot_da_prices.frozen_inputs") as load:
                with self.assertRaisesRegex(ValueError, "gate has closed"):
                    issue(args, clock=lambda: self.opening)
                load.assert_not_called()
            clock = iter((self.snapshot, self.opening))
            with patch("experiments.pilot_da_prices.frozen_inputs", return_value=(None, None, None, {})), \
                    patch("experiments.pilot_da_prices.predict", return_value=(None, None)):
                with self.assertRaisesRegex(ValueError, "forecast finished after"):
                    issue(args, clock=lambda: next(clock))
            self.assertFalse(args.output.exists())
