import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import test_fundamental_capture
import test_omie_capture
from bess_optimizer.market import Market
from bess_optimizer.pilot.fundamental_capture import capture as capture_fundamentals
from bess_optimizer.pilot.omie_capture import capture as capture_auction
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
                with self.assertRaisesRegex(ValueError, "Incomplete pre-snapshot DA fundamentals"):
                    issue(args, clock=lambda: self.snapshot)
                load.assert_not_called()
            clock = iter((self.snapshot, self.snapshot, self.opening))
            with patch("experiments.pilot_da_prices.frozen_inputs", return_value=(None, None, None, {})), \
                    patch("experiments.pilot_da_prices.live_price_inputs", return_value=(None, None, {})), \
                    patch("experiments.pilot_da_prices.predict", return_value=(None, None, None)):
                with self.assertRaisesRegex(ValueError, "forecast finished after"):
                    issue(args, clock=lambda: next(clock))
            self.assertFalse(args.output.exists())

    def test_issue_uses_raw_earlier_omie_and_ignores_receipts_at_the_snapshot(self):
        publication = self.previous_gate + pd.Timedelta(hours=1)
        checked_at = self.snapshot + pd.Timedelta(seconds=1)
        with TemporaryDirectory() as work:
            root = Path(work)
            omie = root / "omie"
            accepted = {}
            for price, seen in ((11., publication), (22., publication + pd.Timedelta(minutes=2)), (51., self.snapshot)):
                raw = test_omie_capture.fixture(self.preceding, DA, publication, price=price)
                result = capture_auction(self.preceding, DA, omie, test_omie_capture.VERSIONS,
                                         fetch=lambda item: raw.get(item.stem), clock=lambda: seen)
                accepted[price] = result["archive_sha256"]
            target = omie / self.first.isoformat() / "DA"
            target.mkdir(parents=True)
            (target / "future.zip").write_bytes(b"this target-day outcome fixture must never be opened")
            fundamentals = root / "fundamentals"
            hashes = {}
            for value, seen in ((10., self.snapshot - pd.Timedelta(seconds=1)), (999., self.snapshot)):
                result = capture_fundamentals(self.first, fundamentals, "fixture", clock=lambda: seen,
                                              fetch=lambda name, day, _: test_fundamental_capture.fixture_response(name, day, value))
                hashes[value] = Path(result["archive"]).stem
            args = SimpleNamespace(command="issue", date=self.first, output=root / "package", receipts=fundamentals,
                                   recent_auctions=None, omie_archive=omie)
            today, following = list(DA.periods(self.first)), list(DA.periods(self.first + DAY))
            forecasts = pd.DataFrame({"delivery_utc": today + following, "price_eur_mwh": 30.})
            clock = iter((self.snapshot, checked_at, checked_at, checked_at))
            with patch("experiments.pilot_da_prices.frozen_inputs", return_value=(None, None, None, {})), \
                    patch("experiments.pilot_da_prices.predict", return_value=(forecasts, today, None)) as predict:
                result = issue(args, clock=lambda: next(clock))
            _, snapshot, _, _, _, receipts, raw_reports = predict.call_args.args
            selected = visible_updates(raw_reports, pd.Timestamp(self.first), self.calibration_end + DAY, snapshot)
            self.assertEqual(len(selected), 92)
            self.assertTrue(selected.price_eur_mwh.eq(22.).all())
            self.assertTrue(receipts.value.eq(10.).all())
            self.assertEqual(set(result["inputs"]["omie_receipts_sha256"].values()), {accepted[11.], accepted[22.]})
            self.assertEqual(list(result["inputs"]["fundamental_receipts_sha256"].values()), [hashes[10.]])
            self.assertEqual(result["forecast_intervals"], 192)
            self.assertEqual(json.loads((args.output / "evidence.json").read_bytes()), result)
