import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bess_optimizer.fundamentals import INDICATORS
from bess_optimizer.pilot.fundamental_capture import GEOGRAPHY
from bess_optimizer.pilot.imbalance_capture import (
    EXPORT, PRICES, archive_rows, capture, delivery_coverage, delivery_periods, export_vintages, midnight, paired_vintages,
)


def fixture(name, day, value, *, first_only=False):
    quarters = delivery_periods(day)
    if first_only:
        quarters = quarters[:1]
    return json.dumps({"indicator": {"id": INDICATORS[name], "values": [
        {"geo_id": GEOGRAPHY, "datetime_utc": stamp.isoformat(), "value": value} for stamp in quarters
    ]}}).encode()


class ImbalanceCaptureTest(unittest.TestCase):
    def test_partial_directions_pair_after_both_arrive_and_keep_observed_revisions(self):
        day = date(2027, 3, 28)
        end = midnight(day + timedelta(days=1))
        first, second, revised = (end + pd.Timedelta(minutes=offset) for offset in (3, 4, 5))
        with TemporaryDirectory() as work:
            root, up, down = Path(work), *PRICES
            directory = root / "receipts"
            original = capture(day, directory, "fixture", fetch=lambda name, *_: fixture(name, day, -3.) if name == up
                               else fixture(name, day, None), clock=lambda: first)
            self.assertIn(down, original["rejected"])
            capture(day, directory, "fixture", fetch=lambda name, *_: fixture(name, day, 0.) if name == down
                    else fixture(name, day, None), clock=lambda: second)
            correction = capture(day, directory, "fixture", fetch=lambda name, *_: fixture(name, day, 10., first_only=True)
                                 if name == up else fixture(name, day, None), clock=lambda: revised)
            visible, hashes = archive_rows(directory, day, day, revised, before=revised)
            self.assertNotIn(Path(correction["archive"]).stem, hashes.values())
            pairs = paired_vintages(visible)
            self.assertEqual(len(pairs), 92)
            self.assertTrue(pairs["received_utc"].eq(second).all())
            self.assertTrue(pairs[up].eq(-3.).all())
            self.assertTrue(pairs[down].eq(0.).all())
            destination = root / "export"
            report = export_vintages(directory, day, day, destination, revised)
            saved = pd.read_csv(destination / EXPORT)
            self.assertEqual(report["observed_vintages"], 93)
            self.assertEqual(report["coverage"][0]["paired_quarters"], 92)
            self.assertEqual(saved.iloc[1][up], 10.)
            self.assertEqual(json.loads((destination / "evidence.json").read_bytes()), report)

    def test_fall_day_preserves_two_folds_and_rejects_tampered_archives(self):
        day = date(2026, 10, 25)
        end = midnight(day + timedelta(days=1))
        with TemporaryDirectory() as work:
            root = Path(work)
            receipt = capture(day, root, "fixture", fetch=lambda name, *_: fixture(name, day, 19.),
                              clock=lambda: end)
            rows, _ = archive_rows(root, day, day, end)
            paired = paired_vintages(rows)
            self.assertEqual(len(paired), 100)
            self.assertEqual(paired["delivery_utc"].nunique(), 100)
            archive = Path(receipt["archive"])
            archive.write_bytes(archive.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "capture checksum"):
                archive_rows(root, day, day, end)

    def test_open_delivery_day_cannot_fetch_settlement_data(self):
        day = date(2027, 3, 1)
        end = midnight(day + timedelta(days=1))
        with TemporaryDirectory() as work:
            with self.assertRaisesRegex(ValueError, "delivery day closes"):
                capture(day, Path(work), "fixture", fetch=lambda *_: self.fail("requested unsettled day"),
                        clock=lambda: end - pd.Timedelta(seconds=1))
            self.assertFalse(list(Path(work).rglob("*.zip")))

    def test_missing_direction_reports_exact_quarters_and_no_pairs(self):
        day = date(2027, 3, 1)
        end = midnight(day + timedelta(days=1))
        with TemporaryDirectory() as work:
            archive = Path(work) / "receipts"
            output = Path(work) / "export"
            capture(day, archive, "fixture", fetch=lambda name, *_: fixture(name, day, 13. if name == PRICES[0] else None),
                    clock=lambda: end)
            receipts, _ = archive_rows(archive, day, day, end)
            pairs = paired_vintages(receipts)
            self.assertTrue(pairs.empty)
            self.assertEqual(len(delivery_coverage(receipts, pairs, day, day)[0]["missing_quarters_utc"]), 96)
            with self.assertRaisesRegex(ValueError, "No complete imbalance price pairs"):
                export_vintages(archive, day, day, output, end)
            self.assertFalse(output.exists())
