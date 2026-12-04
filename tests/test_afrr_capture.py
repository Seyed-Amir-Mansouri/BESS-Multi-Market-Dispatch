import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES, SERIES
from bess_optimizer.pilot.afrr_capture import (
    ACTIVATION_VINTAGES, CALLS, ENERGY_PRICES, PRICE_VINTAGES, SUPPLY, SYSTEM_PROFILE,
    archive_rows, capture, export_vintages, first_observation,
)
from bess_optimizer.pilot.fundamental_capture import GEOGRAPHY
from bess_optimizer.pilot.imbalance_capture import delivery_periods


def fixture(name, day, value, *, first_only=False):
    quarters = delivery_periods(day)
    if first_only:
        quarters = quarters[:1]
    return json.dumps({"indicator": {"id": SERIES[name], "values": [
        {"geo_id": GEOGRAPHY, "datetime_utc": q.isoformat(), "value": value} for q in quarters
    ]}}).encode()


class AfrrCaptureTest(unittest.TestCase):
    def test_capacity_is_usable_before_delivery_and_activation_requires_the_closed_day(self):
        day = date(2027, 3, 28)
        capacity = first_observation("capacity", day)
        activation = first_observation("activation", day)
        self.assertLess(capacity, delivery_periods(day)[0])
        self.assertGreater(activation, delivery_periods(day)[-1])
        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "receipts"
            for kind, allowed in (("capacity", capacity), ("activation", activation)):
                with self.assertRaisesRegex(ValueError, "Capture aFRR"):
                    capture(kind, day, archive, "fixture", fetch=lambda *_: self.fail("before expected release"),
                            clock=lambda: allowed - pd.Timedelta(seconds=1))
            result = capture("capacity", day, archive, "fixture", fetch=lambda name, *_: fixture(name, day, 9.),
                             clock=lambda: capacity)
            self.assertEqual(len(result["accepted"]), 4)
            self.assertTrue(all(info["intervals"] == 92 for info in result["accepted"].values()))
            exported = export_vintages(archive, day, day, root / "capacity-vintages", activation, activation)
            cov, = exported["coverage"]
            self.assertEqual(cov["capacity_price_quarters"], 92)
            self.assertEqual(cov["activation_history_quarters"], 0)

    def test_revision_and_unpriced_inactive_direction(self):
        day = date(2026, 10, 25)
        published = first_observation("capacity", day) + pd.Timedelta(minutes=2)
        activation = first_observation("activation", day) + pd.Timedelta(minutes=1)
        revised = activation + pd.Timedelta(minutes=2)
        values = {**dict(zip(CAPACITY_PRICES, (7., 8.), strict=True)),
                  **dict(zip(SUPPLY, (300., 200.), strict=True)),
                  **dict(zip(CALLS, (2.5, 0.), strict=True)),
                  **dict(zip(ENERGY_PRICES, (55., None), strict=True))}
        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "receipts"
            for kind, received in (("capacity", published), ("activation", activation)):
                capture(kind, day, archive, "fixture", fetch=lambda name, *_: fixture(name, day, values[name]),
                        clock=lambda: received)
            late = capture("capacity", day, archive, "fixture",
                           fetch=lambda name, *_: fixture(name, day, 77. if name == CAPACITY_PRICES[0] else None, first_only=True),
                           clock=lambda: revised)
            report = export_vintages(archive, day, day, root / "early", revised, revised)
            selected = pd.read_csv(root / "early" / PRICE_VINTAGES)
            histories = pd.read_csv(root / "early" / ACTIVATION_VINTAGES)
            system = pd.read_csv(root / "early" / SYSTEM_PROFILE)
            self.assertEqual([len(values) for values in (selected, histories, system)], [100, 100, 100])
            self.assertTrue(selected[CAPACITY_PRICES[0]].eq(7.).all())
            self.assertTrue(system[ENERGY_PRICES[1]].isna().all())
            self.assertTrue(pd.to_datetime(histories["received_utc"], utc=True).eq(activation).all())
            self.assertNotIn(Path(late["archive"]).stem, report["archive_sha256"].values())
            self.assertEqual(json.loads((root / "early/evidence.json").read_bytes()), report)
            after = revised + pd.Timedelta(seconds=1)
            export_vintages(archive, day, day, root / "late", after, after)
            changed = pd.read_csv(root / "late" / PRICE_VINTAGES)
            self.assertEqual(len(changed), 101)
            self.assertEqual(changed[CAPACITY_PRICES[0]].max(), 77.)

    def test_invalid_activation_profile_missing_quarters_remain_visible(self):
        day = date(2027, 3, 1)
        early = first_observation("capacity", day)
        late = first_observation("activation", day)
        values = {**dict(zip(CAPACITY_PRICES, (7., 8.), strict=True)),
                  **dict(zip(SUPPLY, (0., 200.), strict=True)),
                  **dict(zip(CALLS, (2.5, 1.), strict=True)),
                  **dict(zip(ENERGY_PRICES, (55., None), strict=True))}
        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "receipts"
            for kind, received in (("capacity", early), ("activation", late)):
                result = capture(kind, day, archive, "fixture", fetch=lambda name, *_: fixture(name, day, values[name]),
                                 clock=lambda: received)
            after = late + pd.Timedelta(seconds=1)
            report = export_vintages(archive, day, day, root / "export", after, after)
            cov, = report["coverage"]
            self.assertEqual(cov["activation_history_quarters"], 96)
            self.assertEqual(cov["system_profile_quarters"], 0)
            self.assertEqual(len(cov["missing_system_quarters_utc"]), 96)
            receipt = Path(result["archive"])
            receipt.write_bytes(receipt.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "capture checksum"):
                archive_rows(archive, day, day, after, after)
