import json
import unittest
from contextlib import redirect_stdout
from datetime import date
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from bess_optimizer.fundamental_history import FUNDAMENTALS, as_of_fundamentals, load_archive
from bess_optimizer.market import Market
from bess_optimizer.pilot.fundamental_capture import (
    CAPACITY, GEOGRAPHY, INDICATORS, archive_rows, capture, cutoff, delivery_hours, gate_coverage, main, verify_capture, watch,
)


def fixture_response(name, day, value=10.):
    rows = [{"geo_id": GEOGRAPHY, "datetime_utc": hour.isoformat(), "value": value} for hour in delivery_hours(day)]
    rows.append({"geo_id": -1, "datetime_utc": rows[0]["datetime_utc"], "value": 500.})
    return json.dumps({"indicator": {"id": INDICATORS[name], "values": rows}}).encode()


class FundamentalCaptureTest(unittest.TestCase):
    def test_partial_capture_and_same_gate_receipt_preserve_causality(self):
        day = date(2027, 3, 28)
        gate = cutoff(day, Market.DAY_AHEAD)
        earlier = gate - pd.Timedelta(seconds=1)
        self.assertEqual(len(delivery_hours(day)), 23)

        def partial(name, delivery, _):
            if name == "wind_d1":
                raise ValueError("ESIOS request failed")
            return fixture_response(name, delivery)

        with TemporaryDirectory() as work:
            root = Path(work)
            first = capture(day, root, "fixture", fetch=partial, clock=lambda: earlier)
            later = capture(day, root, "fixture", fetch=lambda name, delivery, _: fixture_response(name, delivery, value=21.),
                            clock=lambda: gate)
            self.assertEqual(set(first["rejected"]), {"wind_d1"})
            self.assertFalse(later["rejected"])
            archive, sources = archive_rows(root, day, day, gate)
            self.assertEqual(len(sources), 2)
            coverage = {item["market"]: item for item in gate_coverage(archive, day, day, gate)}
            self.assertEqual(coverage["DA"]["state"], "missed_coverage")
            self.assertEqual(coverage["DA"]["available_hours"], {"demand_d1": 23, "wind_d1": 0, "solar_d1": 23})
            self.assertEqual(coverage["IDA1"]["state"], "ready")
            self.assertEqual(coverage[CAPACITY]["required_hours"], 23)
            self.assertEqual(coverage["IDA3"]["required_hours"], 12)
            frame = pd.DataFrame({"delivery_utc": delivery_hours(day)})
            selected = as_of_fundamentals(frame, archive, pd.Series(gate, index=frame.index))
            self.assertTrue(selected.demand_d1.eq(10.).all())
            self.assertTrue(selected.wind_d1.isna().all())
            after = as_of_fundamentals(frame, archive, pd.Series(gate + pd.Timedelta(seconds=1), index=frame.index))
            self.assertTrue(after[FUNDAMENTALS].eq(21.).all().all())

    def test_export_matches_existing_replay_schema_on_long_delivery_day(self):
        day = date(2026, 10, 25)
        gate = cutoff(day, Market.DAY_AHEAD)
        before = gate - pd.Timedelta(minutes=1)
        self.assertEqual(len(delivery_hours(day)), 25)
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            archive = root / "receipts"
            receipt = capture(day, archive, "fixture", fetch=lambda name, delivery, _: fixture_response(name, delivery),
                              clock=lambda: before)
            csv = root / "extension/fundamental_vintages.csv"
            options = ["--archive", str(archive), "--start", str(day), "--end", str(day)]
            with patch("bess_optimizer.pilot.fundamental_capture.now_utc", return_value=gate):
                self.assertEqual(main(["status", *options]), 0)
                self.assertEqual(main(["export", *options, "--output", str(csv)]), 0)
            rows, _ = load_archive(csv)
            self.assertEqual(len(rows), 75)
            self.assertTrue(rows.received_utc.lt(gate).all())
            self.assertTrue(all(gate["state"] == "ready" for gate in gate_coverage(rows, day, day, gate)))
            path = Path(receipt["archive"])
            path.write_bytes(path.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "capture checksum"):
                verify_capture(path, day, gate)

    def test_crossing_final_gate_creates_no_late_receipt(self):
        day = date(2027, 3, 1)
        final = cutoff(day, Market.IDA3)
        sequence = iter((final - pd.Timedelta(seconds=1), final, final, final, final))
        with TemporaryDirectory() as work:
            root = Path(work)
            receipt = capture(day, root, "fixture", fetch=lambda name, delivery, _: fixture_response(name, delivery),
                              clock=lambda: next(sequence))
            self.assertEqual(set(receipt["rejected"]), set(FUNDAMENTALS))
            self.assertFalse(receipt["accepted"])
            self.assertFalse(list(root.rglob("*.zip")))
            with self.assertRaisesRegex(ValueError, "final fundamental forecast gate"):
                capture(day, root, "fixture", fetch=lambda *_: self.fail("closed gate fetched data"), clock=lambda: final)

    def test_watch_combines_partial_attempts_and_reports_first_pre_gate_coverage(self):
        day = date(2027, 3, 28)
        gate = cutoff(day, Market.DAY_AHEAD)
        started = current = gate - pd.Timedelta(seconds=30)

        def advance(seconds):
            nonlocal current
            current += pd.Timedelta(seconds=seconds)

        def fetch(name, delivery, _):
            missing = "wind_d1" if current == started else "demand_d1"
            if name == missing:
                raise ValueError("ESIOS request failed")
            return fixture_response(name, delivery)

        with TemporaryDirectory() as work:
            root = Path(work)
            output = root / "report.json"
            report = watch(day, Market.DAY_AHEAD, root / "archive", output, "fixture", max_wait_seconds=15,
                           poll_seconds=5, fetch=fetch, clock=lambda: current, sleep_for=advance)
            self.assertEqual(report, json.loads(output.read_bytes()))
            self.assertEqual(report["status"], "ready")
            self.assertEqual(report["coverage"]["available_hours"], dict.fromkeys(FUNDAMENTALS, 23))
            self.assertEqual(report["first_complete_receipt_utc"], current.isoformat())
            self.assertEqual(report["seconds_before_gate_when_complete"], 25.)
            self.assertEqual(len(report["archive_sha256"]), 2)
            self.assertEqual([list(event["rejected"]) for event in report["attempts"]], [["wind_d1"], ["demand_d1"]])
            closed = watch(day, Market.DAY_AHEAD, root / "archive", output, None, max_wait_seconds=1,
                           poll_seconds=1, fetch=lambda *_: self.fail("closed gate must not fetch"),
                           clock=lambda: gate)
            self.assertEqual(closed["status"], "gate_closed_ready")
            self.assertEqual(closed["first_complete_receipt_utc"], current.isoformat())
            self.assertEqual(closed["attempts"], [])

    def test_watch_retries_until_its_budget_and_records_empty_provider_attempts(self):
        day = date(2027, 3, 1)
        gate = cutoff(day, Market.DAY_AHEAD)
        current = gate - pd.Timedelta(seconds=30)

        def advance(seconds):
            nonlocal current
            current += pd.Timedelta(seconds=seconds)

        def empty(*_):
            raise ValueError("No forecast hours in the response")

        with TemporaryDirectory() as work:
            root = Path(work)
            report = watch(day, Market.DAY_AHEAD, root / "archive", root / "report.json", "fixture", max_wait_seconds=12,
                           poll_seconds=5, fetch=empty, clock=lambda: current, sleep_for=advance)
            self.assertEqual(current, gate - pd.Timedelta(seconds=18))
            self.assertEqual(report["status"], "awaiting_receipts")
            self.assertIsNone(report["first_complete_receipt_utc"])
            self.assertEqual(len(report["attempts"]), 3)
            self.assertTrue(all(set(event["rejected"]) == set(FUNDAMENTALS) for event in report["attempts"]))
            self.assertFalse(report["archive_sha256"])

    def test_watch_keeps_responses_at_target_gate_for_later_markets_only(self):
        day = date(2027, 3, 1)
        gate = cutoff(day, Market.DAY_AHEAD)
        current = gate - pd.Timedelta(seconds=1)

        def slow(name, delivery, _):
            nonlocal current
            current = gate
            return fixture_response(name, delivery)

        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "archive"
            report = watch(day, Market.DAY_AHEAD, archive, root / "report.json", "fixture", max_wait_seconds=30,
                           poll_seconds=1, fetch=slow, clock=lambda: current,
                           sleep_for=lambda _: self.fail("the watch must stop at the gate"))
            self.assertEqual(report["status"], "missed_coverage")
            self.assertEqual(len(report["attempts"]), 1)
            self.assertEqual(len(report["archive_sha256"]), 1)
            records, _ = archive_rows(archive, day, day, gate)
            self.assertEqual(gate_coverage(records, day, day, gate)[1]["state"], "ready")

    def test_watch_cli_reports_a_closed_gate_without_fetching(self):
        day = date(2027, 3, 1)
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            output = root / "report.json"
            with patch("bess_optimizer.pilot.fundamental_capture.now_utc", return_value=cutoff(day, CAPACITY)):
                self.assertEqual(main(["watch", "--date", str(day), "--gate", CAPACITY,
                                       "--archive", str(root / "archive"), "--output", str(output)]), 2)
            report = json.loads(output.read_bytes())
            self.assertEqual(report["status"], "missed_coverage")
            self.assertEqual(report["attempts"], [])
