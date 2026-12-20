from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from experiments import recovery_forward as forward


def metrics():
    return dict.fromkeys(forward.VALUES, 0.) | dict(control_eur=100., trial_eur=110., depth_change_eur=3.,
                                                   delay_change_eur=2.)


class ForwardReview(TestCase):
    def test_synthetic_economics_reject_tail_and_timing(self):
        dates = pd.date_range("2020-01-01", periods=91).strftime("%Y-%m-%d")
        table = pd.DataFrame([dict(date=d, **metrics()) for d in dates])
        self.assertEqual(forward.screens(table)["failed"], [])
        table.loc[0, ["trial_eur", "late_unsafe", "missed", "error_mwh"]] = [0., 1., 1., .01]
        self.assertEqual(set(forward.screens(table)["failed"]), {"tail", "delivery", "timely"})

    def test_empty_register_never_reads_outcome_files(self):
        empty = forward.safeguards.blank_register()
        result = forward.evidence(None, empty, as_of=datetime.now(timezone.utc))
        self.assertFalse(result["approved"])
        self.assertEqual(result["unobserved"], 91)
        with self.assertRaisesRegex(ValueError, "91"):
            forward.evidence(None, empty.iloc[:90], as_of=datetime.now(timezone.utc))

    def test_synthetic_log_integrity_and_minimum_coverage(self):
        days = forward.safeguards.blank_register()
        now = datetime(2030, 1, 1, tzinfo=timezone.utc)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def store(path, **data):
                path.write_text(json.dumps(data), encoding="utf-8")
                return forward.fingerprint(path)

            digest = store(root/"manifest.json", candidate="fixture", locked_at="2025-01-01T10:00:00Z")
            days["candidate"] = "fixture"
            days["manifest_digest"] = digest
            for i, day in enumerate(days.date):
                folder = root/day
                folder.mkdir()
                status = "excluded" if i % 3 == 0 else "complete"
                reason = "synthetic outage" if status == "excluded" else ""
                d = store(folder/"decisions.json", date=day, manifest_digest=digest, timing_and_fills_verified=True,
                          state=status, reason=reason)
                days.loc[i, ["state", "reason", "decisions_digest"]] = [status, reason, d]
                if status == "complete":
                    days.loc[i, "outcomes_digest"] = store(folder/"outcomes.json", date=day, manifest_digest=digest,
                                                           decisions_digest=d, audit_complete=True, **metrics())
            with self.assertRaisesRegex(ValueError, "still open"):
                forward.evidence(root, days, as_of=datetime(2026, 1, 1, tzinfo=timezone.utc))
            check = forward.evidence(root, days, as_of=now)
            self.assertEqual((check["complete"], check["change_eur"]), (60, 600.))
            self.assertFalse(check["approved"])
            self.assertEqual(check["status"], "review required")
            (root/days.date[1]/"outcomes.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "outcomes"):
                forward.evidence(root, days, as_of=now)
            days.loc[1, ["state", "reason"]] = ["excluded", "synthetic outage"]
            self.assertEqual(forward.evidence(root, days, as_of=now)["status"], "unvalidated")
