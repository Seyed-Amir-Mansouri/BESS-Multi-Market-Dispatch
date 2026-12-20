from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from experiments import multistage_forward as forward

LOCK = pd.Timestamp("2028-02-25T10:00Z")
AFTER = pd.Timestamp("2028-06-05T00:00Z")
DIGEST = "f"*64


def logs(day):
    events = {k: dict(decided=str(t-pd.Timedelta(minutes=1)),
                      latest_receipt=str(t-pd.Timedelta(minutes=2)),
                      snapshot=DIGEST, decision=DIGEST, action="hold")
              for k, t in forward.gates(day).items()}
    return dict(control=events, candidate=events.copy())


def write(file, value):
    file.write_text(json.dumps(value))
    return forward.fingerprint(file)


def synthetic(folder):
    frame = forward.blank()
    manifest = dict(locked_at=str(LOCK), protocol=forward.fingerprint(forward.evidence.PROTOCOL),
                    asset=[20, 40, 2], development_qualified=True, operator_review_only=True)
    for k in forward.LOCKED:
        manifest[k] = write(folder/(k+".json"), {"synthetic": k})
    digest = write(folder/"manifest.json", manifest)
    frame["manifest_digest"] = digest
    for i, label in enumerate(frame.date):
        path = folder/label
        path.mkdir()
        day = date.fromisoformat(label)
        complete = day.day <= 20
        record = dict(date=label, manifest_digest=digest, state="complete" if complete else "excluded",
                      reason="" if complete else "synthetic outage",
                      recorded_at=str(pd.Timestamp(day, tz="UTC")+pd.Timedelta(days=1)))
        if complete:
            record["logs"] = logs(day)
        else:
            record.update(outage_evidence=DIGEST, objective_outage=True)
        for k in ("state", "reason"):
            frame.loc[i, k] = record[k]
        decisions = write(path/"decisions.json", record)
        frame.loc[i, "decisions_digest"] = decisions
        if complete:
            data = dict.fromkeys(forward.criteria.VALUES, 0)
            data.update(date=label, manifest_digest=digest, decisions_digest=decisions,
                        settled_at=str(pd.Timestamp(day, tz="UTC")+pd.Timedelta(days=2)),
                        matching_inputs=True, clock_audit=True, real_fills_only=True, physical_audit=True,
                        feasible=True, fallback_audit=True, no_leakage=True, reconciliation=DIGEST,
                        control_eur=100, trial_eur=101, depth_change_eur=.5, delay_change_eur=.2,
                        common_domain=True, control_hindsight_low=105, control_hindsight_high=110,
                        trial_hindsight_low=105, trial_hindsight_high=110)
            frame.loc[i, "outcomes_digest"] = write(path/"outcomes.json", data)
    return frame


class ProspectiveTests(unittest.TestCase):
    def test_empty_never_reads_protected_data(self):
        frame = forward.blank()
        self.assertEqual(len(frame), 92)
        result = forward.evaluate(None, frame, LOCK)
        self.assertEqual(result["status"], "unvalidated")
        self.assertFalse(result["approved"])
        with self.assertRaises(ValueError):
            forward.evaluate(None, frame.iloc[1:], LOCK)

    def test_spring_gate_grid_and_late_inputs(self):
        day = date(2028, 3, 26)
        records = logs(day)
        self.assertEqual(sum(k.startswith("scheduled-") for k in records["candidate"]), 92)
        forward.chronology(day, records, LOCK, AFTER)
        records["candidate"]["DA"]["latest_receipt"] = str(AFTER)
        with self.assertRaises(ValueError):
            forward.chronology(day, records, LOCK, AFTER)

    def test_pending_order_requires_confirmation(self):
        day = date(2028, 4, 7)
        data = logs(day)
        data["control"]["IDA2"].update(action="review", commitments_verified=False)
        with self.assertRaises(ValueError):
            forward.chronology(day, data, LOCK, AFTER)

    def test_attestation_and_separate_hindsight(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            frame = synthetic(folder)
            result = forward.evaluate(folder, frame, AFTER)
            self.assertEqual(result["change_eur"], 60.)
            self.assertEqual(result["complete"], 60)
            self.assertEqual(result["status"], "independent review required")
            self.assertFalse(result["approved"])
            outcomes = folder/frame.date[0]/"outcomes.json"
            data = json.loads(outcomes.read_bytes())
            data.update(common_domain=False, trial_hindsight_high=200.)
            digest = write(outcomes, data)
            with self.assertRaises(ValueError):
                forward.evaluate(folder, frame, AFTER)
            frame.loc[0, "outcomes_digest"] = digest
            result = forward.evaluate(folder, frame, AFTER)
            self.assertEqual(result["status"], "failed screens")
            self.assertLess(result["gap_improvement_floor_eur"], 0.)
            with self.assertRaises(ValueError):
                forward.evaluate(folder, frame, LOCK)


if __name__ == "__main__":
    unittest.main()
