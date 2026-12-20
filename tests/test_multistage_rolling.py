from unittest import TestCase
from unittest.mock import patch

from experiments import multistage_rolling as rolling


class ChronologicalRules(TestCase):
    def test_trial_sources_and_dates_pinned(self):
        lock = rolling.check_lock()
        self.assertFalse(lock["allow_selection"])
        self.assertEqual(lock["days"], 109)
        self.assertEqual(lock["rolling"], ["2026-05-01", "2026-09-21"])
        self.assertEqual(lock["cases"]["refined"], lock["cases"]["protected-C"])
        for name in ("multistage_history", "multistage_link", "multistage_replay", "multistage_refinement",
                     "multistage_results", "multistage_rolling", "multistage_selector"):
            self.assertIn(f"experiments/{name}.py", lock["sha256_lf"])

    def test_unregistered_source_change_aborts(self):
        with patch.object(rolling, "sources", return_value={"experiments/multistage_history.py": "changed"}):
            with self.assertRaises(ValueError):
                rolling.check_lock()
