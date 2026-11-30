import json
import tempfile
import unittest
from pathlib import Path

from bess_optimizer.auction_holdout import benchmark_slices, study_command


class AuctionHoldoutTest(unittest.TestCase):
    def test_holdout_slices_must_share_the_complete_chronological_control(self):
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder)
            marks = {"markets": ["DA", "IDA1", "IDA2", "IDA3"], "market_inputs_sha256": "shared", "control_settings": "same"}
            control = {**marks, "overnight_bounds_mwh": [10., 30.], "dates": ["2026-10-24", "2026-10-25", "2026-10-26"]}
            (target / "replay.json").write_text(json.dumps(control), encoding="utf-8")
            common = {**marks, "bounds_mwh": [10., 30.], "fixed_overnight_target": True}
            parts = [{**common, "first": "2026-10-24", "last": "2026-10-25"},
                     {**common, "first": "2026-10-26", "last": "2026-10-26"}]
            benchmark = target / "benchmark.json"
            benchmark.write_text(json.dumps({"benchmark_audit": parts}), encoding="utf-8")
            self.assertEqual(benchmark_slices(target, target), [("2026-10-24", "2026-10-25"), ("2026-10-26", "2026-10-26")])
            parts[1]["first"] = "2026-10-25"
            benchmark.write_text(json.dumps({"benchmark_audit": parts}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "chronological order"):
                benchmark_slices(target, target)

    def test_subprocess_keeps_spaces_and_replay_lists_as_separate_arguments(self):
        argv = study_command("score", {"replays": [Path("one two"), Path("three")], "output": Path("a report")})
        self.assertEqual(argv[4:], ["--replays", "one two", "three", "--output", "a report"])

    def test_refit_subprocess_accepts_options_without_a_subcommand(self):
        argv = study_command(None, {"design-end": "2026-04-27"}, module="day_ahead_forecast_replay")
        self.assertEqual(argv[1:], ["-m", "bess_optimizer.day_ahead_forecast_replay", "--design-end", "2026-04-27"])
