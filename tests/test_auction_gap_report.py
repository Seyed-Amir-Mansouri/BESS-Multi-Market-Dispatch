import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from experiments.auction_gap_diagnostic import CASES
from experiments.auction_gap_report import assemble, forecast_reliability


class AuctionGapReportTest(unittest.TestCase):
    def fixtures(self, folder):
        root, reference = Path(folder) / "diagnostic", Path(folder) / "reference"
        dates = pd.date_range("2025-11-01", "2026-10-31").strftime("%Y-%m-%d")
        for label, days in (("first", dates[:182]), ("second", dates[182:])):
            path = root / label
            path.mkdir(parents=True)
            frame = pd.DataFrame({"date": days, "strategy_eur": 1., "opening_soc_mwh": 20.,
                                  "closing_soc_mwh": 20., "recovery_start": 91, "verified": True})
            for case in (*CASES, "free_day_ahead"):
                frame[f"{case}_feasible_eur"] = 2.
                frame[f"{case}_upper_eur"] = 3.
            frame.to_csv(path / "daily.csv", index=False)
            (path / "manifest.json").write_text(json.dumps({"start": days[0], "end": days[-1],
                "seconds": 1., "code": {}, "baseline_sha256": "baseline", "inputs": {"market": "original"}}))
            (path / "report.json").write_text(json.dumps({"days": len(days)}))
            (reference / label).mkdir(parents=True)
            pd.DataFrame({"mode": "auctions", "strategy_eur": frame.strategy_eur}).to_csv(reference / label / "daily.csv", index=False)
        return root, reference

    def test_merge_requires_a_complete_shared_calendar_and_preserves_totals(self):
        with TemporaryDirectory() as folder:
            root, reference = self.fixtures(folder)
            with patch("experiments.auction_gap_report.BLOCKS", ("first", "second")), patch("experiments.auction_gap_report.ROOT", reference):
                daily, summary, _, _ = assemble(root)
            self.assertEqual(len(daily), 365)
            self.assertEqual(summary.iloc[0].strategy_eur, 365.)
            self.assertEqual(summary.iloc[0].free_all_auctions_upper_eur, 1095.)

    def test_merge_rejects_mixed_market_inputs(self):
        with TemporaryDirectory() as folder:
            root, reference = self.fixtures(folder)
            path = root / "second" / "manifest.json"
            document = json.loads(path.read_text())
            document["inputs"]["market"] = "revised"
            path.write_text(json.dumps(document))
            with patch("experiments.auction_gap_report.BLOCKS", ("first", "second")), patch("experiments.auction_gap_report.ROOT", reference):
                with self.assertRaisesRegex(ValueError, "share settings"):
                    assemble(root)

    def test_verified_prefix_can_be_completed_with_a_different_solve_time(self):
        with TemporaryDirectory() as folder:
            root, reference = self.fixtures(folder)
            path = root / "first" / "manifest.json"
            document = json.loads(path.read_text())
            document.update(end="2026-10-31", seconds=15.)
            path.write_text(json.dumps(document))
            with patch("experiments.auction_gap_report.BLOCKS", ("first", "second")), patch("experiments.auction_gap_report.ROOT", reference):
                daily, _, _, _ = assemble(root)
            self.assertEqual(len(daily), 365)
            provenance = json.loads((root / "manifest.json").read_text())
            self.assertEqual(provenance["blocks"]["first"]["seconds_per_solve"], 15.)
            self.assertEqual(provenance["blocks"]["second"]["seconds_per_solve"], 1.)

    def test_price_coverage_uses_the_default_forecast_without_other_strategies(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            pd.DataFrame({"date": ["2026-08-01"] * 3,
                          "strategy": ["Median forecast", "Median forecast", "Other"],
                          "price_eur_mwh": [5., 20., 1000.], "q10": [0.] * 3,
                          "q50": [5.] * 3, "q90": [10.] * 3}).to_csv(path / "dispatch.csv", index=False)
            result = forecast_reliability(path, path)
            self.assertEqual(result.iloc[0].quarters, 2)
            self.assertEqual(result.iloc[0].q10_q90_coverage_percent, 50.)


if __name__ == "__main__":
    unittest.main()
