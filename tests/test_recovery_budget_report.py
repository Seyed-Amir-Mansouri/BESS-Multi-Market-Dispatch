import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.recovery_budget_report import collect, summarize, tail_mean


class RecoveryBudgetReportTest(unittest.TestCase):
    def frame(self):
        rows = []
        for budget, profits in ((2., [100., -20.]), (4., [102., -19.]), (6., [103., -25.])):
            for date, net in zip(("2026-07-01", "2026-07-02"), profits):
                rows.append({"date": date, "budget_mwh": budget, "export_first": False, "mode": "auctions",
                    "net_eur": net, "cash_DA": 1., "cash_IDA1": 0., "cash_IDA2": net - 1.,
                    "opening_soc_mwh": 20., "closing_soc_mwh": 20., "verified": True,
                    "corrective_mwh": 1., "discharged_mwh": 1., "auction_turnover_mwh": 1., "seconds": 1.})
        return pd.DataFrame(rows)

    def test_tail_uses_the_fractional_worst_tenth_without_rounding_up_the_day_count(self):
        self.assertAlmostEqual(tail_mean([-100., -50.] + [10.] * 13), (-100. - 25.) / 1.5)

    def test_actual_profit_gain_and_downside_are_compared_on_paired_dates(self):
        summary, _ = summarize(self.frame())
        four = summary.loc[summary.budget_mwh.eq(4.)].iloc[0]
        six = summary.loc[summary.budget_mwh.eq(6.)].iloc[0]
        self.assertEqual(four.gain_eur, 3.)
        self.assertEqual(four.gain_percent, 3.75)
        self.assertEqual(four.worst_decile_eur, -19.)
        self.assertEqual(six.gain_eur, -2.)
        self.assertEqual(six.worse_days_vs_control, 1)

    def fixture(self, folder):
        root = Path(folder)
        block = root / "auctions" / "july"
        block.mkdir(parents=True)
        self.frame().to_csv(block / "daily.csv", index=False)
        plan = root / "plan.json"
        plan.write_text("{}")
        (block / "manifest.json").write_text(json.dumps({"start": "2026-07-01", "end": "2026-07-02",
            "mode": "auctions", "code": {}, "plan_sha256": fingerprint(plan)}))
        return root, block, plan

    def test_complete_calendar_and_fixed_early_market_cash_are_required(self):
        with TemporaryDirectory() as folder:
            root, block, plan = self.fixture(folder)
            with patch("experiments.recovery_budget_report.PLAN", plan):
                data, _ = collect(root, "auctions", "2026-07-01", "2026-07-02")
                self.assertEqual(len(data), 6)
                changed = pd.read_csv(block / "daily.csv")
                changed.loc[changed.budget_mwh.eq(6.), "cash_IDA1"] = 1.
                changed.loc[changed.budget_mwh.eq(6.), "cash_IDA2"] -= 1.
                changed.to_csv(block / "daily.csv", index=False)
                with self.assertRaisesRegex(ValueError, "fixed DA or IDA1"):
                    collect(root, "auctions", "2026-07-01", "2026-07-02")

    def test_unregistered_budget_is_rejected(self):
        with TemporaryDirectory() as folder:
            root, block, plan = self.fixture(folder)
            data = pd.read_csv(block / "daily.csv")
            extra = data.loc[data.budget_mwh.eq(6.)].assign(budget_mwh=8.)
            pd.concat([data, extra]).to_csv(block / "daily.csv", index=False)
            with patch("experiments.recovery_budget_report.PLAN", plan):
                with self.assertRaisesRegex(ValueError, "unregistered"):
                    collect(root, "auctions", "2026-07-01", "2026-07-02")


if __name__ == "__main__":
    unittest.main()
