import tempfile
import unittest
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_rule_report import benchmark_bounds


class AuctionRuleReportTest(unittest.TestCase):
    def test_linked_benchmark_checks_each_policy_with_the_same_inventory_price(self):
        dates = ["2026-11-01", "2026-11-02"]
        when = {"first": dates[0], "last": dates[1]}
        blocks = pd.DataFrame([{**when, "opening_soc_mwh": 20., "closing_soc_mwh": 20.,
                                "opening_mark_eur_mwh": 0., "closing_mark_eur_mwh": 10.,
                                "strategy_eur": 500., "hindsight_feasible_eur": 600., "priced_upper_eur": 900.}])
        policies = pd.DataFrame({"current": [220., 280.], "rule": [270., 360.]}, index=dates)
        base = policies[["current"]].rename(columns={"current": "net_eur"})
        control = pd.DataFrame({"opening_soc_mwh": [20., 10.], "closing_soc_mwh": [10., 20.]},
                               index=pd.to_datetime(dates))
        audit = {"market_inputs_sha256": {"auctions": "archive"}, "overnight_bounds_mwh": [10., 30.]}
        settings = {**when, "market_inputs_sha256": audit["market_inputs_sha256"], "bounds_mwh": [10., 30.]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "blocks.csv"
            blocks.to_csv(path, index=False)
            self.assertEqual(benchmark_bounds(path, settings, audit, base, control, policies), [600., 900.])
            policies.loc[dates[-1], "rule"] = 480.
            with self.assertRaisesRegex(ValueError, "priced hindsight bound excludes"):
                benchmark_bounds(path, settings, audit, base, control, policies)
