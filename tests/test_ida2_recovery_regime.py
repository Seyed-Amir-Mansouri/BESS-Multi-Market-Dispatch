import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from experiments.ida2_recovery_regime import AUCTION, REGIME, agreed_orders, recent_conditions, run
from experiments.ida2_recovery_risk import RECOVERY_QUARTERS
from experiments.ida2_recovery_signal import PUBLICATION_BUFFER_DAYS, SETTLEMENT


class IDA2RecoveryRegimeTests(unittest.TestCase):
    def test_recent_conditions_ignore_later_settlements_even_if_present_in_archive(self):
        dates = pd.date_range("2026-03-01", periods=30)
        columns = pd.MultiIndex.from_product([SETTLEMENT, RECOVERY_QUARTERS])
        prices = pd.DataFrame(0., index=dates, columns=columns)
        gate_day = dates[-2]
        cutoff = gate_day - pd.Timedelta(days=PUBLICATION_BUFFER_DAYS)
        prices.loc[cutoff + pd.Timedelta(days=1):] = -100.
        np.testing.assert_array_equal(recent_conditions(prices, dates).loc[gate_day], [0., 0., 0., 0.])
        prices.loc[cutoff] = -100.
        signed_up, signed_down, discounted_up, discounted_down = recent_conditions(prices, dates).loc[gate_day]
        self.assertLess(signed_up, 0.)
        self.assertLess(signed_down, 0.)
        self.assertGreater(discounted_up, 0.)
        self.assertGreater(discounted_down, 0.)

    def test_agreement_rejects_a_difference_in_limit_price(self):
        original = np.array([3., 0.]), np.array([50., np.nan])
        proposed = np.array([1.5, 0.]), np.array([50., np.nan])
        audit = {"choice": "trim", "forecast_gain_eur": 5., "reference_recovery_mwh": .1, "selected_recovery_mwh": .05}
        chosen, report = agreed_orders({AUCTION: (proposed, audit), REGIME: (proposed, {**audit, "forecast_gain_eur": 3.})}, original)
        self.assertIs(chosen, proposed)
        self.assertEqual(report["forecast_gain_eur"], 3.)
        other = proposed[0], np.array([51., np.nan])
        chosen, report = agreed_orders({AUCTION: (proposed, audit), REGIME: (other, audit)}, original)
        self.assertIs(chosen, original)
        self.assertTrue(report["rankings_disagree"])

    def test_reserved_dates_are_rejected_before_archive_access(self):
        args = SimpleNamespace(start="2026-12-01", end="2026-12-02", policies=(REGIME,), solver="gurobi")
        with self.assertRaisesRegex(ValueError, "frozen recovery rule"):
            run(args)


if __name__ == "__main__":
    unittest.main()
