import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery
from bess_optimizer.market import Market
from experiments.recovery_budget_study import BudgetStudy, verify_independent_fills, verify_physical


class RecoveryBudgetTest(unittest.TestCase):
    def test_larger_budget_retains_worst_independent_fill_and_power_limits(self):
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        zero = np.zeros(8)
        offered = zero.copy()
        offered[0], offered[1] = -12., 12.
        # A balanced expected round trip still creates a 3 MWh one-sided exposure.
        with self.assertRaisesRegex(RuntimeError, "recovery budget"):
            verify_independent_fills(zero, offered, battery, 6, 2.)
        verify_independent_fills(zero, offered, battery, 6, 4.)
        offered[0] = -24.
        with self.assertRaises(RuntimeError):
            verify_independent_fills(zero, offered, battery, 6, 6.)

    def test_larger_tolerance_does_not_override_physical_recovery_reachability(self):
        battery = Battery(import_mw=1., export_mw=1., charge_efficiency=1., discharge_efficiency=1.)
        zero = np.zeros(8)
        offered = -np.ones(8)
        with self.assertRaisesRegex(RuntimeError, "recovery window"):
            verify_independent_fills(zero, offered, battery, 7, 6.)

    def test_reserve_replay_keeps_two_mwh_and_ida1_policy_is_explicit(self):
        study = BudgetStudy({}, None, None, None, {"risk_weight": .1}, 6.)
        day = pd.Timestamp("2026-08-01")
        battery = Battery()
        expected = SimpleNamespace()
        with patch("experiments.recovery_budget_study.replay_day", return_value=(expected, [])) as replay:
            self.assertIs(study.replay(day, None, battery), expected)
            self.assertEqual(replay.call_args.args[11], 6.)
            self.assertEqual(set(replay.call_args.kwargs["auction_order_policies"]), {Market.IDA1})
            study.replay(day, None, battery, reserve=object())
            self.assertEqual(replay.call_args.args[11], 2.)

    def test_final_charge_must_be_restored_even_when_a_larger_budget_was_used(self):
        actual = pd.DataFrame({"exported_mwh": [0., 0.], "imported_mwh": [0., 0.],
                               "soc_mwh": [20., 19.], "deviation_mwh": [0., 0.]})
        with self.assertRaisesRegex(RuntimeError, "closing charge"):
            verify_physical(actual, Battery(), 1)


if __name__ == "__main__":
    unittest.main()
