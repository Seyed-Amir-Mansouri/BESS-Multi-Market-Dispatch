from unittest import TestCase

import numpy as np
import pandas as pd

from experiments.recovery_results import FIELDS, PHYSICAL, summary, uncertainty
from experiments.recovery_rolling import check_lock


class RecoveryReporting(TestCase):
    def test_hash_lock_covers_recovery_and_excluded_trials(self):
        lock = check_lock()
        self.assertEqual(lock["rolling_days"], 109)
        self.assertEqual(lock["candidate_for_checks"], "distributed recovery on A")
        self.assertEqual(set(lock["rejected_design_policies"]), {"coord-original", "coord-revised"})

    def test_tail_and_incremental_penalty(self):
        n = 11
        d = pd.DataFrame({key: np.zeros(n) for key in [*FIELDS, *PHYSICAL, "seconds"]})
        d["branch"], d["scenario"] = "mock", "base"
        d["date"] = pd.date_range("2026-03-26", periods=n).strftime("%Y-%m-%d")
        d["month"] = d.date.str[:7]
        d["net_eur"] = np.arange(n)+10.
        d["A_gain"] = np.r_[-2., np.ones(n-1)]
        d["C_gain"] = 0.
        d["A_activation_delta"] = np.r_[1., -1., np.zeros(n-2)]
        result = summary(d, "illustration").iloc[0]
        self.assertAlmostEqual(result.gain, 8.)
        self.assertAlmostEqual(result.gain_percent, 800./157)
        self.assertAlmostEqual(result.worst_decile, 10.5)
        self.assertAlmostEqual(result.excluding_best, 3.)
        self.assertAlmostEqual(result.stress, 8.)
        self.assertAlmostEqual(result.adverse_only, -2.)
        self.assertEqual(result.positive, 2)
        self.assertEqual(result.losses, 1)

    def test_blocks_reproduce_constant_paired_returns(self):
        np.testing.assert_array_equal(uncertainty(np.full(109, 2.)), [218., 218.])
