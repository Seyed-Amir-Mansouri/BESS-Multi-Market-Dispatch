import unittest
from itertools import product

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.overnight_target_study import TOLERANCE_MWH
from bess_optimizer.reserve_commitment import ReserveCommitment
from experiments.afrr_ida1_comparison import paired_results
from experiments.linked_afrr_pilot import pending_capacity


class AfrrIda1ComparisonTests(unittest.TestCase):
    def test_one_unverified_clearing_excludes_the_day_for_both_policies(self):
        rows = [
            {"date": date, "export_first": order, "ida1_enabled": enabled, "net_eur": 100. if enabled else 130.,
             "status": "unverified clearing" if date == "2026-11-13" and enabled else "position unconfirmed"}
            for date in ("2026-11-13", "2026-11-14") for order in (True, False) for enabled in (True, False)
        ]
        matched, paired, unmatched = paired_results(pd.DataFrame(rows))
        self.assertEqual(unmatched, ["2026-11-13"])
        self.assertEqual(matched["date"].unique().tolist(), ["2026-11-14"])
        self.assertEqual(paired["change_without_ida1_eur"].tolist(), [30., 30.])

    def test_missing_policy_result_stops_comparison(self):
        frame = pd.DataFrame([{"date": "2026-11-13", "export_first": True, "ida1_enabled": True, "net_eur": 100.,
                               "status": "awarded"}])
        with self.assertRaisesRegex(ValueError, "all policies"):
            paired_results(frame)

    def test_pending_capacity_protects_independent_partial_fills(self):
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        position = np.array([-.75, .75, 0., 0., 0., 0., 0., 0., 0.])
        bids = np.array([1., -1., 1., 0., 0., 0., 0., 0., 0.])
        hours = np.full(len(position), .25)
        weights = np.ones((len(position), 2))
        duty = np.full_like(weights, .1)
        up, down, _, _ = pending_capacity(position, bids, weights, battery, make_solver("highs"), duty)
        self.assertGreater(up.sum() + down.sum(), 0)
        self.assertEqual(up[2] + down[2], 0)
        commitment = ReserveCommitment(up, down, 1, TOLERANCE_MWH, repeat_fractions=duty,
                                       combine_full_call=True, mode_specific_efficiency=True)
        for fills in product((0., .5, 1.), repeat=3):
            schedule = position.copy()
            schedule[:3] += bids[:3] * hours[:3] * fills
            self.assertTrue(commitment.baseline_is_feasible(schedule, hours, battery, 4, None))
