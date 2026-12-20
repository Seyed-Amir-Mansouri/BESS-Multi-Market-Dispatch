from unittest import TestCase

import numpy as np
import pandas as pd

from experiments import multistage_refinement as trial
from experiments import multistage_results as report
from experiments import recovery_coord_plan as policy
from experiments.multistage_history import Values


class RiskAdjustmentTests(TestCase):
    def setUp(self):
        self.plan = np.zeros(96)
        self.paths = np.zeros((8, 96, 2))

    def test_equal_average_prefers_stable_payments(self):
        self.paths[:, 5, 0] = 2.
        self.paths[:4, 6, 0] = 4.
        values = Values(None, None, self.paths.mean(axis=0), None, None, None, self.paths)
        adjusted = trial.discount(values)
        self.assertEqual(adjusted.service[5, 0], 2.)
        self.assertLess(adjusted.service[6, 0], 2.)
        self.assertEqual(values.service[6, 0], 2.)

    def test_opposite_historical_shocks_diversify_without_netting_energy(self):
        self.paths[:4, 3, 0] = 5.
        self.paths[4:, 8, 0] = 5.
        endpoints = (5., 5.)
        bids = trial.diversified(self.plan, endpoints, self.paths)
        self.assertEqual(bids.sum(), 19)
        self.assertLessEqual(abs(bids[3, 0]-bids[8, 0]), 1)
        policy.free(self.plan, endpoints, bids)
        empty = trial.diversified(self.plan, (0., 0.), self.paths)
        self.assertEqual(empty.sum(), 0)

    def test_declines_loss_and_protects_closing_quarters(self):
        self.paths[:, :91] = -1.
        self.paths[:, 91:] = 99.
        self.assertEqual(trial.diversified(self.plan, (20., 20.), self.paths).sum(), 0)
        with self.assertRaises(ValueError):
            trial.diversified(self.plan, (20., 20.), self.paths[:1])

    def test_no_capture_for_unmatched_market_rights(self):
        labels = ["2026-03-01", "2026-04-04"]
        keys = report.evidence.CASH+report.PHYSICAL+["net_eur"]
        df = pd.DataFrame(1., index=labels, columns=keys)
        info = report.summary(df, df)
        self.assertNotIn("upper_eur", info)
        with self.assertRaises(ValueError):
            report.summary(df, df.iloc[::-1])
        bounds = pd.DataFrame(dict(lower_eur=[2., 2.], upper_eur=[4., 4.]), index=labels)
        valid = report.summary(df, df, bounds)
        self.assertEqual(valid["capture_min_pct"], 25.)
        self.assertEqual(valid["capture_max_pct"], 50.)
        with self.assertRaises(ValueError):
            report.summary(df, df, bounds.iloc[::-1])
