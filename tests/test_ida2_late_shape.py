import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.ida2_late_shape import BLOCKS, MAX_CORRECTION, POLICIES, design_blocks, fit_before, late_paths
from experiments.ida2_late_shape_attribution import POLICIES as PROBES, outcome_paths


class Ida2LateShapeTests(unittest.TestCase):
    def test_shape_transfer_keeps_the_two_hour_mean_and_leaves_unobserved_blocks_alone(self):
        forecasts = np.full((96, 9), 80.)
        spread = np.r_[np.zeros(80), [30., -30.] * 4, np.full(8, np.nan)]
        rows = pd.DataFrame({"quarter": np.arange(96), "da_price": 80., "ida1_known_spread": spread})
        blocks = design_blocks(rows, forecasts)
        paths = late_paths(pd.Timestamp("2026-03-01"), blocks, forecasts, POLICIES[0], None, 32)
        self.assertEqual(list(blocks), [0])
        np.testing.assert_array_equal(paths[0, :80], forecasts[:80, 4])
        np.testing.assert_array_equal(paths[0, 88:], forecasts[88:, 4])
        self.assertAlmostEqual(paths[0, 80:88].mean(), 80.)
        self.assertAlmostEqual(np.abs(paths[0, 80:88] - 80.).max(), MAX_CORRECTION)

    def test_scenario_draw_keeps_the_two_blocks_from_the_same_historical_day(self):
        forecasts = np.full((96, 9), 50.)
        blocks = {i: (periods, np.zeros((8, 4))) for i, periods in enumerate(BLOCKS)}
        errors = np.arange(12)[:, None] * np.repeat([1., 3.], 8)
        model = {"coefficients": [0.] * 4, "joint_late_errors": errors.tolist()}
        paths = late_paths(pd.Timestamp("2026-03-01"), blocks, forecasts, POLICIES[2], model, 32)
        self.assertEqual(paths.shape, (32, 96))
        np.testing.assert_allclose(paths[:, 88:96] - 50., 3. * (paths[:, 80:88] - 50.))
        np.testing.assert_array_equal(paths[:, :80], np.full((32, 80), 50.))

    def test_training_excludes_a_result_issued_at_the_current_gate(self):
        deliveries = pd.date_range("2026-02-01", periods=14)
        decision = pd.Timestamp("2026-03-01")
        gate = pd.Timestamp(Market.IDA2.auction_gate(decision.date()))
        design = np.arange(32, dtype=float).reshape(8, 4)
        records = [(day, 0, day.tz_localize("UTC"), design, np.linspace(0., 4., 8)) for day in deliveries]
        fit = fit_before(records, decision)
        delayed = (deliveries[-1] + pd.Timedelta(days=1), 0, gate, design, np.linspace(-100., 100., 8))
        self.assertEqual(fit_before([*records, delayed], decision), fit)

    def test_outcome_probe_separates_the_mean_and_relative_quarter_prices(self):
        forecasts = np.full((96, 9), 60.)
        rows = pd.DataFrame({"quarter": np.arange(96), "da_price": 60., "ida1_known_spread": 0.,
                             "ida_status": "cleared", "ida_published_at": pd.Timestamp("2026-03-01T22:00Z"),
                             "ida_price": np.r_[np.full(80, 60.), [40., 50.] * 4, np.full(8, 90.)]})
        rows.loc[95, "ida_published_at"] = pd.NaT
        paths, covered = outcome_paths((rows, forecasts, None))
        self.assertEqual(covered, 8)
        expected = ([55., 65.] * 4, [45.] * 8, [40., 50.] * 4)
        for label, block in zip(PROBES, expected, strict=True):
            np.testing.assert_array_equal(paths[label][80:88], block)
            np.testing.assert_array_equal(paths[label][88:], np.full(8, 60.))
