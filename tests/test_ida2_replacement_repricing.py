import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments.ida2_replacement_repricing import BLEND, DISTRIBUTION, FIXED, MEAN, POLICIES, REGIME, half_response_paths, price_ensemble, price_variants


class IDA2ReplacementRepricingTests(unittest.TestCase):
    def test_blending_the_response_preserves_the_two_signed_settlement_cash_flows(self):
        value = half_response_paths(np.array([0.]), np.array([[.5]]), np.array([0.]), np.array([[-.5]]),
                                    np.array([[120.], [80.]]), np.array([[40.], [100.]]))
        np.testing.assert_array_equal(value, [[20., -5.]])

    def test_mean_distribution_blend_and_missing_history_share_the_correct_rate_shapes(self):
        fixed = np.array([[40., 70.]]), np.array([[55., 85.]])
        paths = np.array([[[60., 80.], [60., 90.]], [[10., 40.], [20., 60.]]])
        weights = np.array([.8, .2])
        variants = price_variants(fixed, (paths, weights))
        for i in range(2):
            np.testing.assert_array_equal(variants[FIXED][i], fixed[i])
            np.testing.assert_allclose(variants[MEAN][i], (weights @ paths[:, i])[None, :])
            np.testing.assert_array_equal(variants[DISTRIBUTION][i], paths[:, i])
            np.testing.assert_array_equal(variants[BLEND][i], (paths[:, i] + fixed[i]) / 2.)
        fallback = price_variants(fixed, None)
        for name in POLICIES:
            self.assertIs(fallback[name], fallback[FIXED])

    def test_settlement_archive_cannot_contribute_after_its_buffer(self):
        date = pd.Timestamp("2026-03-10")
        future = date - pd.Timedelta(days=2)
        from experiments import ida2_replacement_repricing as methods
        with patch.object(methods, "regime_ensembles", return_value=({REGIME: (np.zeros((1, 2, 8)), np.ones(1), future)}, [future])):
            with self.assertRaisesRegex(ValueError, "publication buffer"):
                price_ensemble(date, None, 0, None, None, None)


if __name__ == "__main__":
    unittest.main()
