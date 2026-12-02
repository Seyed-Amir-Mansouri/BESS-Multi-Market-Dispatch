import unittest

import numpy as np
import pandas as pd

from experiments.ida2_recovery_quantile_replay import correlated_spreads


class IDA2RecoveryQuantileReplayTests(unittest.TestCase):
    def test_retains_joint_historical_ranks_across_price_columns(self):
        history = pd.DataFrame([[10., 40.], [20., 10.], [30., 20.], [40., 30.]])
        quantiles = np.array([[1., 2., 3.], [100., 200., 300.]])

        paths = correlated_spreads(history, quantiles)

        np.testing.assert_array_equal(np.argsort(paths, axis=0), np.argsort(history.to_numpy(), axis=0))
        self.assertTrue((paths >= quantiles[:, 0]).all())
        self.assertTrue((paths <= quantiles[:, -1]).all())


if __name__ == "__main__":
    unittest.main()
