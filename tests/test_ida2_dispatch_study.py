import unittest

import numpy as np

from bess_optimizer.market import Market
from experiments.ida2_dispatch_study import ida2_paths


class Ida2DispatchStudyTests(unittest.TestCase):
    def test_scenario_width_changes_only_ida2(self):
        forecasts = np.zeros((2, 9))
        forecasts[:, 4] = [20., 60.]
        original = np.array([[10., 50.], [30., 80.]])

        def scenarios(market, width):
            return ida2_paths(market, None, None, None, forecasts, None, original, width=width)

        self.assertIs(scenarios(Market.IDA1, .5), original)
        self.assertIs(scenarios(Market.IDA3, .5), original)
        np.testing.assert_array_equal(scenarios(Market.IDA2, 0.), [[20., 60.]])
        np.testing.assert_array_equal(scenarios(Market.IDA2, .5), [[15., 55.], [25., 70.]])
