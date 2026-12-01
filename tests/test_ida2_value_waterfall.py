import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.dispatch import Battery
from experiments.ida2_value_waterfall import PROBES, compare_values, resize_options, score_choices


class IDA2ValueWaterfallTests(unittest.TestCase):
    def test_each_probe_replaces_only_the_named_components(self):
        forecast = np.array([[10., -4., 1., 3.], [14., -4., 2., 4.]])
        conditional = np.array([[12., -5., 2., 4.], [12., -5., 2., 7.]])
        actual = np.array([12., -5., -4., 8.])
        np.testing.assert_array_equal(compare_values(forecast, conditional, actual),
                                      [[7., 10., 9., 13., 7., 11.], [12., 16., 9., 16., 10., 11.]])

    def test_forecast_selection_uses_scores_and_preserves_a_small_gain_threshold(self):
        date = "2026-03-01"
        candidates = pd.DataFrame([
            {"date": date, "order": 0, "action": "current", "settled_gain_eur": 0., **dict.fromkeys(PROBES, 0.)},
            {"date": date, "order": 1, "action": "trim", "settled_gain_eur": 10., **dict.fromkeys(PROBES, 1.), "all_known": 10.},
            {"date": date, "order": 2, "action": "move", "settled_gain_eur": -5., **dict.fromkeys(PROBES, -1.), "forecast_all": 4.},
        ])
        picks = score_choices(candidates).set_index("information")
        self.assertEqual(picks.loc["forecast_without_ida3", "action"], "current")
        self.assertEqual(picks.loc["forecast_all", "settled_gain_eur"], -5.)
        self.assertEqual(picks.loc["all_known", "action"], "trim")

    def test_resize_keeps_direction_and_respects_depth_and_independent_fills(self):
        timeline = pd.date_range("2026-03-01 00:00", periods=96, freq="15min", tz="Europe/Madrid")
        position = np.zeros(96)
        offered = np.zeros(96)
        offered[[85, 86, 87]] = [-.4, -.7, .6]
        caps = np.ones((2, 96))
        caps[1, 87] = .8
        battery = Battery()
        reference = tuple(np.rint(offered * 10).astype(int))
        options = list(resize_options(timeline, position, battery, offered, caps, {reference}))
        trim_only = list(resize_options(timeline, position, battery, offered, caps, {reference}, allow_increase=False))
        self.assertEqual({tuple(order) for _, order in trim_only},
                         {tuple(order) for name, order in options if name == "resize_down"})
        self.assertEqual({name for name, _ in options}, {"resize_down", "resize_up"})
        self.assertEqual(len(options), len({tuple(order) for _, order in options}))
        self.assertTrue(any(name == "resize_up" and order[87] == .8 for name, order in options))
        for _, order in options:
            self.assertTrue(np.all(order[offered == 0.] == 0.))
            self.assertTrue(np.all(order * offered >= 0.))
            self.assertTrue(np.all(-order <= caps[0]))
            self.assertTrue(np.all(order <= caps[1]))
            self.assertTrue(robust_portfolio(position, order, battery, recovery_index(timeline)))


if __name__ == "__main__":
    unittest.main()
