import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.ida2_print_trajectory import MAX_MOVE, POLICIES, fit_before, trade_movement, trajectory_shift


class Ida2PrintTrajectoryTests(unittest.TestCase):
    def test_price_motion_uses_only_two_covered_intervals_before_the_cutoff(self):
        cutoff = pd.Timestamp("2026-03-01T20:55Z")
        timeline = pd.date_range("2026-03-02", periods=2, freq="15min", tz="UTC")
        stamps = pd.DatetimeIndex([cutoff - pd.Timedelta(minutes=m) for m in (50, 40, 20, 10, 0, -5)]).as_unit("ns").asi8
        prices = np.array([45., 45., 60., 60., 300., 400.])
        depth = np.full(len(prices), 2.)
        tape = {0: (stamps, prices, depth), 1: (stamps[2:], prices[2:], depth[2:])}
        movement = trade_movement(tape, timeline, cutoff, np.array([52., 60.]))
        np.testing.assert_allclose(movement[0], [MAX_MOVE, 8., np.exp(-10. / 25.)])
        np.testing.assert_array_equal(movement[1], np.zeros(3))

    def test_unavailable_trend_keeps_the_existing_print_adjustment(self):
        previous = np.array([-3., 9.])
        state = previous, np.zeros((2, 4)), (np.array([9., -9.]), np.array([4., 7.]), np.zeros(2))
        for policy in POLICIES:
            np.testing.assert_array_equal(trajectory_shift(policy, state, None), previous)

    def test_model_excludes_an_earlier_delivery_result_released_at_the_decision_gate(self):
        date = pd.Timestamp("2026-04-04")
        gate = pd.Timestamp(Market.IDA2.auction_gate(date.date()))
        inputs = np.arange(8, dtype=float).reshape(2, 4)
        history = [(day, day.tz_localize("UTC"), np.array([81, 95]), inputs, np.ones(2))
                   for day in pd.date_range("2026-03-01", periods=15)]
        late = (pd.Timestamp("2026-03-17"), gate, np.array([81, 95]), inputs, np.ones(2) * 100.)
        self.assertEqual(fit_before([*history, late], date), fit_before(history, date))
