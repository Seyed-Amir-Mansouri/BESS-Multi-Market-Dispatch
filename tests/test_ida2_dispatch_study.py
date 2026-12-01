import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from bess_optimizer.dispatch import Battery
from bess_optimizer.ida1 import AuctionAssumptions, clear_bids
from experiments.ida2_dispatch_study import ida2_paths
from experiments.ida2_execution_calibration import QUARTERS, price_and_depth
from experiments.ida2_fill_stress import stressed_paths
from experiments.ida2_later_value import later_edge
from experiments.ida2_joint_planning import stage_opportunities
from experiments.ida2_market_prints import price_change, wide_price_snapshot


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

    def test_calibration_excludes_price_reports_at_the_bid_gate(self):
        day = pd.Timestamp("2026-03-20")
        gate = pd.Timestamp(Market.IDA2.auction_gate(day.date()))
        forecasts = np.tile(np.arange(9.) + 50., (96, 1))
        demand = np.full((96, 2), 20.)
        observed = [
            (day - pd.Timedelta(days=shift), gate - pd.Timedelta(days=shift - 1), np.zeros(8),
             np.full(96, .01 * shift), np.ones((96, 2)))
            for shift in range(2, 16)
        ]
        late = (day - pd.Timedelta(days=1), gate, np.zeros(8), np.full(96, -50.), np.zeros((96, 2)))

        def scenarios(history):
            return price_and_depth(day, gate, np.full(96, 54.), forecasts, demand, QUARTERS, history, 8)

        baseline, expected_audit = scenarios(observed)
        with_late, actual_audit = scenarios([*observed, late])
        self.assertEqual(expected_audit, actual_audit)
        np.testing.assert_array_equal(baseline.prices, with_late.prices)
        np.testing.assert_array_equal(baseline.opposing_volume_mw, with_late.opposing_volume_mw)

    def test_forward_edge_values_only_the_side_likely_to_trade(self):
        current = np.tile(np.arange(9.) + 60., (2, 1))
        later = current + np.array([[10.], [-10.]])
        depth = np.full((2, 2), 2.)
        scarce = np.array([[2., 0.], [2., 2.]])
        normal_edges = later_edge(current, later, depth, depth, .1, 20.)
        limited_edges = later_edge(current, later, depth, scarce, .1, 20.)
        self.assertGreater(normal_edges[0], 0.)
        self.assertLess(normal_edges[1], 0.)
        np.testing.assert_allclose(limited_edges, [0., normal_edges[1]])

    def test_print_adjustment_requires_a_matching_price_or_supported_neighbors(self):
        baseline = np.full(9, 20.)
        prints = np.full(9, 40.)
        depth = np.full(9, 1.)
        estimate = price_change(baseline, prints, depth, np.array([4]), smooth=True)
        self.assertGreater(estimate[4], 0.)
        np.testing.assert_array_equal(np.flatnonzero(estimate), [4])

        supported = price_change(baseline, prints, depth, np.array([3, 5]), smooth=True)
        self.assertGreater(supported[4], 0.)
        np.testing.assert_array_equal(supported[[0, -1]], [0., 0.])

    def test_four_hour_window_excludes_a_trade_at_the_cutoff(self):
        cutoff = pd.Timestamp("2026-03-19T20:55:00Z")
        stamps = np.array([(cutoff - pd.Timedelta(hours=5)).value,
                           (cutoff - pd.Timedelta(hours=3)).value, (cutoff - pd.Timedelta(hours=2)).value,
                           cutoff.value, (cutoff + pd.Timedelta(minutes=1)).value])
        tape = {0: (stamps, np.array([500., 40., 60., 1000., 2000.]), np.ones(5))}
        price, _, latest = wide_price_snapshot(tape, [cutoff + pd.Timedelta(hours=2)], cutoff)
        np.testing.assert_allclose(price, [50.])
        self.assertEqual(latest[0], cutoff - pd.Timedelta(hours=2))

    def test_scenario_cap_reproduces_the_shared_partial_fill_rule(self):
        periods = pd.DatetimeIndex([pd.Timestamp("2026-03-20T08:00:00Z")])
        forecasts = np.full((1, 9), 50.)
        auction = AuctionAssumptions()
        stage = pd.DataFrame(index=periods), forecasts, (np.full((1, 2), 100.), None, None)
        depth = np.array([[30., 100.]])
        capacity, factors = stage_opportunities(stage, periods, {(0, -1): (0, 10)}, np.array([55.]),
                                                 depth, Battery(20, 20, 40, 20), auction)
        settled = clear_bids(np.array([-1.]), np.array([55.]), np.array([55.]), depth[:, 1], depth[:, 0], .25, auction)
        self.assertAlmostEqual(capacity[0].buy_mwh, -settled[0])
        self.assertEqual(factors, {(0, -1): (.5, 3)})

    def test_downside_paths_include_buys_and_sales_filling_separately(self):
        auction = AuctionAssumptions()
        estimates = np.full((2, 9), 50.)
        scenario = stressed_paths(estimates, np.full((32, 2), 50.), auction)
        self.assertEqual(scenario.shape, (32, 2))
        buy = clear_bids(np.full(2, -1.), np.full(2, 55.), scenario[-2], np.full(2, 100.), np.full(2, 100.), .25, auction)
        sell = clear_bids(np.full(2, 1.), np.full(2, 45.), scenario[-2], np.full(2, 100.), np.full(2, 100.), .25, auction)
        np.testing.assert_array_equal(buy, [-.25, -.25])
        np.testing.assert_array_equal(sell, [0., 0.])
