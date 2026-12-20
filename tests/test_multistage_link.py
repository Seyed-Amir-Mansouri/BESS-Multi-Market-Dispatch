from datetime import date, timedelta
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_capacity as offers
from experiments import multistage_history as history
from experiments import multistage_link as linked
from experiments import multistage_replay as runner
from experiments import recovery_coord_plan as policy


class LinkedDispatchTests(TestCase):
    def setUp(self):
        self.day = date(2026, 2, 1)
        self.zero = np.zeros((96, 2))
        self.base = np.zeros(96)
        self.endpoints = np.array([20., 20.])
        self.full = self.zero+20
        self.x = policy.Forecast(self.endpoints, self.base, self.base+30., np.full((32, 96), 30.),
                                 self.zero+2., self.zero+.25)
        self.report = Market.DAY_AHEAD.auction_gate(self.day)
        self.historical = {self.day-timedelta(days=i): (
            self.report-timedelta(days=i-1), self.base+30, self.zero+2., self.zero+.15, self.zero+40,
            self.zero+40, [(self.report-timedelta(days=1), self.base+50), (self.report, self.base+60)])
            for i in range(-1, 21)}
        self.obs = history.trailing(self.historical, self.day)

    def test_calendar_lag_and_late_auction_issues(self):
        self.assertEqual(len(self.obs.dates), 14)
        self.assertEqual(max(self.obs.dates), self.day-timedelta(days=7))
        self.assertTrue(np.isnan(self.obs.auctions[:, 1]).all())
        self.assertTrue(np.isfinite(self.obs.auctions[:, 0]).all())
        # Future report revisions cannot affect decisions.
        for i in (-1, 0, 1, 6):
            self.historical[self.day-timedelta(days=i)] = None
        revised = history.trailing(self.historical, self.day)
        for before, after in zip(linked.nodes(self.x, self.day, self.obs), linked.nodes(self.x, self.day, revised)):
            for field in vars(before):
                np.testing.assert_array_equal(getattr(before, field), getattr(after, field))
        with self.assertRaises(ValueError):
            history.trailing({}, self.day)

    def test_insufficient_or_recent_history_never_used_for_nodes(self):
        with self.assertRaises(ValueError):
            linked.nodes(self.x, self.day-timedelta(days=1), self.obs)

    def test_auction_replenishment_and_no_activation_without_capacity(self):
        q = np.full((96, 2, 9), 100.)
        valued = history.estimates(self.day, self.obs, self.x.median, self.x.reserve, quantiles=q)
        np.testing.assert_array_equal(valued.acceptance, self.zero)
        np.testing.assert_array_equal(valued.service, self.zero)
        np.testing.assert_array_equal(valued.ida[1], self.zero)
        cheap = history.estimates(self.day, self.obs, self.x.median, self.x.reserve, close=np.array([30., 0.]))
        self.assertGreater(cheap.ida[0, 0, 0], valued.ida[0, 0, 0])
        self.assertGreater(cheap.service[0, 0], cheap.capacity[0, 0])

    def test_full_call_protection_beats_higher_ranking(self):
        bids = offers.allocate(self.base, self.endpoints, self.full, self.full)
        self.assertEqual(bids.sum(), 152)
        self.assertLessEqual(bids.sum(axis=1).max(), 20)
        self.assertFalse(bids[91:].any())
        with self.assertRaises(ValueError):
            offers.allocate(self.base, self.endpoints, self.full, self.full-.1)
        # One later empty state invalidates all earlier upward bids.
        plan = self.base.copy()
        plan[20:24] = 4.75
        bids = offers.allocate(plan, (20., 0.), self.full, self.full)
        self.assertFalse(bids[:, 0].any())
        policy.free(plan, (20., 0.), bids)

    def test_replan_uses_only_capacity_information(self):
        tape = dict(cap_forecast=np.ones((96, 2, 9)), da_price=self.x.median, pre_capacity=self.x.reserve,
                    endpoints=self.endpoints, close_mark=np.full((5, 2), 25.))
        receipt = afrr_capacity_times(self.day)[0]-timedelta(minutes=1)
        first = runner.capacity(self.day, tape, self.obs, self.base, self.full, receipt, "linked")
        tape.update(energy=self.full, activation=self.full, procurement=self.full,
                    quotes=self.full, mf_rate=self.full, ida2_price=self.base, imbalance=self.full)
        other = runner.capacity(self.day, tape, self.obs, self.base, self.full, receipt, "linked")
        for a, b in zip(first[:2], other[:2]):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(first[0].sum(), 0.)
        policy.free(self.base, self.endpoints, first[0])

    def test_unconfirmed_capacity_cannot_consume_template_or_forecast(self):
        for receipt in (pd.NaT, afrr_capacity_times(self.day)[0]):
            bids, _, info = runner.capacity(self.day, {}, None, None, None, receipt, "linked")
            self.assertFalse(bids.any())
            self.assertEqual(info["capacity_choice"], "unconfirmed")

    def test_tardy_or_failed_da_uses_verified_baseline(self):
        for value in (ValueError("solver"), (self.base, {})):
            with patch.object(linked, "optimize") as solve:
                if isinstance(value, ValueError):
                    solve.side_effect = value
                else:
                    solve.return_value = value
                plan, status = linked.decide(self.day, self.x, self.obs, .8, None, budget=0.)
            np.testing.assert_array_equal(plan, self.x.baseline)
            self.assertIn("signed fallback", status["da_status"])
        self.x.baseline[0] = 10.
        with self.assertRaises(ValueError):
            linked.decide(self.day, self.x, self.obs, .8, None)

    def test_late_capacity_decision_withheld(self):
        stamp = afrr_capacity_times(self.day)[0]-timedelta(minutes=5)
        tape = dict(cap_forecast=np.ones((96, 2, 9)), endpoints=self.endpoints, close_mark=np.ones((5, 2)))
        with patch.object(runner, "perf_counter", side_effect=[0., 1.5, 1.6]):
            bids, _, meta = runner.capacity(self.day, tape, self.obs, self.base, self.full, stamp, "protected-C")
        self.assertFalse(bids.any())
        self.assertEqual(meta["capacity_choice"], "deadline")
