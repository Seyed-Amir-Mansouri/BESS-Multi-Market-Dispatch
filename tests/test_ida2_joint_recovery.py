import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.auction_scenario_paths import JointAuctionHistory
from bess_optimizer.ida1 import AuctionAssumptions
from experiments.ida2_joint_recovery import LATER, RANK_POLICIES, ROOT, eligible_rows, matched_auction_paths, price_scores, rank_orders, sample_rows


class Ida2JointRecoveryTests(unittest.TestCase):
    def test_require_complete_settlement_and_auction_publication_strictly_before_gate(self):
        day = pd.Timestamp("2026-03-26")
        gate = pd.Timestamp(ROOT.auction_gate(day.date()))
        dates = pd.to_datetime(["2025-11-25", "2026-03-19", "2026-03-20", "2026-03-21", "2026-03-22", "2026-03-23",
                                "2026-03-24"])
        history = JointAuctionHistory(pd.DatetimeIndex([gate - pd.Timedelta(days=1)] * 4 + [gate] * 2 +
                                                        [gate - pd.Timedelta(minutes=1)]), np.zeros((7, 2)), {}, {})
        settlements = pd.DataFrame(index=dates.delete(1))
        eligible = eligible_rows(day, gate, dates, history, settlements)
        np.testing.assert_array_equal(eligible, [2, 3])
        np.testing.assert_array_equal(np.unique(sample_rows(history, eligible, np.zeros(2), gate)), [2, 3])

    def test_reconstruct_both_auctions_from_the_requested_historical_rows(self):
        timeline = pd.date_range("2026-03-25T18:00Z", periods=2, freq="15min")
        rows = pd.DataFrame({"quarter": [76, 77]}, index=timeline)
        estimate = np.tile(np.arange(9, dtype=float), (2, 1))
        root = rows, estimate, (np.full((2, 2), 100.), None, None)
        future = rows, estimate + 10., (np.full((2, 2), 200.), None, None)
        ranks = np.tile(np.array([[.25], [.75], [.50]]), (1, 96))
        volume = np.tile(np.array([1., 3., 2.])[:, None, None], (1, 96, 2))
        history = JointAuctionHistory(pd.DatetimeIndex([], tz="UTC"), np.zeros((3, 1)),
                                      {ROOT: ranks, LATER: ranks}, {ROOT: volume, LATER: volume})
        snapshot = timeline, np.zeros(2), np.zeros(2), np.array([], dtype=int)
        paths = matched_auction_paths(history, np.array([1, 0, 1]), root, future, snapshot)
        np.testing.assert_allclose(paths[ROOT].prices[:, 0], [5., 3., 5.])
        np.testing.assert_allclose(paths[LATER].prices[:, 0], [15., 13., 15.])
        np.testing.assert_allclose(paths[ROOT].opposing_volume_mw[:, 0, 0], [300., 100., 300.])
        np.testing.assert_allclose(paths[LATER].opposing_volume_mw[:, 0, 0], [600., 200., 600.])

    def test_matching_changes_payoff_without_changing_either_input_distribution(self):
        base = np.zeros(2), np.zeros((2, 1))
        proposed = np.zeros(2), np.array([[0.], [-1.]])
        up = np.zeros((2, 1))
        down = np.array([[100.], [-20.]])
        crossed, paired = price_scores(base, proposed, up, down, .1)
        self.assertAlmostEqual(crossed, -28.)
        self.assertAlmostEqual(paired, 9.)
        flipped, different_pair = price_scores(base, proposed, up, down[::-1], .1)
        self.assertAlmostEqual(flipped, crossed)
        self.assertAlmostEqual(different_pair, -55.)
        with self.assertRaisesRegex(ValueError, "matching recovery-price path"):
            price_scores(base, proposed, up[:1], down[:1], .1)

    def test_matched_prices_can_select_a_different_bid_with_equal_or_less_recovery(self):
        study = SimpleNamespace(auction=AuctionAssumptions(), settings={"risk_weight": .1})
        delivery = pd.date_range("2026-03-25T18:00Z", periods=2, freq="15min")
        stage = pd.DataFrame(index=delivery), np.full((2, 9), 50.), (np.ones((2, 2)), None, None)
        offered = np.array([4., 0.])
        limits = np.array([45., np.nan])
        trim = np.array([2., 0.]), limits
        move = np.array([0., 4.]), limits[::-1]
        menu = [("current", offered, limits), ("trim", *trim), ("move", *move)]
        up, down = np.zeros((2, 1)), np.array([[-100.], [20.]])
        base = np.zeros(2), np.array([[0.], [-1.]])
        outcomes = [base, (np.zeros(2), np.zeros((2, 1))), (np.full(2, 6.), base[1])]
        model = "experiments.ida2_joint_recovery"
        actions = []
        for policy in RANK_POLICIES:
            with patch(f"{model}.recovery_index", return_value=1), \
                 patch(f"{model}.matched_spread_prices", return_value=(up, down)), \
                 patch(f"{model}.order_menu", return_value=menu), \
                 patch(f"{model}.settlement_exposure", side_effect=outcomes):
                _, audit = rank_orders(study, delivery, None, None, stage, None, (None, None), (None, None), policy, offered, limits)
                actions.append(audit["choice"])
                self.assertLessEqual(audit["selected_recovery_mwh"], audit["reference_recovery_mwh"])
        self.assertEqual(actions, ["move", "trim"])
