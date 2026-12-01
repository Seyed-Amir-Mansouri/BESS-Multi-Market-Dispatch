import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, settled_position_value
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from bess_optimizer.market import Market
from experiments.ida2_recovery_search import batch_value, choose_order


class Ida2RecoverySearchTests(unittest.TestCase):
    def test_batch_settlement_matches_per_path_ordinary_recovery_with_metered_costs(self):
        study = SimpleNamespace(auction=AuctionAssumptions(), solver=("test", None), settings={"risk_weight": 0.},
                                costs=TradingCosts(import_eur_mwh=.5, export_eur_mwh=.75, revenue_tax_fraction=.049))
        battery = Battery()
        position = np.array([-.5, 0., 0., .45])
        quotes = (np.full(4, 55.), np.full(4, 45.))
        anchor, premium = np.full(4, 50.), (20., 15.)
        prices = np.array([[30., 80., 50., 50.], [60., 80., 50., 50.]])
        paths = AuctionScenarios(prices, np.full((2, 4, 2), 1000.))
        offer = np.array([-4., 3., 0., 0.])
        limits = np.array([55., 45., np.nan, np.nan])
        mwh, cash = project_joint_fills(Market.IDA2, np.arange(4), offer, limits, paths, study.costs, study.auction)
        expected = cash + np.array([settled_position_value(position + row, study, battery, 2, anchor, premium) for row in mwh])
        predicted, _ = batch_value(study, position, battery, 2, anchor, premium, quotes, paths, offer[None, :])
        self.assertAlmostEqual(predicted[0], expected.mean())

    def test_search_can_add_a_profitable_trade_pair_without_expected_large_recovery(self):
        timeline = pd.date_range("2026-03-01", periods=96, freq="15min", tz="UTC")
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=TradingCosts(), solver=("test", None),
                                settings={"risk_weight": .1})
        battery = Battery()
        estimates = np.full((96, 9), 50.)
        book = np.zeros((96, 2))
        book[3, 0], book[50, 1] = 1000., 1000.
        rows = pd.DataFrame({"da_price": 50., "quarter": np.arange(96)}, index=timeline)
        stage = rows, estimates, (book, (20., 20.), None)
        prices = np.full((2, len(timeline)), 50.)
        prices[:, 3], prices[:, 50] = 10., 120.
        paths = AuctionScenarios(prices, np.broadcast_to(book, (2, *book.shape)))
        position = np.zeros(96)
        (order, _), audit = choose_order(study, timeline, position, battery, stage, paths,
                                        position.copy(), np.full(96, np.nan))
        self.assertEqual(audit["action"], "revise")
        self.assertEqual(np.flatnonzero(order).tolist(), [3, 50])
        _, volume = batch_value(study, position, battery, recovery_index(timeline), np.full(96, 50.), (20., 20.),
                                (np.full(96, 55.), np.full(96, 45.)), paths, order[None, :])
        self.assertLessEqual(volume[0], .05)
