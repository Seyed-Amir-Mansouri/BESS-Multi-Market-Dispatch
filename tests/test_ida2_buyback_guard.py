import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from experiments.ida2_buyback_guard import LATER, ROOT, buyback_orders, portfolio_value, sell_weights
from experiments.ida2_charge_trace import trace


class Ida2BuybackGuardTests(unittest.TestCase):
    def setUp(self):
        self.study = SimpleNamespace(costs=TradingCosts(), auction=AuctionAssumptions(opposing_volume_share=.01))
        self.battery = Battery()
        self.nominal = np.array([1., 0., 0., 0.])
        self.anchor = np.full(4, 50.)
        self.premium = (30., 10.)
        self.depth = np.ones((2, 2, 2)) * 1000.

    def test_selects_an_affordable_buy_limited_by_charge_that_needs_replacing(self):
        pool = AuctionScenarios(np.array([[40., 100.], [45., 100.]]), self.depth)
        purchase = buyback_orders(self.study, self.nominal, self.battery, 2, np.array([1, 2]),
                                  np.array([60., 120.]), np.array([1000., 1000.]), pool, self.anchor, self.premium)
        self.assertEqual(purchase[0], 0)
        self.assertGreater(purchase[1], 1.)
        self.assertLessEqual(purchase[1] * self.battery.charge_efficiency, 1. / self.battery.discharge_efficiency)

    def test_buyback_cannot_use_unavailable_volume(self):
        pool = AuctionScenarios(np.full((2, 2), 35.), np.zeros_like(self.depth))
        purchase = buyback_orders(self.study, self.nominal, self.battery, 2, np.array([1, 2]),
                                  np.full(2, 60.), np.full(2, 1000.), pool, self.anchor, self.premium)
        self.assertIsNone(purchase)

    def test_two_joint_paths_price_buyback_separately_and_keep_all_buy_weights_at_one(self):
        index = pd.date_range("2026-03-01", periods=4, freq="15min", tz="UTC")
        stage = pd.DataFrame({"da_price": self.anchor}, index=index), None, (None, self.premium, None)
        q = np.tile([30., 30., 40., 50., 55., 60., 65., 70., 75.], (2, 1))
        future = pd.DataFrame(index=index[1:3]), q, (np.full((2, 2), 1000.), None, None)
        paths = {ROOT: AuctionScenarios(np.full((2, 4), 80.), np.full((2, 4, 2), 1000.)),
                 LATER: AuctionScenarios(np.array([[30., 85.], [90., 85.]]), self.depth)}
        pool = AuctionScenarios(np.array([[35., 85.], [40., 85.]]), self.depth)
        args = (self.study, np.zeros(4), self.battery, 2, stage, future, paths)
        bid, limits = np.array([4., 0., 0., 0.]), np.array([65., np.nan, np.nan, np.nan])
        base, gap, _ = portfolio_value(*args, None, bid, limits)
        revised, gap_after, filled = portfolio_value(*args, pool, bid, limits)
        self.assertEqual(filled, 1)
        self.assertGreater(revised[0], base[0])
        self.assertAlmostEqual(revised[1], base[1])
        self.assertLess(gap_after[0], gap[0])
        self.assertAlmostEqual(gap_after[1], gap[1])
        np.testing.assert_array_equal(sell_weights(np.array([1., -2., 0., 3.]), .5), [.5, 1., 1., .5])

    def test_trace_distinguishes_stored_charge_from_traded_and_recovered_energy(self):
        zeros = np.zeros(3)
        schedule = pd.DataFrame({"exported_mwh": zeros, "imported_mwh": zeros})
        fields = ("da_trade_eur", "da_revenue_tax_eur", "ida1_bid_mw", "ida1_limit_eur_mwh", "ida1_price_eur_mwh",
                  "ida1_filled_mwh", "ida1_trade_eur", "ida1_fee_eur", "ida1_revenue_tax_eur", "ida2_fee_eur",
                  "ida2_revenue_tax_eur", "ida3_fee_eur", "ida3_revenue_tax_eur", "final_import_fee_eur",
                  "grid_charge_eur", "energy_tax_eur", "wear_eur")
        replay = pd.DataFrame(dict.fromkeys(fields, zeros)).assign(
            delivery_utc=pd.date_range("2026-03-01", periods=3, freq="15min", tz="UTC"),
            ida2_filled_mwh=[.9025, 0., 0.], ida3_filled_mwh=[0., -.4, 0.], deviation_mwh=[0., 0., -.6],
            ida2_trade_eur=[90.25, 0., 0.], ida3_trade_eur=[0., -20., 0.], imbalance_eur=[0., 0., -48.],
            net_eur=[90.25, -20., -48.])
        observed = trace(schedule, replay, self.battery)
        self.assertAlmostEqual(observed["target_gap_after_ida2_mwh"], .95)
        self.assertAlmostEqual(observed["ida3_change_in_stored_charge_mwh"], .38)
        self.assertAlmostEqual(observed["delivery_change_in_stored_charge_mwh"], .57)
        self.assertAlmostEqual(observed["net_eur"], 22.25)
