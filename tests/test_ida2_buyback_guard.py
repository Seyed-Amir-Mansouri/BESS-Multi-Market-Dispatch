import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios, auction_quote_limits
from experiments.ida2_buyback_guard import (
    LATER, ROOT, buyback_orders, earlier_buyback_shift, move_or_trim_order, portfolio_value, sell_weights,
)
from experiments.ida2_buyback_price_screen import implied_buy_acceptance
from experiments.ida2_charge_trace import charge_coverage, single_contract_buyback, trace


class Ida2BuybackGuardTests(unittest.TestCase):
    def setUp(self):
        self.study = SimpleNamespace(costs=TradingCosts(), auction=AuctionAssumptions(opposing_volume_share=.01),
                                     settings={"risk_weight": .1})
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
        base, gap, _, original_recovery = portfolio_value(*args, None, bid, limits)
        revised, gap_after, filled, chosen_recovery = portfolio_value(*args, pool, bid, limits)
        self.assertEqual(filled, 1)
        self.assertGreater(revised[0], base[0])
        self.assertAlmostEqual(revised[1], base[1])
        self.assertLess(gap_after[0], gap[0])
        self.assertAlmostEqual(gap_after[1], gap[1])
        self.assertLess(chosen_recovery, original_recovery)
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

    def test_coverage_respects_a_full_charge_later_in_the_schedule(self):
        battery = Battery(usable_mwh=4., initial_soc_mwh=3., terminal_soc_mwh=4.,
                          charge_efficiency=1., discharge_efficiency=1.)
        committed = np.array([0., -1., 1., 0.])
        self.assertAlmostEqual(charge_coverage(committed, np.array([1., 0., 0., 0.]), battery, 3), 0.)
        self.assertAlmostEqual(charge_coverage(committed, np.array([1., 0., .6, .9]), battery, 3), 1.)

    def test_conditional_repair_uses_the_original_quote_and_recovery_cost(self):
        cap = np.array([0., 1.5, 1.5, 0.])
        quotes = np.array([np.nan, 40., 100., np.nan])
        prices = np.array([np.nan, 41., 60., np.nan])
        supply = np.array([0., 1000., 1000., 0.])
        buyback = np.array([np.nan, np.nan, 75., 80.])
        release = np.full(4, 50.)
        actual = single_contract_buyback(self.study, self.nominal, self.battery, 2, cap, quotes, prices, supply, buyback, release)
        self.assertEqual(actual["best_single_period"], 2)
        self.assertAlmostEqual(actual["best_single_buy_mwh"], 1.1)
        self.assertGreater(actual["best_single_gain_eur"], 0.)
        cheaper_recovery = np.array([np.nan, np.nan, 5., 8.])
        actual = single_contract_buyback(self.study, self.nominal, self.battery, 2, cap, quotes, prices, supply,
                                         cheaper_recovery, release)
        self.assertIsNone(actual["best_single_period"])

    def test_buy_acceptance_at_a_fixed_quote_falls_when_the_price_forecast_rises(self):
        quote = np.array([45., 45., 45.])
        prices = np.vstack((np.arange(5., 95., 10.), np.full(9, 45.), np.full(9, 70.)))
        original = implied_buy_acceptance(quote, prices)
        higher = implied_buy_acceptance(quote, prices + 10.)
        np.testing.assert_allclose(original, [.5, .5, 0.])
        np.testing.assert_allclose(higher, [.25, 0., 0.])

    def test_buyback_scenarios_only_use_observed_evening_quarters(self):
        index = pd.date_range("2026-03-01 20:30", periods=4, freq="15min", tz="UTC")
        rows = pd.DataFrame({"quarter": [79, 80, 81]}, index=index[1:])
        quotes = np.full((3, 9), 40.)
        snapshot = index, np.array([60., 55., 50., 70.]), np.ones(4), np.array([1, 2])
        np.testing.assert_allclose(earlier_buyback_shift((rows, quotes, None), snapshot), [0., 7.5, 0.])

    def test_move_selects_the_standard_quote_in_a_cheaper_nearby_quarter(self):
        timeline = pd.date_range("2026-03-01 00:00", periods=96, freq="15min", tz="Europe/Madrid").tz_convert("UTC")
        estimates = np.full((96, 9), 50.)
        book = np.full((96, 2), 400.)
        stage = pd.DataFrame({"da_price": 50.}, index=timeline), estimates, (book, self.premium, None)
        future = pd.DataFrame(index=timeline[48:]), None, None
        prices = np.full((2, 96), 50.)
        prices[:, [1, 3, 8, 20]] = [38., -10., 100., -90.]
        paths = {ROOT: AuctionScenarios(prices, np.broadcast_to(book, (2, *book.shape)))}
        buy, sell = auction_quote_limits(estimates, self.study.auction)
        bid, limits = np.zeros(96), np.full(96, np.nan)
        bid[[1, 8]], limits[[1, 8]] = [-4., 4.], [buy[1], sell[8]]
        (revised, quotes), audit = move_or_trim_order(self.study, timeline, np.zeros(96), self.battery, stage, future,
                                                    paths, None, bid, limits)
        self.assertEqual(audit["choice"], "move")
        np.testing.assert_array_equal(np.flatnonzero(revised), [3, 8])
        np.testing.assert_array_equal(revised[[3, 8]], [-4., 4.])
        np.testing.assert_array_equal(quotes[[3, 8]], [buy[3], sell[8]])
        self.assertGreater(audit["forecast_gain_eur"], 45.)
        self.assertAlmostEqual(audit["selected_recovery_mwh"], audit["reference_recovery_mwh"])
