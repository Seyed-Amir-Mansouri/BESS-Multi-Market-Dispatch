import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_stack import AuctionBidReview
from bess_optimizer.day_ahead_bid_review import DA_ACTIONS, day_ahead_candidates
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import AuctionAssumptions, scheduled_dispatch
from bess_optimizer.ida1_bid_review import IDA1_ACTIONS, ida1_candidates
from bess_optimizer.ida1_fill_guard import charge_risks, guarded_action, resize_orders
from bess_optimizer.market import Market


class EarlyAuctionReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_charge_guard_sees_one_sided_fills_with_balanced_offers(self):
        times = pd.date_range("2026-08-04", periods=2, freq="15min", tz="UTC")
        battery = Battery()
        old = np.zeros(2), np.full(2, np.nan)
        new = np.array([-3.8, 3.8]), np.array([45., 55.])
        prices = np.array([[40., 60.], [50., 60.], [40., 50.]])
        context = AuctionBidReview(Market.IDA1, times[0], times, np.arange(2), np.zeros(2), np.full(2, 50.),
                                   {}, np.full((2, 9), 50.), np.full((2, 2), 500.), np.zeros(2), prices,
                                   battery, *old)
        risk = charge_risks(context, {"keep": old, "change": new}, TradingCosts(), AuctionAssumptions())
        self.assertAlmostEqual(risk.at["change", "partial_drawdown_mwh"], 1.)
        self.assertGreater(risk.at["change", "path_drawdown_mwh"], .9)
        features = pd.DataFrame({"action": ["keep", "change"], "removed_mwh": [0., 1.9]}).join(risk, on="action")
        model = {"partial_limit_mwh": 1., "path_limit_mwh": .75, "simple_values": {"keep": 0., "change": 10.}}
        self.assertEqual(guarded_action(features, model), "keep")
        self.assertEqual(guarded_action(features, {**model, "path_limit_mwh": 1.}), "change")

    def test_resizing_rounds_toward_the_original_and_keeps_the_right_quote(self):
        original = np.array([-1.5, 1.2, 0., 1.]), np.array([55., 42., np.nan, 40.])
        proposal = np.array([2., -1.5, 1.4, 0.]), np.array([45., 55., 46., np.nan])
        bids, limits = resize_orders(original, proposal, .5)
        np.testing.assert_allclose(bids, [.2, -.1, .7, .5])
        np.testing.assert_allclose(limits, [45., 55., 46., 40.])

    def test_day_ahead_revisions_have_the_same_charge_endpoints_and_ignore_realized_price(self):
        timeline = pd.date_range("2026-08-04 00:00", periods=96, freq="15min", tz="Europe/Madrid").tz_convert("UTC")
        median = np.repeat([35., 80., 40., 110.], 24)
        battery, costs = Battery(terminal_soc_mwh=25.), TradingCosts()
        study = SimpleNamespace(auction=AuctionAssumptions(), costs=costs, solver=self.solver)
        plan = solve_dispatch(median, np.full(96, .25), battery, costs, self.solver)
        schedule = pd.DataFrame({"delivery_utc": timeline, "q10": median - 7., "q50": median, "q90": median + 10.,
                                 "price_eur_mwh": 0., "imported_mwh": plan.imported_mwh, "exported_mwh": plan.exported_mwh})
        alternatives, features = day_ahead_candidates(study, schedule, battery)
        _, changed = day_ahead_candidates(study, schedule.assign(price_eur_mwh=9999.), battery)
        pd.testing.assert_frame_equal(features, changed)
        self.assertEqual(tuple(alternatives), DA_ACTIONS)
        for alternative in alternatives.values():
            net = alternative["exported_mwh"].to_numpy() - alternative["imported_mwh"].to_numpy()
            dispatch = scheduled_dispatch(net, np.full(len(net), .25), battery, self.solver)
            self.assertAlmostEqual(dispatch.soc_mwh[-1], battery.target_soc_mwh)

    def test_first_auction_alternatives_keep_public_quote_and_partial_fill_guards(self):
        day = pd.Timestamp("2026-08-04")
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        median = np.repeat([40., 90., 40., 110.], 24)
        rows = pd.DataFrame({"gate": pd.Timestamp(Market.IDA1.auction_gate(day.date())), "da_price": 70.,
                             "ida_price": 9000.}, index=timeline)
        estimates = median[:, None] + np.linspace(-6., 6., 9)
        scenarios = np.vstack([median + shift for shift in (-10., 0., 10.)])
        stage = rows, estimates, (np.full((96, 2), 200.), np.zeros(2), scenarios)
        study = SimpleNamespace(stages={Market.IDA1: {day: stage}}, solver=self.solver, costs=TradingCosts(),
                                auction=AuctionAssumptions(), settings={"risk_weight": .1})
        position, battery = np.zeros(96), Battery()
        choices, _, _ = ida1_candidates(study, day, timeline, position, battery, position.copy(), np.full(96, np.nan))
        self.assertEqual(tuple(choices), IDA1_ACTIONS)
        for offered, limits in choices.values():
            self.assertTrue(robust_portfolio(position, offered, battery, recovery_index(timeline)))
            active = np.abs(offered) > 0.
            self.assertTrue((np.abs(offered) <= 2. + 1e-8).all())
            np.testing.assert_allclose(limits[active], median[active] - np.sign(offered[active]) * 5.)
