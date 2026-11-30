import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.day_ahead_bid_review import DA_ACTIONS, day_ahead_candidates
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import AuctionAssumptions, scheduled_dispatch
from bess_optimizer.ida1_bid_review import IDA1_ACTIONS, ida1_candidates
from bess_optimizer.market import Market


class EarlyAuctionReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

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
