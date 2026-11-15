import unittest
from datetime import UTC, date, datetime

import numpy as np
import pandas as pd

from bess_optimizer.auction_stack import score_auction_forecast, solve_auction_plan
from bess_optimizer.balancing import reserve_headroom
from bess_optimizer.continuous import execute_order, recovery_windows
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import AuctionAssumptions, dispatch_after_fills, scheduled_dispatch
from bess_optimizer.market import Market, continuous_gate


class MarketExecutionTest(unittest.TestCase):
    def test_unavailable_and_cancelled_auctions_have_no_score(self):
        rows = pd.DataFrame({"da_known": [False, True], "ida_status": ["cleared", "cancelled"],
                             "ida_price": [12.0, np.nan]})
        scores = score_auction_forecast(rows, np.full((2, 9), np.nan))
        self.assertEqual(scores["observations"], 0)
        self.assertIsNone(scores["median_mae_eur_mwh"])

    def test_auction_gates_and_ida3_eligible_periods_on_clock_change(self):
        day = date(2026, 10, 25)
        self.assertEqual(Market.IDA2.intraday_gate(day).isoformat(), "2026-10-24T22:00:00+02:00")
        self.assertEqual(Market.IDA3.intraday_gate(day).isoformat(), "2026-10-25T10:00:00+01:00")
        self.assertEqual(list(Market.IDA3.eligible_periods(day)), list(range(53, 101)))

    def test_terminal_correction_cannot_change_locked_delivery(self):
        battery = Battery()
        solver = make_solver("highs")
        schedule = np.array([1.0, 4.0, -3.0, 3.0])
        physical = dispatch_after_fills(schedule, np.full(4, .25), battery, solver, first_period=2)
        net = physical.exported_mwh - physical.imported_mwh
        np.testing.assert_allclose(net[:2], schedule[:2])
        self.assertAlmostEqual(physical.soc_mwh[-1], battery.initial_soc_mwh)

    def test_continuous_fill_uses_limit_volume_and_mw_to_mwh_conversion(self):
        tape = [(None, 95, 40), (None, 99, 80), (None, 102, 120)]
        self.assertAlmostEqual(execute_order(tape, -2, 100, .01, 2), -0.1)
        self.assertAlmostEqual(execute_order(tape, 1, 100, .01, 2), 0.25)

    def test_continuous_close_and_recovery_windows_apply_both_round_schedules(self):
        old = Market.DAY_AHEAD.periods(date(2026, 9, 21))
        new = Market.DAY_AHEAD.periods(date(2026, 9, 23))
        self.assertEqual(continuous_gate(old[-1]), datetime(2026, 9, 21, 20, 0, tzinfo=UTC))
        self.assertEqual(continuous_gate(new[-1]), datetime(2026, 9, 23, 20, 45, tzinfo=UTC))
        for timeline in (old, new, Market.DAY_AHEAD.periods(date(2026, 10, 25))):
            windows = recovery_windows(timeline, near_gate=True)
            for delivery, (start, end) in zip(timeline[-4:], windows, strict=True):
                self.assertLess(start, end)
                self.assertLessEqual(end, continuous_gate(delivery))
            for (_, end), (start, _) in zip(windows[:-1], windows[1:], strict=True):
                self.assertLessEqual(end, start)

    def test_reserve_headroom_checks_inventory_and_net_dispatch(self):
        battery = Battery()
        up, down = reserve_headroom(np.array([0., 10., 0.]), np.array([0., 20., 40.]), battery, .25)
        np.testing.assert_allclose(up, [0., 10., 20.])
        np.testing.assert_allclose(down, [20., 30., 0.])

    def test_coordinated_plan_reverts_to_day_ahead_without_later_liquidity(self):
        prices = np.array([10., 100., -30., 200.])
        hours = np.full(4, 0.25)
        battery, solver = Battery(), make_solver("highs")
        assumptions = AuctionAssumptions(final_import_fee_eur_mwh=0)
        costs = TradingCosts(2, 3, 5, import_tax_eur_mwh=4, export_tax_eur_mwh=6)
        later = [(prices[::-1], np.zeros(4), np.zeros(4)) for _ in range(3)]
        value, net = solve_auction_plan(prices, later, battery, costs, assumptions, solver, inventory_tolerance=2)
        day_ahead = solve_dispatch(prices, hours, battery, costs, solver)
        physical = scheduled_dispatch(net, hours, battery, solver)
        self.assertAlmostEqual(value, day_ahead.settle(prices, costs).sum())
        self.assertAlmostEqual(physical.soc_mwh[-1], battery.initial_soc_mwh)
