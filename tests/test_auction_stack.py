import unittest
from datetime import UTC, date, datetime
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

from bess_optimizer.auction_stack import bid_at_gate, prepare_auction_forecast, score_auction_forecast, shrink_bids, solve_auction_plan
from bess_optimizer.balancing import reserve_headroom
from bess_optimizer.continuous import execute_order, recovery_windows
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.ida1 import AuctionAssumptions, dispatch_after_fills, scheduled_dispatch
from bess_optimizer.market import Market, continuous_gate
from bess_optimizer.reserve_activation import ActivationObserver
from bess_optimizer.reserve_commitment import ReserveCommitment


class MarketExecutionTest(unittest.TestCase):
    def test_bid_review_uses_only_gate_information_and_cannot_expand_an_order(self):
        timeline = pd.date_range("2026-08-02T10:00:00Z", periods=3, freq="15min")
        gate = pd.Timestamp(Market.IDA3.intraday_gate(date(2026, 8, 2)))
        rows = pd.DataFrame({"gate": gate, "ida_status": "cleared", "ida_price": [49., 85.], "da_price": [51., 71.],
                             "ida_buy_volume": 300., "ida_sell_volume": 300., "ida2_known_spread": [2., np.nan],
                             "ida_published_at": gate + pd.Timedelta(minutes=5)}, index=timeline[:2])
        estimates = np.full((2, 9), 60.)
        paths = np.full((1, 2), 60.)
        stage = rows, estimates, (np.full((2, 2), 30.), np.zeros(2), paths)
        proposed, limits = np.array([-1.3, 2.4, 0.]), np.array([50., 80., np.nan])
        position = np.zeros(3)
        battery, assumptions = Battery(), AuctionAssumptions()

        def adjust(context):
            self.assertEqual(context.market, Market.IDA3)
            self.assertFalse(hasattr(context, "rows"))
            self.assertFalse(hasattr(context, "clearing_price"))
            np.testing.assert_allclose(context.da_prices, [51., 71.])
            np.testing.assert_allclose(context.earlier_spreads[Market.IDA2], [2., np.nan])
            np.testing.assert_allclose(context.price_paths, paths)
            context.proposed_mw[:] = 100.
            context.committed_mwh[:] = 100.
            return [.6, .5, 1.]

        review = Mock(side_effect=adjust)
        with patch("bess_optimizer.auction_stack.auction_order", return_value=(proposed, limits)):
            filled, _, ledger, _ = bid_at_gate(Market.IDA3, stage, timeline, position, battery, TradingCosts(),
                                              assumptions, None, .1, None, bid_reviewer=review)
            np.testing.assert_allclose(ledger["ida3_bid_mw"], [-.7, 1.2, 0.])
            np.testing.assert_allclose(ledger["ida3_limit_eur_mwh"], limits)
            np.testing.assert_allclose(filled, [-.175, .3, 0.])
            np.testing.assert_allclose(position, np.zeros(3))
            bid_at_gate(Market.IDA3, stage, timeline, position, battery, TradingCosts(), assumptions, None, .1, gate,
                        bid_reviewer=review)
        review.assert_called_once()
        with self.assertRaisesRegex(ValueError, "between zero and one"):
            shrink_bids(proposed, limits, [1.1, 0., 1.])

    def test_sparse_benchmark_requires_results_only_on_the_selected_dates(self):
        dates = pd.date_range("2026-08-01", periods=3)
        spread = pd.DataFrame({"date": dates, "delivery_utc": dates.tz_localize("UTC"), "quarter": 0,
                               "ida_status": ["cleared", "missing", "cleared"], "ida_price": 50., "da_known": False})
        archive = pd.DataFrame(index=spread["delivery_utc"])
        settings = {"train_end": "2026-02-28", "calibration_end": "2026-04-30",
                    "test_start": "2026-08-01", "test_end": "2026-08-03",
                    "test_delivery_dates": ["2026-08-01", "2026-08-03"]}
        stats = {"training": {"used_days": 60}, "calibration": {"used_days": 30}}
        with (patch("bess_optimizer.auction_stack.spread_frame", return_value=spread),
              patch("bess_optimizer.auction_stack.intraday_fit_history", return_value=(spread, spread, stats)),
              patch("bess_optimizer.auction_stack.fit_forecast")):
            _, test, quantiles, _, _ = prepare_auction_forecast(None, None, None, Market.IDA1, archive, settings)
            self.assertEqual(test["date"].tolist(), [dates[0], dates[2]])
            self.assertEqual(quantiles.shape, (2, 9))
            with self.assertRaisesRegex(ValueError, "missing auction outcomes"):
                prepare_auction_forecast(None, None, None, Market.IDA1, archive, {**settings, "test_delivery_dates": dates[:2]})

    def test_later_auction_books_a_corrective_fill_at_the_clearing_price(self):
        timeline = pd.date_range("2026-08-02T08:00:00Z", periods=6, freq="15min")
        gate = timeline[2] + pd.Timedelta(seconds=1)
        rows = pd.DataFrame({"gate": gate, "ida_status": "cleared", "ida_price": 100., "da_price": 100.,
                             "ida_buy_volume": 20., "ida_sell_volume": 20.,
                             "ida_published_at": gate + pd.Timedelta(minutes=1)}, index=timeline[3:4])
        estimates = np.full((1, 9), 100.)
        stage = rows, estimates, (np.full((1, 2), 20.), np.zeros(2), estimates.T)
        battery = Battery(4, 4, 4, 2, 1, 1)
        award = ReserveCommitment(np.array([4., 0., 0., 0., 0., 0.]), np.zeros(6), 1, 2.)
        fractions = np.zeros((6, 2))
        fractions[0, 0] = 1.
        assumptions = AuctionAssumptions(opposing_volume_share=.5, fee_eur_mwh=.1)
        for clearing, offset, expected_fill in ((100., 0., -.75), (110., 0., 0.), (110., 10., -.75)):
            with self.subTest(clearing=clearing, offset=offset):
                rows["ida_price"] = clearing
                observer = ActivationObserver(award, fractions, np.zeros_like(fractions), True, corrective_trades=True,
                                              corrective_price_offset_eur_mwh=offset)
                filled, cash, ledger, known = bid_at_gate(Market.IDA3, stage, timeline, np.zeros(6), battery, TradingCosts(),
                                                         assumptions, make_solver("highs"), 0., None, .25, recovery_start=5,
                                                         reserve=award, activation_observer=observer)
                self.assertAlmostEqual(filled.sum(), expected_fill)
                self.assertAlmostEqual(cash.sum(), expected_fill * (clearing + .1))
                self.assertEqual(ledger["ida3_limit_eur_mwh"][3], 105. + offset)
                self.assertEqual(ledger["ida3_status"], "Corrective bids submitted")
                self.assertEqual(known, rows["ida_published_at"].iat[0])
                self.assertEqual(observer.records[0]["corrective_restored_margin"], bool(expected_fill))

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
