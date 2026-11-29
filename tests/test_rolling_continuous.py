import unittest
from io import BytesIO, StringIO
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions, scheduled_dispatch
from bess_optimizer.market import Market
from bess_optimizer.reserve_activation import ActivationObserver
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.rolling_continuous import (
    ORDER_COLUMNS, RECENT, forecast_recovery_prices, price_snapshot, read_tape, replay_day, replay_windows, select_replay_days,
)


class RollingContinuousTest(unittest.TestCase):
    def setUp(self):
        self.decision = pd.Timestamp("2026-08-16T19:00:00Z")

    def test_requested_replay_dates_report_both_missing_boundaries_and_interior_days(self):
        baseline = pd.date_range("2026-05-02", "2026-05-05")
        sessions = pd.to_datetime(["2026-05-01", "2026-05-02", "2026-05-04", "2026-05-05"])
        first, last = pd.Timestamp("2026-05-01").date(), pd.Timestamp("2026-05-06").date()
        matched, missing = select_replay_days(baseline, sessions, first, last)
        self.assertEqual(matched.strftime("%Y-%m-%d").tolist(), ["2026-05-02", "2026-05-04", "2026-05-05"])
        self.assertEqual(missing, ["2026-05-01", "2026-05-03", "2026-05-06"])
        with self.assertRaisesRegex(ValueError, "Missing replay dates: 2026-05-01, 2026-05-03, 2026-05-06"):
            select_replay_days(baseline, sessions, first, last, require_complete=True)

    def test_strict_prior_session_check_includes_day_before_requested_window(self):
        days = pd.date_range("2026-08-01", "2026-08-03")
        with self.assertRaisesRegex(ValueError, "Missing preceding trade sessions: 2026-07-31"):
            select_replay_days(days, days, require_complete=True, require_prior=True)
        sessions = pd.date_range("2026-07-31", "2026-08-03")
        matched, missing = select_replay_days(days, sessions, require_complete=True, require_prior=True)
        self.assertTrue(matched.equals(days))
        self.assertEqual(missing, [])

    def test_energy_only_charge_observer_can_repair_at_the_first_auction(self):
        day = pd.Timestamp("2026-08-16")
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        rows = pd.DataFrame({"delivery_utc": timeline, "price_eur_mwh": 50., "imported_mwh": 0.,
                             "exported_mwh": 0., "imbalance_up": 100., "imbalance_down": 100.})
        rows.loc[0, "imported_mwh"] = .5
        rows.loc[1, "exported_mwh"] = .5
        issue = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())) + pd.Timedelta(minutes=30)
        auction_data = pd.DataFrame({"da_price": 50., "volume_report_issued_at": issue,
                                     "ida_published_at": pd.NaT}, index=timeline)
        stages = {market: {day: (auction_data, None, None)} for market in (Market.IDA1, Market.IDA2, Market.IDA3)}
        empty = np.zeros(len(timeline))
        fractions = np.zeros((len(timeline), 2))
        observer = ActivationObserver(ReserveCommitment(empty, empty, 1, 1.), fractions, fractions, True, corrective_trades=True)
        battery = Battery(4, 4, 2, 2, 1, 1)

        def auction_fill(market, *args, activation_observer, **kwargs):
            fill = empty.copy()
            self.assertIs(activation_observer, observer)
            if market == Market.IDA1:
                fill[0], fill[1] = .5, -.5
            return fill, 50. * fill, {}, None

        assumptions = AuctionAssumptions()
        with patch("bess_optimizer.rolling_continuous.bid_at_gate", side_effect=auction_fill):
            result, _ = replay_day(rows, day, stages, {}, np.zeros(2), battery, TradingCosts(), assumptions,
                                   assumptions, make_solver("highs"), 0., 1., None, 2., activation_observer=observer)
        self.assertTrue(observer.result["fully_delivered"])
        self.assertAlmostEqual(result["soc_mwh"].iat[-1], battery.target_soc_mwh)
        self.assertAlmostEqual(result["deviation_mwh"].abs().sum(), 0.)

    def test_recovery_price_forecast_uses_prior_signed_spreads_only(self):
        day = pd.Timestamp("2026-08-16")
        timeline = pd.date_range("2026-08-16T21:15:00Z", periods=3, freq="15min")
        saved = pd.DataFrame({"date": pd.date_range("2026-08-01", day), "quarter": 94,
                              "da_price": 100., "imbalance_up": 55., "imbalance_down": 120.})
        saved.loc[saved["date"].gt(day - pd.Timedelta(days=3)), ["imbalance_up", "imbalance_down"]] = 9000
        prices = forecast_recovery_prices(saved, day, timeline, np.full(3, 25.), 1)
        np.testing.assert_allclose(prices[1], [-20., 45.])
        self.assertTrue(np.isnan(prices[[0, 2]]).all())

    def test_market_access_skips_bidding_but_preserves_public_reopening_times(self):
        day = pd.Timestamp("2026-08-16")
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        rows = pd.DataFrame({"delivery_utc": timeline, "price_eur_mwh": 50., "imported_mwh": 0.,
                             "exported_mwh": 0., "imbalance_up": 50., "imbalance_down": 50.})
        published = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())) + pd.Timedelta(minutes=30)
        stages = {
            market: {day: (pd.DataFrame({"da_price": 50., "volume_report_issued_at": published, "ida_published_at":
                                       pd.Timestamp(market.auction_gate(day.date())) + pd.Timedelta(minutes=25)},
                                       index=timeline), None, None)}
            for market in (Market.IDA1, Market.IDA2, Market.IDA3)
        }
        empty = np.zeros(len(timeline))
        assumptions = AuctionAssumptions()
        with (patch("bess_optimizer.rolling_continuous.bid_at_gate", return_value=(empty, empty, {}, None)) as auction,
              patch("bess_optimizer.rolling_continuous.replay_windows") as continuous):
            replay_day(rows, day, stages, {}, np.zeros(2), Battery(), TradingCosts(), assumptions,
                       assumptions, make_solver("highs"), .1, 2., RECENT, 2., eligible_auctions=(Market.IDA2,))
        self.assertEqual(auction.call_count, 1)
        self.assertEqual(auction.call_args.args[0], Market.IDA2)
        self.assertEqual(continuous.call_count, 3)
        self.assertEqual(continuous.call_args_list[0].args[5], stages[Market.IDA1][day][0]["ida_published_at"].iat[0])

    def test_auction_scenario_policy_only_sees_known_positions_and_forecasts(self):
        day = pd.Timestamp("2026-08-16")
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        rows = pd.DataFrame({"delivery_utc": timeline, "price_eur_mwh": 50., "imported_mwh": 0.,
                             "exported_mwh": 0., "imbalance_up": 50., "imbalance_down": 50.})
        published = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())) + pd.Timedelta(minutes=30)
        late = pd.Timestamp(Market.IDA3.auction_gate(day.date()))
        auction_rows = pd.DataFrame({"da_price": 50., "ida_price": 500., "volume_report_issued_at": published,
                                     "ida_published_at": late}, index=timeline)
        estimates = np.full((len(timeline), 9), 51.)
        scenarios = np.full((32, len(timeline)), 52.)
        median = estimates[:, 4][None, :]
        stage = (auction_rows, estimates, (np.ones(len(timeline)), 0., scenarios))
        stages = {market: {day: stage} for market in (Market.IDA1, Market.IDA2, Market.IDA3)}
        empty = np.zeros(len(timeline))
        assumptions = AuctionAssumptions()

        for skip in (True, False):
            with self.subTest(skip=skip):
                seen = []

                def choose(market, times, position, anchor, quantiles, depth, paths):
                    seen.append(market)
                    self.assertTrue(times.equals(timeline))
                    np.testing.assert_allclose(position, empty)
                    np.testing.assert_allclose(anchor, 50.)
                    np.testing.assert_allclose(quantiles, 51.)
                    np.testing.assert_allclose(depth, 1.)
                    np.testing.assert_allclose(paths, 52.)
                    return None if skip and market == Market.IDA2 else median

                with patch("bess_optimizer.rolling_continuous.bid_at_gate", return_value=(empty, empty, {}, late)) as auction:
                    replay_day(rows, day, stages, {}, np.zeros(2), Battery(), TradingCosts(), assumptions,
                               assumptions, make_solver("highs"), .1, 2., None, 2.,
                               eligible_auctions=(Market.IDA2, Market.IDA3), auction_scenario_policy=choose)
                self.assertEqual(seen, [Market.IDA2, Market.IDA3] if skip else [Market.IDA2])
                np.testing.assert_array_equal(auction.call_args_list[0].args[1][2][2], median)
                if not skip:
                    self.assertEqual(auction.call_args_list[1].args[9], late)
                    np.testing.assert_array_equal(auction.call_args_list[1].args[1][2][2], scenarios)

    def test_cost_aware_policy_attempts_physical_repair_even_at_high_prices(self):
        battery = Battery(4, 8, 4, 2, 1, 1)
        timeline = pd.date_range("2026-08-16T18:00:00Z", periods=17, freq="15min")
        before = [self.decision - pd.Timedelta(minutes=m) for m in (30, 10)]
        stamps = pd.DatetimeIndex([*before, self.decision + pd.Timedelta(seconds=3)]).as_unit("ns").asi8
        tape = {12: (stamps, np.full(3, 300.), np.full(3, 20.))}
        awards = np.zeros((len(timeline), 2))
        awards[0, 0] = 6.
        fractions = np.zeros_like(awards)
        fractions[0, 0] = 1.
        reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, .25)
        observer = ActivationObserver(reserve, fractions, np.zeros_like(awards), True, corrective_trades=True,
                                      recovery_prices=np.ones_like(awards))
        orders = []
        replay_windows(np.zeros(len(timeline)), np.zeros(len(timeline)), orders, timeline, tape, self.decision,
                       self.decision + pd.Timedelta(minutes=30), None, battery, TradingCosts(),
                       AuctionAssumptions(opposing_volume_share=.5), make_solver("highs"), 0, .25, 16,
                       np.full(len(timeline), 50.), np.array([10., 10.]), RECENT, 2., reserve=reserve,
                       activation_observer=observer)
        self.assertTrue(observer.records[0]["delivery_at_risk"])
        self.assertAlmostEqual(orders[0]["filled_mwh"], -.5)

    def test_forecast_excludes_trades_at_or_after_the_decision(self):
        time = pd.to_datetime(["2026-08-16T18:10:00Z", "2026-08-16T18:55:00Z", "2026-08-16T19:00:00Z",
                               "2026-08-16T19:02:00Z"]).as_unit("ns").asi8
        tape = {0: (time, np.array([15., 25., 700., 900.]), np.full(4, 10.))}
        recent, volume, cutoffs = price_snapshot(tape, np.array([100.]), [True], self.decision, use_recent=True)
        anchor, _, _ = price_snapshot(tape, np.array([100.]), [True], self.decision, use_recent=False)
        self.assertEqual(recent[0, 4], 20.)
        self.assertEqual(anchor[0, 4], 100.)
        self.assertEqual(volume[0, 0], 10.)
        self.assertLess(cutoffs[0], self.decision)
        _, _, reopened = price_snapshot(tape, np.array([100.]), [True], self.decision, use_recent=True,
                                        market_open_since=self.decision - pd.Timedelta(minutes=20))
        self.assertEqual(reopened, {})

    def test_omits_trade_with_no_timestamp_from_archive(self):
        timeline = pd.date_range("2026-08-16T21:00:00Z", periods=2, freq="15min")
        heading = "Fecha;Contrato;AgenteC;UnidadC;ZonaC;AgenteV;UnidadV;ZonaV;Precio;Cantidad;Momento casacion;"
        fields = "16/08/2026;20260816 23:00-20260816 23:15;;;10YES-REE------0;;;10YES-REE------0;-1.999,31;0,25;"
        raw = f"OMIE\n\n{heading}\n{fields}16/08/2026 21:01:10;\n{fields}16/08/2026;\n*\n"
        with ZipFile(BytesIO(), mode="w") as book:
            book.writestr("trades_20260816.1", raw)
            tape, omitted = read_tape(book, "trades_20260816.1", timeline)
        self.assertEqual(omitted, 1)
        stamps, prices, volumes = tape[0]
        self.assertEqual(pd.Timestamp(stamps[0], unit="ns", tz="UTC"), pd.Timestamp("2026-08-16T19:01:10Z"))
        np.testing.assert_array_equal(prices, [-1999.31])
        np.testing.assert_array_equal(volumes, [.25])

    def test_tape_includes_same_delivery_from_prior_session(self):
        timeline = pd.date_range("2026-08-15T22:00:00Z", periods=2, freq="15min")
        same = "20260816 00:00-20260816 00:15"
        different = "20260815 23:00-20260815 23:15"
        heading = "Fecha;Contrato;AgenteC;UnidadC;ZonaC;AgenteV;UnidadV;ZonaV;Precio;Cantidad;Momento casacion;"
        zones = ";;;10YES-REE------0;;;10YES-REE------0;"
        prior = (f"OMIE\n\n{heading}\n15/08/2026;{same}{zones}50;10;15/08/2026 21:30:00;\n"
                 f"15/08/2026;{different}{zones}70;10;15/08/2026 21:40:00;\n*\n")
        current = f"OMIE\n\n{heading}\n16/08/2026;{same}{zones}55;20;15/08/2026 22:30:00;\n*\n"
        with ZipFile(BytesIO(), mode="w") as book:
            book.writestr("trades_20260815.1", prior)
            book.writestr("trades_20260816.1", current)
            tape, omitted = read_tape(book, "trades_20260816.1", timeline, prior_session="trades_20260815.1")
        self.assertEqual(omitted, 0)
        self.assertEqual(list(tape), [0])
        stamps, prices, quantities = tape[0]
        np.testing.assert_array_equal(prices, [50, 55])
        np.testing.assert_array_equal(quantities, [10, 20])
        self.assertTrue(np.all(np.diff(stamps) > 0))

    def test_rolling_replay_can_buy_and_sell_and_only_fills_while_orders_are_open(self):
        timeline = pd.date_range("2026-08-16T21:00:00Z", periods=4, freq="15min")
        stop = self.decision + pd.Timedelta(minutes=30)
        stamps = pd.DatetimeIndex([self.decision - pd.Timedelta(minutes=30), self.decision - pd.Timedelta(minutes=10),
                                  self.decision, self.decision + pd.Timedelta(seconds=3), stop]).as_unit("ns").asi8
        tape = {0: (stamps, np.full(5, 10.), np.array([20., 20., 100., 1., 100.])),
                1: (stamps, np.full(5, 100.), np.array([20., 20., 100., 1., 100.]))}
        schedule, cash, entries = np.zeros(4), np.zeros(4), []
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        assumed = AuctionAssumptions(fee_eur_mwh=.1, opposing_volume_share=.5, quote_buffer_eur_mwh=3,
                                    final_import_fee_eur_mwh=0)
        costs = TradingCosts(wear_eur_mwh_discharged=0, revenue_tax_fraction=.049, revenue_tax_markets=("Continuous",))
        solver = make_solver("highs")
        replay_windows(schedule, cash, entries, timeline, tape, self.decision, stop, None, battery, costs,
                       assumed, solver, 0., 2., 0, np.full(4, 50.), np.array([10., 10.]), RECENT, 2.)
        self.assertEqual(len(entries), 2)
        np.testing.assert_allclose(schedule[:2], [-.125, .125])
        self.assertGreater(cash.sum(), 0.)
        exported = pd.read_csv(StringIO(pd.DataFrame(entries, columns=ORDER_COLUMNS).to_csv(index=False)))
        self.assertEqual(exported.loc[exported["filled_mwh"].lt(0), "revenue_tax_eur"].item(), 0.)
        sale = exported.loc[exported["filled_mwh"].gt(0)].iloc[0]
        self.assertAlmostEqual(sale["revenue_tax_eur"], .049 * sale["trade_eur"])
        net_trade_cash = exported["trade_eur"] - exported["fee_eur"] - exported["revenue_tax_eur"]
        self.assertAlmostEqual(cash.sum(), net_trade_cash.sum())
        physical = scheduled_dispatch(schedule, np.full(4, .25), battery, solver)
        self.assertAlmostEqual(physical.soc_mwh[-1], battery.initial_soc_mwh)

        blocked = []
        replay_windows(np.zeros(4), np.zeros(4), blocked, timeline, tape, self.decision, stop, self.decision,
                       battery, costs, assumed, solver, 0., 2., 0, np.full(4, 50.), np.array([10., 10.]), RECENT, 2.)
        self.assertEqual(blocked, [])

        protected_schedule, protected_orders = np.zeros(4), []
        reserve = ReserveCommitment(np.array([0., 20., 0., 0.]), np.zeros(4), 1, 5.)
        replay_windows(protected_schedule, np.zeros(4), protected_orders, timeline, tape, self.decision, stop, None,
                       battery, costs, assumed, solver, 0., 2., 0, np.full(4, 50.), np.array([10., 10.]), RECENT, 2.,
                       reserve=reserve)
        self.assertEqual(protected_schedule[1], 0.)
        self.assertTrue(all(order["bid_mw"] <= 0. for order in protected_orders))

    def test_observed_charge_changes_bidding_and_blocks_unprotected_positions(self):
        timeline = pd.date_range("2026-08-16T18:00:00Z", periods=17, freq="15min")
        stamps = pd.DatetimeIndex([self.decision - pd.Timedelta(minutes=30), self.decision - pd.Timedelta(minutes=10),
                                  self.decision + pd.Timedelta(seconds=3)]).as_unit("ns").asi8
        tape = {12: (stamps, np.full(3, 200.), np.full(3, 20.))}
        battery = Battery(4, 4, 4, 2, 1, 1)
        assumptions = AuctionAssumptions(fee_eur_mwh=.1, opposing_volume_share=.5, quote_buffer_eur_mwh=3.,
                                         final_import_fee_eur_mwh=0.)
        awards = np.zeros((len(timeline), 2))
        awards[0, 0] = 4
        fractions = np.zeros_like(awards)
        fractions[0, 0] = 1
        reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, 2.)
        ordinary, blocked, higher_charge = [], [], []
        observer = ActivationObserver(reserve, fractions, np.zeros_like(awards), True)
        down = np.zeros_like(awards)
        down[0, 1] = .4
        charged_reserve = ReserveCommitment(down[:, 0], down[:, 1], 1, 2.)
        charged = ActivationObserver(charged_reserve, fractions[:, ::-1], np.zeros_like(awards), True)
        for orders, update, commitment in ((ordinary, None, reserve), (blocked, observer, reserve),
                                           (higher_charge, charged, charged_reserve)):
            replay_windows(np.zeros(len(timeline)), np.zeros(len(timeline)), orders, timeline, tape, self.decision,
                           self.decision + pd.Timedelta(minutes=30), None, battery, TradingCosts(), assumptions,
                           make_solver("highs"), 0, .25, 15, np.full(len(timeline), 50.), np.array([10., 10.]), RECENT, 2.,
                           reserve=commitment, activation_observer=update)
        self.assertGreater(ordinary[0]["bid_mw"], 0.)
        self.assertEqual(blocked, [])
        self.assertEqual(observer.records[0]["observed_soc_mwh"], 1.)
        self.assertFalse(observer.records[0]["position_supports_reserve"])
        self.assertAlmostEqual(charged.records[0]["observed_soc_mwh"], 2.1)
        self.assertGreater(higher_charge[0]["bid_mw"], ordinary[0]["bid_mw"])

    def test_corrective_order_accounts_for_rejection_partial_fill_and_full_fill(self):
        timeline = pd.date_range("2026-08-16T18:00:00Z", periods=17, freq="15min")
        stamps = pd.DatetimeIndex([self.decision - pd.Timedelta(minutes=30), self.decision - pd.Timedelta(minutes=10),
                                  self.decision + pd.Timedelta(seconds=3)]).as_unit("ns").asi8
        battery = Battery(4, 4, 4, 2, 1, 1)
        assumptions = AuctionAssumptions(fee_eur_mwh=.1, opposing_volume_share=.5, quote_buffer_eur_mwh=3.,
                                         final_import_fee_eur_mwh=0.)
        awards = np.zeros((len(timeline), 2))
        awards[0, 0] = 4.
        fractions = np.zeros_like(awards)
        fractions[0, 0] = 1.
        reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, 2.)
        cases = ((210., 20., 0., 0., False), (200., .8, 0., .1, False),
                 (200., 20., 0., .75, True), (210., 20., 10., .75, True))
        for final_price, final_volume, offset, expected_fill, restored in cases:
            with self.subTest(fill=expected_fill, offset=offset):
                tape = {12: (stamps, np.array([200., 200., final_price]), np.array([20., 20., final_volume]))}
                observer = ActivationObserver(reserve, fractions, np.zeros_like(awards), True, corrective_trades=True,
                                              corrective_price_offset_eur_mwh=offset)
                schedule, entries = np.zeros(len(timeline)), []
                replay_windows(schedule, np.zeros(len(timeline)), entries, timeline, tape, self.decision,
                               self.decision + pd.Timedelta(minutes=30), None, battery, TradingCosts(), assumptions,
                               make_solver("highs"), 0, .25, 15, np.full(len(timeline), 50.), np.array([10., 10.]), RECENT, 2.,
                               reserve=reserve, activation_observer=observer)
                self.assertEqual(len(entries), 1)
                self.assertAlmostEqual(entries[0]["bid_mw"], -3.)
                self.assertAlmostEqual(entries[0]["limit_eur_mwh"], 203. + offset)
                self.assertAlmostEqual(entries[0]["trade_eur"], -(203. + offset) * expected_fill)
                self.assertAlmostEqual(schedule[12], -expected_fill)
                record = observer.records[0]
                self.assertFalse(record["position_supports_reserve"])
                self.assertAlmostEqual(record["corrective_filled_mwh"], expected_fill)
                self.assertEqual(record["corrective_restored_margin"], restored)
