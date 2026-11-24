import unittest
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions, scheduled_dispatch
from bess_optimizer.reserve_activation import ActivationObserver
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.rolling_continuous import RECENT, forecast_recovery_prices, price_snapshot, read_tape, replay_windows


class RollingContinuousTest(unittest.TestCase):
    def setUp(self):
        self.decision = pd.Timestamp("2026-08-16T19:00:00Z")

    def test_recovery_price_forecast_uses_prior_signed_spreads_only(self):
        day = pd.Timestamp("2026-08-16")
        timeline = pd.date_range("2026-08-16T21:15:00Z", periods=3, freq="15min")
        saved = pd.DataFrame({"date": pd.date_range("2026-08-01", day), "quarter": 94,
                              "da_price": 100., "imbalance_up": 55., "imbalance_down": 120.})
        saved.loc[saved["date"].gt(day - pd.Timedelta(days=3)), ["imbalance_up", "imbalance_down"]] = 9000
        prices = forecast_recovery_prices(saved, day, timeline, np.full(3, 25.), 1)
        np.testing.assert_allclose(prices[1], [-20., 45.])
        self.assertTrue(np.isnan(prices[[0, 2]]).all())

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
        costs, solver = TradingCosts(wear_eur_mwh_discharged=0), make_solver("highs")
        replay_windows(schedule, cash, entries, timeline, tape, self.decision, stop, None, battery, costs,
                       assumed, solver, 0., 2., 0, np.full(4, 50.), np.array([10., 10.]), RECENT, 2.)
        self.assertEqual(len(entries), 2)
        np.testing.assert_allclose(schedule[:2], [-.125, .125])
        self.assertGreater(cash.sum(), 0.)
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
        for final_price, final_volume, expected_fill, restored in ((210., 20., 0., False), (200., .8, .1, False), (200., 20., .75, True)):
            with self.subTest(fill=expected_fill):
                tape = {12: (stamps, np.array([200., 200., final_price]), np.array([20., 20., final_volume]))}
                observer = ActivationObserver(reserve, fractions, np.zeros_like(awards), True, corrective_trades=True)
                schedule, entries = np.zeros(len(timeline)), []
                replay_windows(schedule, np.zeros(len(timeline)), entries, timeline, tape, self.decision,
                               self.decision + pd.Timedelta(minutes=30), None, battery, TradingCosts(), assumptions,
                               make_solver("highs"), 0, .25, 15, np.full(len(timeline), 50.), np.array([10., 10.]), RECENT, 2.,
                               reserve=reserve, activation_observer=observer)
                self.assertEqual(len(entries), 1)
                self.assertAlmostEqual(entries[0]["bid_mw"], -3.)
                self.assertAlmostEqual(schedule[12], -expected_fill)
                record = observer.records[0]
                self.assertFalse(record["position_supports_reserve"])
                self.assertAlmostEqual(record["corrective_filled_mwh"], expected_fill)
                self.assertEqual(record["corrective_restored_margin"], restored)
