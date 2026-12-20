from datetime import date
import unittest

import numpy as np
import pandas as pd

from experiments import multistage_events as events
from experiments import multistage_event_orders as orders
from experiments import multistage_event_bounds as bounds


DAY = date(2026, 8, 17)
AT = events.clock(DAY, 56)


def prints(offset, px, size, kind="local"):
    return pd.DataFrame(dict(time=[AT+i*events.SEC for i in offset], px=px, mw=size, type=kind,
                             blackout=False, annulled=False))


class EventTests(unittest.TestCase):
    def test_receipt_cutoff_and_future_mutation(self):
        trades = prints([-902, -901, -100, -1, 120], [999., 98., 102., 999., 999.], [99, 20, 20, 99, 99])
        flow = prints([-20, -40, 0], [1, 1, 1], [19, 50, 900], ["C", "V", "C"])
        for value in (999., -999.):
            trades.loc[trades.time.ge(AT-events.SEC), "px"] = value
            price, size = events.quote(AT, trades, flow)
            self.assertEqual(price, 100.)
            np.testing.assert_equal(size, [1, 4])

    def test_proxy_price_time_lots_and_expiry(self):
        f = prints([1, 2, 5, 6, 7, 780], [110., 102., 110., 110., 97., 110.], [50, 50, 10, 29, 19, 50])
        np.testing.assert_equal(events.proxy(AT, 100., f, False), [3, 1])
        np.testing.assert_equal(events.proxy(AT, 100., f, True), [1, 0])
        f.loc[3, "annulled"] = True
        np.testing.assert_equal(events.proxy(AT, 100., f, False), [1, 1])

    def test_cancellation_keeps_pre_notice_history(self):
        trades = prints([-40, 30], [100., 111.], [20, 40]).assign(contract=events.midnight(DAY)+14*events.H)
        trades, _, _ = events.timed(trades, DAY, {(AT.floor("h"), (DAY, 56)): AT+events.H})
        self.assertTrue(trades.annulled.all())
        self.assertFalse(trades.blackout.any())
        self.assertEqual(events.quote(AT, trades, trades)[0], 100.)
        np.testing.assert_equal(events.proxy(AT, 100., trades, False), [0, 0])

    def test_transition_and_dst_rejected(self):
        for day in (date(2026, 9, 22), date(2026, 3, 29)):
            with self.assertRaises(ValueError):
                events.midnight(day)

    def test_coverage_without_confirmed_da_cannot_expand(self):
        tape = dict(date=str(DAY), da_known="NaT")
        self.assertEqual(bounds.menus(tape), ({}, {}))


class IndependentOrderTests(unittest.TestCase):
    def setUp(self):
        self.p = np.zeros(96)
        self.zero = np.zeros((96, 2), dtype=int)
        self.endpoints = [20., 20.]

    def request(self, start=56, previous=None, locked=None, awards=None):
        return orders.request(start, self.p, self.endpoints, self.zero if awards is None else awards,
                              self.p if previous is None else previous, self.zero if locked is None else locked,
                              60., np.array([200., 100., -50., 60.]), np.full((4, 2), 500))

    def test_budget_and_ramp_protection(self):
        result = self.request()
        np.testing.assert_allclose(result[56:60], [7.6, 0., -7.6, 0.])
        np.testing.assert_equal(self.request(60, result), result)
        power, _ = orders.board(self.p, self.endpoints, self.zero, result)
        self.assertFalse(power[55:60].any())
        self.assertTrue(power[60].all())

    def test_awards_closing_and_mode(self):
        reserve = self.zero.copy()
        reserve[56] = [1, 0]
        self.assertEqual(self.request(awards=reserve)[56], 0.)
        self.assertFalse(self.request(88)[91:].any())
        self.p[56] = -.25
        self.assertEqual(self.request(previous=np.zeros(96))[56], 1.)

    def test_pending_consumes_slack(self):
        locked = self.zero.copy()
        locked[50:54, 0] = 10
        self.endpoints = [11., 11.]
        self.assertLess(self.request(locked=locked)[56], 2.)
        self.assertGreater(self.request()[56], 7.)

    def test_only_confirmed_calls_can_release_power(self):
        calendar = pd.date_range(events.midnight(DAY), periods=96, freq="15min")
        now = calendar[50]-6.5*events.MIN
        issued = np.ones_like(self.zero)
        for delayed, t in ((False, 50), (True, 49)):
            x = orders.pending(calendar, now, issued, self.zero, delayed)
            self.assertTrue(x[t].all())
            self.assertFalse(x[t-1].any())

    def test_execution_is_a_separate_settlement_only(self):
        order = self.request()
        tape = dict(limit=np.full(96, 100.), fast=np.full((96, 2), 7), slow=self.zero)
        amount, cash = orders.settled(tape, order, False)
        self.assertAlmostEqual(abs(amount).sum(), .35)
        self.assertAlmostEqual(cash.sum(), -.035)
        self.assertFalse(orders.settled(tape, order, True)[0].any())
        np.testing.assert_equal(self.request(), order)


if __name__ == "__main__":
    unittest.main()
