import unittest
from datetime import date, timedelta

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import merit_order, whole_capacity_award
from bess_optimizer.dispatch import Battery, make_solver
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.reserve import reserve_plan
from bess_optimizer.reserve_acceptance import Book, Offer, capacity_offers


class CapacityAcceptanceTest(unittest.TestCase):
    def test_batch_clearing_matches_the_public_replay(self):
        prices, volumes = np.array([5., 10., 10., 12.]), np.array([5., 2., 3., 20.])
        target, anchor, price = 8., 15., 10.
        book = Book(prices, np.r_[0., np.cumsum(volumes)], target, price)
        amounts = np.arange(1, 21)
        for test_quote in (4., 7.5, 13., 15., 18., 20.):
            filled, payment = book.offers(anchor, test_quote, amounts)
            for i, size in enumerate(amounts):
                award, clearing = merit_order(prices * 1.5, volumes, target, quote=test_quote, offer_mw=size)
                self.assertEqual(filled[i], whole_capacity_award(award))
                self.assertAlmostEqual(payment[i], filled[i] * clearing)

    def test_capacity_offer_books_exclude_recent_and_future_delivery_outcomes(self):
        day = date(2026, 10, 5)
        timeline = pd.DatetimeIndex(["2026-10-04T22:00Z"])
        book = Book(np.array([10., 20.]), np.array([0., 5., 20.]), 10., 20.)
        panel = {(0, side): book for side in ("up", "down")}
        history = {day - timedelta(days=index): panel for index in range(3, 10)}
        prices = np.tile(np.linspace(10, 30, len(QUANTILES)), (1, 2, 1))
        result, audit = capacity_offers(history, timeline, prices, (4, 4))
        self.assertEqual(audit["last_book_date"], "2026-10-02")
        self.assertEqual(audit["min_books_per_product"], 7)
        history[day - timedelta(days=2)] = panel
        history[day] = panel
        history[day + timedelta(days=1)] = panel
        self.assertEqual(capacity_offers(history, timeline, prices, (4, 4)), (result, audit))
        del history[day - timedelta(days=3)]
        self.assertIsNone(capacity_offers(history, timeline, prices, (4, 4)))

    def test_planner_respects_the_full_offered_amount_even_if_expected_fill_is_low(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5,
                          charge_efficiency=1, discharge_efficiency=1)
        menu = {(t, side): () for t in range(3) for side in range(2)}
        menu[0, 0] = (Offer(1, 7., .1, 3.), Offer(5, 6., .2, 10.))
        up, down, _ = reserve_plan(np.zeros(3), np.ones((3, 2)), battery, 1, 1., make_solver("highs"),
                                   offer_menu=menu, recovery_periods=1)
        self.assertEqual(up.tolist(), [1, 0, 0])
        self.assertEqual(down.tolist(), [0, 0, 0])

    def test_menu_capacity_limits_preserve_the_linear_payment_solution(self):
        battery = Battery(import_mw=8, export_mw=8, usable_mwh=10, initial_soc_mwh=5)
        schedule = np.array([-.6, .3, .6 * battery.charge_efficiency * battery.discharge_efficiency - .3, 0.])
        weights = np.array([[7., 4.], [3., 6.], [5., 2.], [0., 0.]])
        duty = np.tile([.4, .2], (len(schedule), 1))
        menu = {(t, side): tuple(Offer(mw, 1., float(mw), mw * weights[t, side]) for mw in range(1, 9))
                for t in range(len(schedule)) for side in range(2)}
        solver = make_solver("highs")
        for seconds in (1, 2, 4):
            settings = dict(recovery_periods=1, repeat_fractions=duty, combine_full_call=True, allow_mode_switch=True)
            linear = reserve_plan(schedule, weights, battery, seconds, 1.5, solver, **settings)
            selected = reserve_plan(schedule, weights, battery, seconds, 1.5, solver, offer_menu=menu, **settings)
            self.assertAlmostEqual(float((np.column_stack(linear[:2]) * weights).sum()),
                                   float((np.column_stack(selected[:2]) * weights).sum()))
