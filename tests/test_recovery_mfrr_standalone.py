from dataclasses import replace
from itertools import product
import unittest

import numpy as np

from experiments.recovery_mfrr_standalone import (
    Case, causal, certify, directional, potential, settle, submit, trace,
)


def sample(power=3, periods=4, budget=(5, 6)):
    n = periods+7
    return Case(np.zeros(n), np.column_stack((np.linspace(-150., 60., n), np.linspace(80., -100., n))),
                np.full(n, 30.), 20., 20., True, power, np.array(budget), slice(1, n-6))


def exhaustive(budget, power, rates, depth):
    best = np.full(budget+1, -np.inf)

    def visit(t, awards, bids):
        if t == len(rates):
            best[sum(awards)] = max(best[sum(awards)], awards @ rates)
            return
        available = budget - sum(awards[:-1]) - (bids[-1] if t else 0)
        submitted = min(power, available)
        for fill in range(min(submitted, depth[t])+1):
            visit(t+1, [*awards, fill], [*bids, submitted])

    visit(0, [], [])
    return best


class ScheduledTest(unittest.TestCase):
    def test_exact_directional_quantity_values_and_witnesses(self):
        pay = np.array([4.3, -9., 7., 13., .7, 2.])
        depth = np.array([5, 1, 0, 3, 5, 2])
        for power, budget in product((1, 3, 5), (0, 2, 4, 8, 12)):
            table = directional(budget, power, pay, depth)
            expected = exhaustive(budget, power, pay, depth)
            np.testing.assert_allclose(table[0], expected)
            for amount in np.flatnonzero(np.isfinite(expected)):
                awards = trace(table, amount)
                self.assertAlmostEqual(awards @ pay, expected[amount])
                self.assertTrue((awards <= depth).all())

    def test_do_not_reuse_the_previous_auction_before_receipt(self):
        c = sample(budget=(3, 6))
        desired = np.zeros((len(c.da), 2), dtype=int)
        desired[2:4, 0] = 3
        bids, wins = submit(c, desired, np.tile([123., 0.], (len(c.da), 1)), desired)
        np.testing.assert_array_equal(bids[1:5, 0], [3, 0, 3, 0])
        self.assertEqual(wins[2, 0], 0)
        self.assertEqual(wins[3, 0], 3)
        bids[2, 0] = 1
        with self.assertRaisesRegex(ValueError, "Pending"):
            certify(c, bids, wins)

    def test_ramp_crossing_and_ptr_settled_only_once(self):
        c = sample(20, budget=(30, 30))
        wins = np.zeros((len(c.da), 2), dtype=int)
        wins[1:3] = [[20, 0], [0, 20]]
        prices = np.full_like(wins, 100.)
        r = settle(c, wins, prices)
        self.assertEqual(r["up_eur"], 500.)
        self.assertEqual(r["down_eur"], -500.)
        self.assertAlmostEqual(r["wear_eur"], -5.*(5.-20./24.))
        self.assertGreater(r["ptr_mwh"], 0.)
        self.assertLess(r["terminal_error_mwh"], 1e-7)
        wins[0] = [1, 0]
        with self.assertRaises(ValueError):
            settle(c, wins, prices)

    def test_bound_covers_all_two_sided_price_choices(self):
        c = sample(power=2, periods=3, budget=(3, 4))
        prices = np.zeros((len(c.da), 2))
        prices[c.active] = np.array([100., -90., 70.])[:, None]
        caps = np.full_like(prices, 2, dtype=int)
        _, best, upper, _ = potential(c, prices, caps)
        actual = []
        for offers in product(range(-2, 3), repeat=3):
            desired = np.zeros_like(caps)
            desired[c.active] = np.maximum(0, np.array(offers)[:, None]*[1, -1])
            _, wins = submit(c, desired, np.tile([10., 0.], (len(c.da), 1)), caps)
            actual.append(settle(c, wins, prices)["net_eur"])
        self.assertGreaterEqual(upper+1e-7, max(actual))
        self.assertLessEqual(best[2]["net_eur"], max(actual)+1e-7)

    def test_future_settlements_cannot_affect_quotes_or_previous_bids(self):
        c = sample()
        prices = np.full((len(c.da), 2), 300.)
        caps = np.full_like(prices, 3, dtype=int)
        bids, wins = causal(c, prices, caps)
        prices[2:] = -400.
        other, realized = causal(replace(c, settlement=-c.settlement), prices, caps)
        np.testing.assert_array_equal(other[:4], bids[:4])
        self.assertFalse(np.array_equal(wins, realized))

    def test_no_service_and_invalid_price(self):
        c = sample(budget=(0, 0))
        prices = np.full((len(c.da), 2), 160.)
        caps = np.full_like(prices, 2, dtype=int)
        base, _, bound, gross = potential(replace(c, ready=False), prices, caps)
        self.assertEqual(base[2]["net_eur"]+bound+gross, 0.)
        prices[2, 0] = 170.
        with self.assertRaises(ValueError):
            potential(c, prices, caps)
