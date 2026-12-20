from dataclasses import replace
from itertools import product
import unittest

import gurobipy as gp
import numpy as np
import pandas as pd

from experiments.recovery_afrr_report import check
from experiments.recovery_afrr_standalone import (
    GUARDS, LATE, handoff, prepare, recovery_knots, screens, settle, solve, validate,
)
from experiments.recovery_capacity_books import strict_frontier, verify_frontier


def day_for_test(n=12, opening=20., closing=20.):
    data = pd.DataFrame(dict(date="2025-11-01", delivery_utc=pd.date_range("2025-10-31T23:00Z", periods=n, freq="15min"),
                             opening_mwh=opening, closing_mwh=closing, status="confirmed", price_eur_mwh=40.,
                             duty_up=.1, duty_down=.12, profile_up=.3, profile_down=.4,
                             rate_up=70., rate_down=20., imbalance_up=np.arange(n)*15.-95.,
                             imbalance_down=np.arange(n)*12.-55.))
    quote = np.zeros((n, 2, 21), dtype=int)
    quote[:, 0, 1:] = 110
    quote[:, 1, 1:] = 95
    return prepare(data, (quote, quote*np.arange(21), np.full((n, 2), 1.1)), "matched")


class CapacityTest(unittest.TestCase):
    def test_strict_price_and_exact_volume(self):
        price = np.array([4., 1., 4., 2.])
        volume = np.array([1., 2., 2., 3.])
        quote, cash = strict_frontier(price, volume, 7., 4.)
        verify_frontier(price, volume, 7., quote, cash)
        # One MW leaves a partial 4-euro block. Two remove all marginal MW.
        self.assertEqual(list(quote[:9]), [0, 399, 399, 199, 199, 199, 99, 99, 0])
        self.assertEqual(list(cash[:9]), [0, 400, 798, 600, 800, 995, 600, 693, 0])

    def test_minimum_cent_and_invalid_data(self):
        px, mw = np.array([.01, .02]), np.array([5., 4.])
        quote, _ = strict_frontier(px, mw, 6., .02)
        self.assertEqual(quote[1], 1)
        self.assertFalse(quote[2:].any())
        for price, size, target, clear in [(px, mw, 10., .02), (px, mw, 4., .02),
                                            (px, -mw, 0., 0.), (px+.001, mw, 5., .01)]:
            with self.assertRaises(ValueError):
                strict_frontier(price, size, target, clear)

    def test_handoff_cannot_sell_or_buy_a_round_trip(self):
        self.assertFalse(handoff(12, 20., 20.).any())
        self.assertAlmostEqual(handoff(12, 30., 10.).sum(), 19.)
        self.assertAlmostEqual(handoff(12, 10., 30.).sum(), -20./.95)
        with self.assertRaises(ValueError):
            handoff(LATE+1, 0., 40.)

    def test_screens_share_aggregate_power(self):
        d = day_for_test(opening=30.)
        self.assertEqual(d.first, 2)
        self.assertAlmostEqual(screens(d)["displaced_eur"], 5*22.)
        self.assertEqual(screens(replace(d, eligible=False))["displaced_eur"], 0.)

    def test_no_access_and_sealed_periods(self):
        d = day_for_test(opening=30.)
        q = np.zeros_like(d.fractions, dtype=int)
        for t in (0, d.end, -1):
            q[t, 0] = 1
            with self.assertRaises(ValueError):
                validate(d, "reachable", q)
            q[t, 0] = 0
        q[d.first] = [11, 10]
        with self.assertRaises(ValueError):
            validate(d, "reachable", q)
        q[d.first] = [2, 1]
        with self.assertRaises(ValueError):
            validate(replace(d, eligible=False), "original", q)
        r = solve(replace(d, eligible=False), "firm", None)["net"][1]
        self.assertEqual(r["net_eur"], 0.)
        self.assertAlmostEqual(r["including_transfer_eur"], 9.5 * (40.-5.))

    def test_directional_exposure_cannot_use_offsetting_awards(self):
        d = day_for_test(n=30)
        q = np.zeros_like(d.fractions, dtype=int)
        q[:8] = [10, 10]
        validate(d, "reachable", q)
        for guard in ("original", "firm"):
            with self.assertRaises(ValueError):
                validate(d, guard, q)
        q[:d.end] = [10, 10]
        with self.assertRaisesRegex(ValueError, "realized"):
            validate(d, "reachable", q)

    def test_repair_knots_reconcile_to_both_directions_and_partial_last_steps(self):
        d = day_for_test()
        x, y = recovery_knots(d.settlement)
        for side in (0, 1):
            for mw in (1, 9, 20):
                q = np.zeros_like(d.fractions, dtype=int)
                q[:6, side] = mw
                r = settle(d, "reachable", q)
                error = .95*r["down_mwh"] - r["up_mwh"]/.95
                self.assertAlmostEqual(np.interp(error, x, y), r["imbalance_eur"] - 5.*r["recovery_export_mwh"])
                check(d, q, dict(r, **screens(d), eligible=True, guard="reachable",
                                 objective="net", seconds=1., upper_eur=r["net_eur"]))
                with self.assertRaisesRegex(ValueError, "metrics"):
                    check(d, q, dict(r, **screens(d), eligible=True, guard="reachable", net_eur=r["net_eur"]+1.,
                                     objective="net", seconds=1., upper_eur=r["net_eur"]))

    def test_small_optimizer_against_exhaustive_enumeration(self):
        d = day_for_test(n=LATE+1)
        d.payments[0, 0, 4:] *= .6
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            try:
                env.start()
            except gp.GurobiError as exc:
                self.skipTest(f"Local solver unavailable ({exc.errno})")
            for guard in GUARDS:
                expected = [0., 0.]
                for up, down in product(range(21), repeat=2):
                    if up+down > 20 or (guard == "original" and (up > 7 or down > 8)):
                        continue
                    q = np.zeros_like(d.fractions, dtype=int)
                    q[0] = [up, down]
                    r = settle(d, guard, q)
                    expected = np.maximum(expected, [r["capacity_eur"], r["net_eur"]])
                result = solve(d, guard, env, seconds=5.)
                self.assertAlmostEqual(result["gross"][1]["capacity_eur"], expected[0])
                self.assertAlmostEqual(result["net"][1]["net_eur"], expected[1])
