from dataclasses import replace
from itertools import product
import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.mfrr_scheduled_hindsight import solve
from experiments.mfrr_scheduled_sensitivity import delivery_stress, grouped
from experiments.mfrr_scheduled_replay import (
    ETA, SCENARIOS, SIGN, account, boards, capacity, clocks, dispatch, execution, initial_orders,
    positive_ramp, recover, settle, shape,
)


def example():
    day = pd.Timestamp("2026-03-29")
    grid = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
    return pd.DataFrame(dict(
        date="2026-03-29", delivery_utc=grid, da_known_at="2026-03-28T13:00:00Z",
        ida2_submitted=False, ida2_issue=pd.NaT, ida3_submitted=False, ida3_issue=pd.NaT,
        da_mwh=0., ida2_filled_mwh=0., ida3_filled_mwh=0., scheduled_mwh=0.,
        opening_mwh=20., closing_mwh=20., recovery_period=np.arange(len(grid)) >= len(grid) - 5,
        award_up_mw=0., award_down_mw=0., duty_up=0., duty_down=0., price_eur_mwh=40.,
        imported_mwh=0., exported_mwh=0., delivered_up_mwh=0., delivered_down_mwh=0.,
        imbalance_up=20., imbalance_down=90., cash_Imbalance=0., final_import_fee_eur=0., net_eur=0.,
        **{"cash_Battery costs": 0.}))


class TestScheduledCalls(unittest.TestCase):
    def setUp(self):
        self.rows = example()
        self.gate = clocks(self.rows)
        self.n = len(self.rows)
        self.zero = np.zeros(self.n)
        self.account = account(self.rows, self.gate)
        self.prices = np.full((self.n, 2), 90.)
        self.volume = np.full((self.n, 2), 20, dtype=int)

    def test_receipt_delays_and_spring_clock(self):
        self.assertEqual(self.n, 92)
        self.assertEqual(self.gate.noon, 44)
        self.assertTrue(self.gate.ready)
        self.assertEqual(self.gate.initial, pd.Timestamp("2026-03-28T21:55Z"))
        for changes in (dict(da_known_at=pd.NaT), dict(ida2_submitted=True),
                        dict(ida2_submitted=True, ida2_issue="2026-03-28T21:50Z")):
            self.assertFalse(clocks(self.rows.assign(**changes)).ready)
        pending = clocks(self.rows.assign(ida3_submitted=True))
        self.assertTrue(pd.isna(pending.release))
        with self.assertRaises(ValueError):
            clocks(self.rows.assign(ida3_filled_mwh=1.))

    def test_pending_ida3_cannot_change_earlier_decisions(self):
        data = self.rows.assign(ida3_submitted=True, ida3_issue="2026-03-29T10:00Z")
        gate = clocks(data)
        e, f = boards(data, gate, "recovery")
        data.loc[70, "ida3_filled_mwh"] = 1.
        e2, f2 = boards(data, gate, "recovery")
        np.testing.assert_array_equal(e.power, e2.power)
        np.testing.assert_array_equal(e.quotes, e2.quotes)
        np.testing.assert_array_equal(e.slack, e2.slack)
        self.assertFalse(np.array_equal(f.power, f2.power))
        left = dispatch(e, f, gate, self.prices, self.volume, self.volume, "competitive")
        right = dispatch(e2, f2, gate, self.prices, self.volume, self.volume, "competitive")
        mask = gate.decisions <= gate.release
        for a, b in zip(left, right, strict=True):
            np.testing.assert_array_equal(a[mask], b[mask])

    def test_ramp_crossing_and_charge(self):
        ramp = positive_ramp(np.array([-5., 3., -2., 4.]), np.array([5., -1., -1., 2.]))
        np.testing.assert_allclose(ramp, [1.25, 1.125, 0., 3.])
        step = self.zero.copy()
        step[6] = 4
        bought, sold, _, _ = shape(self.zero, step, self.zero, self.zero)
        np.testing.assert_allclose(sold[5:8], [1 / 12, 10 / 12, 1 / 12])
        self.assertAlmostEqual(bought.sum(), 0.)
        step[7] = -4
        bought, sold, _, _ = shape(self.zero, step, self.zero, self.zero)
        self.assertAlmostEqual(sold.sum(), bought.sum())
        self.assertLess(sold.sum(), 1.)
        with self.assertRaises(ValueError):
            shape(self.zero, step, self.zero + 18., self.zero)
        with self.assertRaises(ValueError):
            shape(self.zero, step, self.zero, self.zero + 1.)
        step[0] = 1
        with self.assertRaises(ValueError):
            shape(self.zero, step, self.zero, self.zero)

    def test_repair_keeps_original_schedule_when_no_extra_action(self):
        for spread in (False, True):
            scheduled = np.array([2., -2., .75])
            opening = 20 + 2.75 / ETA - 2 * ETA
            np.testing.assert_allclose(recover(opening, 20., scheduled, spread), scheduled)
            fixed = recover(opening + 1.2, 20., scheduled, spread)
            self.assertAlmostEqual(opening + 1.2 - np.sum(np.where(fixed >= 0, fixed / ETA, fixed * ETA)), 20.)
        np.testing.assert_allclose(recover(21., 20., np.zeros(2), True), [.475, .475])
        np.testing.assert_allclose(recover(21., 20., np.zeros(2), False), [0., .95])
        with self.assertRaises(ValueError):
            recover(40., 0., np.zeros(1))

    def test_scheduled_cash_once_and_metered_correction(self):
        awards = np.zeros_like(self.volume)
        awards[20, 0] = 4
        result = settle(self.account, awards, self.prices)
        self.assertAlmostEqual(result["up_mwh"], 1.)
        self.assertAlmostEqual(result["mfrr_cash_eur"], 90.)
        self.assertAlmostEqual(result["recovery_delta_eur"], -90. / ETA**2)
        self.assertAlmostEqual(result["wear_delta_eur"], -5.)
        self.assertAlmostEqual(result["closing_mwh"], 20.)
        self.assertAlmostEqual(result["gain_eur"], 85. - 90 / ETA**2)
        self.assertAlmostEqual(result["ptr_absolute_mwh"], 1 / 3)
        awards[self.gate.recovery - 1, 0] = 1
        with self.assertRaises(ValueError):
            settle(self.account, awards, self.prices)

    def test_first_book_safe_and_preceding_award_is_still_unknown(self):
        early, _ = boards(self.rows, self.gate, "day-ahead")
        stubs = initial_orders(early)
        self.assertTrue((stubs.sum(axis=0) <= 7).all())
        _, board = boards(self.rows, self.gate, "day-ahead")
        first = dispatch(board, board, self.gate, self.prices, self.volume, self.volume, "competitive")
        alternative = self.prices.copy()
        alternative[1] = -40.
        second = dispatch(board, board, self.gate, alternative, self.volume, self.volume, "competitive")
        self.assertNotEqual(first[2][1].tolist(), second[2][1].tolist())
        np.testing.assert_array_equal(first[0][:3], second[0][:3])
        self.assertNotEqual(first[0][3].tolist(), second[0][3].tolist())

    def test_partial_depth_and_price_strictness(self):
        def activate(price, scenario):
            return execution(np.array([5, 5]), np.array([50., 40.]), np.array([price, price]),
                             np.array([9, 8]), np.array([3, 1]), scenario, 1, 4)
        self.assertEqual(activate(50.99, "competitive").tolist(), [0, 0])
        self.assertEqual(activate(51., "half").tolist(), [2, 0])
        self.assertEqual(activate(52., "depth").tolist(), [3, 0])
        self.assertEqual(activate(39., "depth").tolist(), [0, 1])
        self.assertEqual(activate(-1., "adverse").tolist(), [0, 0])
        self.assertEqual(activate(np.nan, "competitive").tolist(), [0, 0])

    def test_quotation_rejects_bad_energy_and_delivery_stress_covers_both_sides(self):
        x = self.zero.copy()
        x[5] = .25
        with self.assertRaises(ValueError):
            settle(self.account, np.column_stack([x, self.zero]), self.prices)
        stress = delivery_stress(self.rows)
        self.assertEqual(len(stress), 4)
        self.assertEqual(set(r["sign"] for r in stress), {1, -1})
        for r in stress:
            self.assertAlmostEqual(r["target_mwh"], r["closing_mwh"])

    def test_fee_and_month_sensitivity_uses_paired_differences(self):
        dates = pd.date_range("2025-11-01", periods=11, freq="MS")
        daily = pd.DataFrame(dict(method="protected", scenario="depth", date=dates.strftime("%Y-%m-%d"),
                                  up_mwh=1., down_mwh=.5, gain_eur=20.))
        record = grouped(daily).iloc[0]
        self.assertAlmostEqual(record.after_10_eur, 55.)
        self.assertAlmostEqual(record.block_low_eur, 220.)
        self.assertAlmostEqual(record.block_high_eur, 220.)
        self.assertAlmostEqual(record.excluding_best_month_eur, 200.)
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            grouped(pd.concat([daily, daily.iloc[:1]]))

    def test_hindsight_matches_exhaustive_bid_repricing(self):
        # Exhaustively enumerate three consecutive decisions with conflicting prices,
        # overlapping ramps and non-uniform recovery prices. The remaining gates have no depth.
        _, board = boards(self.rows, self.gate, "day-ahead")
        gate = replace(self.gate, release=self.gate.initial)
        account_test = replace(self.account, price_up=np.linspace(-30., 75., self.n),
                               price_down=np.linspace(90., -40., self.n))
        prices = self.prices.copy()
        prices[1:4] = np.array([150., -35., 125.])[:, None]
        volume = np.zeros_like(self.volume)
        volume[1:4] = [[3, 4], [3, 5], [5, 1]]
        depth = np.minimum(volume, 2)
        for scenario in SCENARIOS:
            for spread in (True, False):
                values = []
                for directions in product((-1, 0, 1), repeat=3):
                    awards = np.zeros_like(volume)
                    last = np.zeros(2, dtype=int)
                    for t, direction in enumerate(directions, 1):
                        sizes = capacity(board, t, awards[:t-1].sum(axis=0), last)
                        quote = np.where(SIGN == direction, prices[t] - SIGN * 5, SIGN * 2000.)
                        awards[t] = execution(sizes, quote, prices[t], volume[t], depth[t], scenario,
                                              pd.Timestamp(gate.label).toordinal(), t)
                        last = sizes
                    values.append(settle(account_test, awards, prices, spread=spread)["gain_eur"])
                _, value, _ = solve(account_test, board, board, gate, prices, volume, depth, scenario, spread=spread)
                self.assertAlmostEqual(value, max(values), places=6)
