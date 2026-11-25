import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.day_ahead_recourse import TwoDayPaths, paired_history, solve_recourse
from bess_optimizer.dispatch import Battery, PrefixCashLimit, TradingCosts, make_solver


class DayAheadRecourseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_tomorrow_branch_uses_the_updated_forecast_and_ignores_actual_prices(self):
        dates = pd.date_range("2026-07-01", periods=12)
        timeline = pd.date_range("2026-07-01", periods=12 * 96, freq="15min", tz="UTC")
        frame = pd.DataFrame({"date": dates.repeat(96), "quarter": np.tile(np.arange(96), 12), "delivery_utc": timeline,
                              "price_eur_mwh": 10., "known_at": timeline})
        fresh = np.repeat(np.arange(12.) ** 2, 96)
        early = pd.Series(0., index=timeline)
        fitted = SimpleNamespace(calibration=frame, shifted=np.broadcast_to(fresh[:, None], (len(fresh), 9)),
                                 forecast=SimpleNamespace(offsets=np.zeros(9), residual_dates=dates,
                                                          residual_paths=np.full((len(dates), 96), .5)),
                                 audit={"calibration_cutoff_utc": "2026-07-13T00:00:00Z"})
        before = paired_history(fitted, early)
        fitted.calibration = frame.assign(price_eur_mwh=np.arange(len(frame)))
        after = paired_history(fitted, early)
        self.assertEqual(before.audit["calibration_pairs"], 11)
        np.testing.assert_array_equal(before.branches, after.branches)
        self.assertFalse(np.array_equal(before.errors, after.errors))

    def test_today_is_a_single_commitment_and_the_cash_limit_binds(self):
        asset = Battery(1., 1., 1., 0., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        guard = PrefixCashLimit(np.array([[50.], [20.]]), np.zeros(2), 20.)
        paths = TwoDayPaths(np.array([[10.], [10.]]), np.array([[100.], [150.]]), np.array([0, 1]))
        for update in (False, True):
            result, status = solve_recourse(paths, np.ones(1), np.ones(1), asset, costs, self.solver, (0., 1.), guard,
                                            allow_replan=update, risk_weight=.1, tail_probability=.1, time_limit=5.)
            self.assertEqual(status, "Optimal")
            self.assertEqual(len(result.imported_mwh), 1)
            self.assertAlmostEqual(result.imported_mwh[0], .4)
            self.assertAlmostEqual(result.soc_mwh[-1], .4)

    def test_two_day_tail_risk_can_rule_out_a_positive_average_carry(self):
        asset = Battery(1., 1., 1., 0., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        guard = PrefixCashLimit(np.array([[20.], [20.]]), np.zeros(2), 20.)
        paths = TwoDayPaths(np.array([[20.], [20.]]), np.array([[0.], [100.]]), np.array([0, 0]))
        args = paths, np.ones(1), np.ones(1), asset, costs, self.solver, (0., 1.), guard
        neutral, _ = solve_recourse(*args, allow_replan=False, risk_weight=0., tail_probability=.1, time_limit=5.)
        protected, _ = solve_recourse(*args, allow_replan=True, risk_weight=1., tail_probability=.1, time_limit=5.)
        self.assertAlmostEqual(neutral.imported_mwh[0], 1.)
        self.assertAlmostEqual(protected.imported_mwh[0], 0.)
