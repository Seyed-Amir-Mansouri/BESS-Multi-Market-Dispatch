import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.weighted_price_timing import dispatch_weights, match_daily_level


class WeightedPriceTimingTest(unittest.TestCase):
    def test_weights_favor_feasible_trades_without_reweighting_whole_days(self):
        time = pd.date_range("2026-02-01", periods=4, freq="15min", tz="UTC")
        first = pd.DataFrame({"date": pd.Timestamp("2026-02-01"), "delivery_utc": time, "price_eur_mwh": [30., 0., 100., 70.]})
        second = first.assign(date=pd.Timestamp("2026-02-02"), delivery_utc=time + pd.Timedelta(days=1), price_eur_mwh=20.)
        train = pd.concat([first, second], ignore_index=True).iloc[[2, 5, 1, 6, 3, 4, 0, 7]]
        battery = Battery(5., 5., 1., 0., 1., 1.)
        weights, traded = dispatch_weights(train, battery, TradingCosts(), make_solver("highs"))
        result = train.assign(weight=weights).sort_index()
        self.assertEqual(traded, 2)
        np.testing.assert_allclose(result.groupby("date")["weight"].mean(), 1.)
        self.assertGreater(result["weight"].iat[1], result["weight"].iat[0])
        self.assertGreater(result["weight"].iat[2], result["weight"].iat[3])
        np.testing.assert_allclose(result["weight"].iloc[4:], 1.)

        sales_first, _ = dispatch_weights(train, battery, TradingCosts(), make_solver("highs"), charge_weight=1., discharge_weight=3.)
        adjusted = train.assign(weight=sales_first).sort_index()
        np.testing.assert_allclose(adjusted.groupby("date")["weight"].mean(), 1.)
        self.assertGreater(adjusted["weight"].iat[2], adjusted["weight"].iat[1])

    def test_daily_price_level_adjustment_preserves_candidate_spreads(self):
        days = pd.Series(pd.date_range("2026-08-01", periods=2).repeat(3))
        result = match_daily_level(np.array([10., 0., 20., 70., 60., 50.]), np.array([30., 45., 70., 10., 20., 30.]), days)
        np.testing.assert_array_equal(result, [45., 35., 55., 30., 20., 10.])
