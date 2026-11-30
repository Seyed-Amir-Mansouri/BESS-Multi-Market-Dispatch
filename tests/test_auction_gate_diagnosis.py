import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_gate_diagnosis import day_ahead_price_factors, linked_day_ahead_plans, realized_inputs, reveal_execution
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import auction_opportunities
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics


class AuctionGateDiagnosisTest(unittest.TestCase):
    def test_day_ahead_factors_separate_spread_from_the_daily_price_level(self):
        schedule = pd.DataFrame({"q50": [40., 45., 50.], "price_eur_mwh": [55., 70., 110.]})
        factors = day_ahead_price_factors(schedule)
        np.testing.assert_allclose(factors["level"], [65., 70., 75.])
        np.testing.assert_allclose(factors["shape"], [30., 45., 85.])

    def test_linked_day_ahead_plans_match_charge_at_block_edges(self):
        days = pd.date_range("2026-04-01", periods=2)
        sessions = {day: pd.DataFrame({"price_eur_mwh": [price] * 2, "duration_minutes": [15.] * 2})
                    for day, price in zip(days, (5., 100.), strict=True)}
        control = pd.DataFrame({"opening_soc_mwh": [1., 1.], "closing_soc_mwh": [1., 1.]}, index=days)
        battery = Battery(usable_mwh=2., initial_soc_mwh=1., charge_efficiency=1., discharge_efficiency=1.)
        plan = dict(linked_day_ahead_plans(days, sessions, control, battery, TradingCosts(), (.5, 1.5), make_solver("highs")))
        self.assertAlmostEqual(plan[days[0]][1].initial_soc_mwh, 1.)
        self.assertAlmostEqual(plan[days[0]][1].target_soc_mwh, 1.5)
        self.assertAlmostEqual(plan[days[1]][1].initial_soc_mwh, 1.5)
        self.assertAlmostEqual(plan[days[1]][1].target_soc_mwh, 1.)

    def test_execution_probe_retains_price_uncertainty_inside_executable_quote_limits(self):
        assumptions = AuctionAssumptions()
        forecasts = np.array([[10., 10.], [80., 80.], [200., 200.]])
        volume = np.full((2, 2), 1000.)
        original = estimate_bid_economics(np.full(2, 80.), np.full((2, 9), 80.), forecasts, volume,
                                          np.zeros(2), Battery(), TradingCosts(), assumptions)
        executed = reveal_execution(original, np.array([82., 85.]), np.arange(2), np.ones(2, dtype=bool),
                                    np.array([[1.6, 1.6], [.6, .7]]), assumptions)
        np.testing.assert_allclose(executed.buy_fill, [1., .5])
        np.testing.assert_allclose(executed.sell_fill, [1., 1.])
        np.testing.assert_allclose(executed.price_paths, [[75., 85.], [80., 85.], [85., 85.]])
        np.testing.assert_allclose(executed.buy_cap, [1.6, 1.6])
        np.testing.assert_allclose(executed.sell_cap, [.6, .7])

    def test_counterfactual_preserves_marginal_fills_and_excludes_cancelled_products(self):
        timeline = pd.date_range("2026-04-01T12:00Z", periods=2, freq="15min")
        rows = pd.DataFrame({"ida_status": ["cleared", "cancelled"], "ida_price": [85., 123.],
                             "ida_sell_volume": [80., 500.], "ida_buy_volume": [60., 500.]}, index=timeline)
        quantiles = np.full((2, 9), 80.)
        depth = np.full((2, 2), 1000.)
        stage = (rows, quantiles, (depth, np.zeros(2), quantiles[:, 4][None, :]))
        assumptions = AuctionAssumptions()
        opportunities = {order.period: order for order in auction_opportunities(stage, timeline, Battery(), assumptions)}
        prices, liquidity, executable, known = realized_inputs(stage, opportunities, timeline, assumptions)
        np.testing.assert_equal(prices, [[85., 0.]])
        np.testing.assert_equal(known, [True, False])
        np.testing.assert_allclose(liquidity, [[.8, 0.], [.6, 0.]])
        np.testing.assert_allclose(executable, [[1.6, 0.], [.6, 0.]])


if __name__ == "__main__":
    unittest.main()
