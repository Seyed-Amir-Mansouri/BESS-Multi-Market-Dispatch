import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_gate_diagnosis import realized_inputs
from bess_optimizer.dispatch import Battery
from bess_optimizer.five_market_benchmark import auction_opportunities
from bess_optimizer.ida1 import AuctionAssumptions


class AuctionGateDiagnosisTest(unittest.TestCase):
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
