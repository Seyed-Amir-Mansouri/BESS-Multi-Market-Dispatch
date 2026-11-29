import unittest

import numpy as np
import pandas as pd

from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.intraday_quarter_study import FEATURES, features, fill_forecast_scores


class IntradayQuarterStudyTest(unittest.TestCase):
    def test_predictors_exclude_current_results_and_settlement(self):
        rows = pd.DataFrame({"quarter": [49, 50], "da_price": [25., 30.], "ida1_known_spread": [2., np.nan],
                             "ida_price": [150., 200.], "ida_sell_volume": [1000., 2000.],
                             "imbalance_up": [90., 95.], "imbalance_down": [110., 115.]})
        estimates = np.array([[20., 23., 25., 30., 35., 40., 45., 50., 55.]] * 2)
        result = features(rows, estimates)
        self.assertEqual(tuple(result.columns), FEATURES)
        np.testing.assert_equal(result["forecast_median"].to_numpy(), [35., 35.])
        np.testing.assert_equal(result["forecast_downside"].to_numpy(), [10., 10.])
        np.testing.assert_equal(result["forecast_upside"].to_numpy(), [10., 10.])
        changed = rows.assign(ida_price=-50., ida_sell_volume=300., imbalance_up=0., imbalance_down=0.)
        pd.testing.assert_frame_equal(result, features(changed, estimates))

    def test_fill_probabilities_use_the_submitted_quote_and_skip_cancelled_contracts(self):
        rows = pd.DataFrame({"ida_price": [55., 35., 40.], "ida_status": ["cleared", "cleared", "cancelled"]})
        # A median of 50 produces an original buy limit of 55 and a sell limit of 45.
        estimates = np.full((3, 9), 50.)
        paths = np.array([[50., 40., 100.], [60., 60., 100.]])
        scores = fill_forecast_scores((rows, estimates, None), paths, AuctionAssumptions())
        self.assertEqual(scores, {"priced_quarters": 2, "buy_fill_squared_error": .25, "sell_fill_squared_error": .25})


if __name__ == "__main__":
    unittest.main()
