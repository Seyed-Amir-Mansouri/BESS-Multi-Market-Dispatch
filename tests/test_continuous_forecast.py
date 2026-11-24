import unittest

import numpy as np
import pandas as pd

from bess_optimizer.continuous_forecast import expiry_cutoff, fit_endpoints, window_features, window_outcomes
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.ida1 import AuctionAssumptions, estimate_bid_economics


class ContinuousForecastTest(unittest.TestCase):
    def test_quote_forecast_separates_observed_prints_from_the_outcome_window(self):
        decision = pd.Timestamp("2026-08-16T19:00:00Z")
        timeline = pd.date_range("2026-08-16T21:00:00Z", periods=2, freq="15min")
        expires = decision + pd.Timedelta(minutes=15)
        closes = pd.DatetimeIndex([expires, expires])
        prior = decision - pd.Timedelta(seconds=45)
        features = window_features(timeline, decision, expires, closes, np.array([30., 30.]),
                                   np.full((2, 9), 20.), np.full((2, 2), 30.), {0: prior, 1: prior}, .01)
        np.testing.assert_array_equal(features["window_minutes"], [15., 15.])
        np.testing.assert_array_equal(features["recent_eur_mwh"], [20., 20.])
        with self.assertRaisesRegex(ValueError, "precede the decision"):
            window_features(timeline, decision, expires, closes, np.array([30., 30.]), np.full((2, 9), 20.),
                            np.full((2, 2), 30.), {0: decision, 1: prior}, .01)
        stamps = pd.DatetimeIndex([prior, decision, decision + pd.Timedelta(seconds=2), expires]).as_unit("ns").asi8
        tape = {0: (stamps, np.array([1000., 1000., 18., 1000.]), np.array([100., 100., 10., 100.])),
                1: (stamps, np.array([1000., 1000., 18., 1000.]), np.array([100., 100., 8., 100.]))}
        outcomes = window_outcomes(features, tape, decision, expires, closes, .01)
        np.testing.assert_array_equal(outcomes["active"], [True, False])
        self.assertEqual(outcomes["price_eur_mwh"].iat[0], 18.)
        self.assertTrue(np.isnan(outcomes["price_eur_mwh"].iat[1]))

    def test_training_and_calibration_exclude_unfinished_order_windows(self):
        first_calibration, first_test = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-08-01")

        def previous_windows(day):
            gate = expiry_cutoff(day)
            return pd.DataFrame({"date": [day - pd.Timedelta(days=1)] * 2,
                                 "expiry": [gate, gate + pd.Timedelta(seconds=1)]})

        train, cal = fit_endpoints(previous_windows(first_calibration), previous_windows(first_test), first_calibration, first_test)
        self.assertEqual(train["expiry"].tolist(), [expiry_cutoff(first_calibration)])
        self.assertEqual(cal["expiry"].tolist(), [expiry_cutoff(first_test)])

    def test_dry_scenario_cannot_accept_a_bid_at_any_price(self):
        reference = np.array([50.])
        forecasts = np.repeat(reference[:, None], 9, axis=1)
        paths = np.array([[25.], [25.]])
        estimate = estimate_bid_economics(reference, forecasts, paths, np.full((1, 2), 20.), np.zeros(2),
                                           Battery(), TradingCosts(), AuctionAssumptions(), settle_at_limit=True,
                                           activity_paths=np.array([[True], [False]]))
        np.testing.assert_array_equal(estimate.buy_paths, [[1.], [0.]])
        np.testing.assert_array_equal(estimate.buy_fill, [.5])
