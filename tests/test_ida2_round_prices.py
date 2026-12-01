import unittest

import numpy as np
import pandas as pd

from experiments.ida2_quote_odds import calibrated_paths, calibration_labels, quote_distribution, round_features
from experiments.ida2_round_prices import completed_rounds, round_calendar
from experiments.ida2_round_replay import recent_shift


class Ida2RoundPricesTests(unittest.TestCase):
    def test_round_closing_times_follow_the_two_schedules(self):
        earlier, step = round_calendar(pd.Timestamp("2026-03-10"))
        self.assertEqual(step, 60)
        self.assertEqual(earlier.loc[23], pd.Timestamp("2026-03-10T20:00Z"))
        self.assertEqual(earlier.loc[24], pd.Timestamp("2026-03-10T21:00Z"))
        later, step = round_calendar(pd.Timestamp("2026-10-12"))
        self.assertEqual(step, 15)
        self.assertEqual(later.loc[92], pd.Timestamp("2026-10-12T19:45Z"))
        self.assertEqual(later.loc[93], pd.Timestamp("2026-10-12T20:00Z"))
        self.assertIsNone(round_calendar(pd.Timestamp("2026-09-22")))
        self.assertIsNone(round_calendar(pd.Timestamp("2026-10-25")))

    def test_only_completed_pre_gate_rounds_for_tomorrow_are_used(self):
        report = ("OMIE - Mercado de electricidad;Fecha Emisión :10/03/2026 - 22:55;;10/03/2026;Weighted round prices;\n\n"
                  "Fecha;Ronda;Periodo;MedioES;MedioPT;\n"
                  "10/03/26;23;96;111,70;0;\n"
                  "11/03/26;18;5;64,00;0;\n"
                  "11/03/26;22;1;0;44,10;\n"
                  "11/03/26;23;1;-7,21;0;\n"
                  "11/03/26;24;1;250,00;0;\n").encode("latin-1")
        rows = completed_rounds(pd.Timestamp("2026-03-10"), report)
        self.assertEqual(rows["price_eur_mwh"].tolist(), [-7.21])
        self.assertEqual(rows["delivery_utc"].iat[0], pd.Timestamp("2026-03-10T23:00Z"))
        self.assertEqual(rows["round_end_utc"].iat[0], pd.Timestamp("2026-03-10T20:00Z"))
        self.assertGreater(rows["archive_release_utc"].iat[0], rows["cutoff_utc"].iat[0])

    def test_missing_prices_need_neighbor_support_to_shift(self):
        median = np.full(8, 50.)
        prices = np.full(8, np.nan)
        hours = np.full(8, np.nan)
        prices[2], hours[2] = 62., 1.
        adjustment = recent_shift(median, prices, hours)
        self.assertGreater(adjustment[2], 0.)
        self.assertEqual(adjustment[3], 0.)
        prices[4], hours[4] = 61., 1.
        self.assertGreater(recent_shift(median, prices, hours)[3], 0.)


class Ida2QuoteOddsTests(unittest.TestCase):
    def test_quote_touches_use_partial_acceptance_and_keep_total_training_weight(self):
        prices = np.array([43., 45., 50., 55., 59.])
        indices, labels, weight = calibration_labels(prices, np.full(5, 45.), np.full(5, 55.), .5)
        np.testing.assert_array_equal(indices, [0, 1, 2, 3, 4, 1, 3])
        np.testing.assert_array_equal(labels, [0, 1, 1, 1, 2, 0, 2])
        np.testing.assert_array_equal(weight, [1., .5, 1., .5, 1., .5, .5])

    def test_centering_prices_preserves_the_fill_bands_and_rank_order(self):
        estimates = np.array([[30., 34., 38., 42., 50., 58., 62., 66., 70.]])
        low, high = np.array([45.]), np.array([55.])
        distribution = (*quote_distribution(estimates, low, high), low, high)
        paths = np.array([[42.], [64.], [57.], [47.], [35.], [52.]])
        probabilities = np.array([[.15, .55, .30]])
        generic = calibrated_paths(paths, estimates, distribution, probabilities)
        centered = calibrated_paths(paths, estimates, distribution, probabilities, center=True)
        np.testing.assert_array_equal(generic < low, centered < low)
        np.testing.assert_array_equal(generic > high, centered > high)
        np.testing.assert_array_equal(np.argsort(paths, axis=0), np.argsort(generic, axis=0))

    def test_round_features_are_price_errors_with_missing_contracts_preserved(self):
        index = pd.date_range("2026-03-10T23:00Z", periods=2, freq="15min")
        context = pd.DataFrame({"price_eur_mwh": [70.], "age": [1.], "wide": [65.]}, index=index[1:]), "sample"
        estimates = np.full((2, 9), 60.)
        features = round_features(index, estimates, context)
        np.testing.assert_array_equal(features, [[np.nan, np.nan, np.nan], [10., 1., 5.]])
