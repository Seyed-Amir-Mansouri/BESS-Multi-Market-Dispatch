import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.day_ahead_study import (
    RECENT_SHAPE, SCALED_SHAPE, confirmed_prices, fit_published_forecast, recently_calibrated_prices,
)
from bess_optimizer.forecast import Forecast, QUANTILES, feature_frame, verified_day_ahead_lags
from bess_optimizer.fundamental_history import ARCHIVE_FIELDS, ARCHIVE_KEY, load_archive, saved_archive
from bess_optimizer.market import Market
from bess_optimizer.price_timing import apply_timing


class ConstantModel:
    def predict(self, frame, *, num_threads):
        return np.full(len(frame), 10.0)


class ForecastTest(unittest.TestCase):
    def test_fundamental_archive_uses_the_latest_receipt_strictly_before_each_gate(self):
        first, repeated = "2026-10-25T02:00+02:00", "2026-10-25T02:00+01:00"
        records = pd.DataFrame([
            (first, "2026-10-24T09:00Z", "demand_d1", 100.),
            (first, "2026-10-24T10:00Z", "demand_d1", 120.),
            (first, "2026-10-24T13:00Z", "demand_d1", 130.),
            (first, "2026-10-24T12:30Z", "wind_d1", 50.),
            (repeated, "2026-10-24T09:00Z", "demand_d1", 200.),
            (repeated, "2026-10-24T09:00Z", "wind_d1", 20.),
            (repeated, "2026-10-24T09:00Z", "solar_d1", 10.),
        ], columns=ARCHIVE_FIELDS)
        auctions = pd.DataFrame({"delivery_utc": [repeated, first], "market": "DA", "status": "cleared",
                                 "price_eur_mwh": 20., "volume_report_issued_at": "2026-10-24T11:00Z"})
        gas = pd.DataFrame({"gas_delivery_date": ["2026-10-24"], "gas_eur_mwh": [20.]})
        with TemporaryDirectory() as temp:
            path = Path(temp) / "archive.csv"
            records.to_csv(path, index=False)
            archive, metadata = load_archive(path)
            for market, expected in ((Market.DAY_AHEAD, 100.), (Market.IDA1, 120.), (Market.IDA2, 130.)):
                frame = feature_frame(auctions, pd.DataFrame(), gas, as_of=market, fundamental_archive=archive)
                self.assertEqual(frame["demand_d1"].tolist(), [expected, 200.])
                self.assertTrue(np.isnan(frame.at[0, "solar_d1"]))
                self.assertEqual(frame.at[1, "net_demand"], 170.)
            self.assertIsNotNone(saved_archive({ARCHIVE_KEY: metadata}))
            records.loc[0, "value"] = 1200.
            records.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "differs from the saved replay"):
                saved_archive({ARCHIVE_KEY: metadata})

    def test_day_ahead_refit_excludes_late_and_incomplete_results(self):
        days = pd.date_range("2026-06-26", "2026-07-04")
        first, end = pd.Timestamp("2026-07-01"), pd.Timestamp("2026-07-04")
        train_cutoff, score_cutoff = (pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())) for day in (first, end))
        frames = []
        for day in days:
            gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
            frames.append(pd.DataFrame({"date": day, "status": "cleared", "price_eur_mwh": 50.0,
                                        "delivery_utc": Market.DAY_AHEAD.periods(day.date()),
                                        "volume_report_issued_at": (gate + pd.Timedelta(hours=1)).isoformat()}))
        frames[1].loc[0, "volume_report_issued_at"] = train_cutoff.isoformat()
        frames[2].loc[0, "volume_report_issued_at"] = ""
        frames[3] = frames[3].iloc[:-1]
        frames[-2].loc[0, "volume_report_issued_at"] = score_cutoff.isoformat()
        history = pd.concat(frames, ignore_index=True)
        history["known_at"] = confirmed_prices(history)
        with patch("bess_optimizer.day_ahead_study.fit_forecast") as fit:
            _, calibration, audit = fit_published_forecast(history, first, end)
        training, _ = fit.call_args.args
        self.assertEqual(training["date"].unique().tolist(), [days[0], days[4]])
        self.assertEqual(calibration["date"].unique().tolist(), [days[5], days[6]])
        self.assertEqual(audit["training_days"], 2)

    def test_rolling_calibration_cannot_see_current_or_future_outcomes(self):
        calibration = pd.DataFrame({
            "date": pd.date_range("2026-07-22", periods=10).repeat(96),
            "price_anchor": 0.0, "price_eur_mwh": 15.0,
        })
        test = pd.DataFrame({
            "date": pd.date_range("2026-08-01", periods=3).repeat(96),
            "price_anchor": 0.0, "price_eur_mwh": 50.0,
        })
        for frame in (calibration, test):
            gates = pd.to_datetime(frame["date"].map(lambda day: Market.DAY_AHEAD.auction_gate(day.date())), utc=True)
            frame["known_at"] = gates + pd.Timedelta(hours=1)
        # The first test day's clearing report arrives exactly at the next gate.
        test.loc[:95, "known_at"] = pd.Timestamp(Market.DAY_AHEAD.auction_gate(test.at[96, "date"].date()))
        forecast = Forecast([ConstantModel()] * len(QUANTILES), [], np.zeros(len(QUANTILES)),
                            np.empty((0, 96)), rolling=True)
        original = forecast.predict(test, calibration)
        test.loc[:95, "price_eur_mwh"] = 100.0
        revised = forecast.predict(test, calibration)
        np.testing.assert_array_equal(original[:192], revised[:192])
        self.assertGreater(revised[192, -1], original[192, -1])

        test["price_anchor"] = 20.
        np.testing.assert_allclose(forecast.predict(test, calibration, update_offsets=False), 30.)
        direct = Forecast(forecast.models, [], forecast.offsets, forecast.residual_paths, rolling=False)
        np.testing.assert_allclose(direct.predict(test, calibration), 10.)
        np.testing.assert_allclose(direct.predict(test, calibration, update_offsets=True)[:192], 14.25)

    def test_recent_shape_calibration_waits_for_the_previous_days_clearing_report(self):
        days = pd.date_range("2026-07-14", periods=13)
        gates = pd.to_datetime([Market.DAY_AHEAD.auction_gate(day.date()) for day in days], utc=True)
        history = pd.DataFrame({"date": days, "known_at": gates + pd.Timedelta(hours=1), "price_eur_mwh": 10.})
        history.loc[10:11, "known_at"] = gates[11:13].to_numpy()
        history.loc[10:, "price_eur_mwh"] = [80., 1000., 2000.]
        raw = np.zeros((len(days), len(QUANTILES)))
        adjusted, audit = recently_calibrated_prices(raw, history, np.zeros(len(QUANTILES)), 11)
        recent = adjusted[RECENT_SHAPE]
        np.testing.assert_allclose(recent[0], 8.5)
        self.assertGreater(recent[1, -1], 8.5)
        self.assertLess(recent[1, -1], 80.)
        self.assertEqual([row["available_days"] for row in audit], [10, 11])

    def test_spread_correction_preserves_the_daily_median_and_uses_only_older_prices(self):
        days = pd.date_range("2026-07-14", periods=11).repeat(2)
        gates = pd.to_datetime([Market.DAY_AHEAD.auction_gate(day.date()) for day in days], utc=True)
        prices = np.tile([0., 20.], 11)
        prices[-2:] = [0., 1000.]
        history = pd.DataFrame({"date": days, "known_at": gates + pd.Timedelta(hours=1), "price_eur_mwh": prices})
        raw = np.tile([[0.] * len(QUANTILES), [10.] * len(QUANTILES)], (11, 1))
        adjusted, audit = recently_calibrated_prices(raw, history, np.zeros(len(QUANTILES)), 20, scale_spreads=True)
        recent, scaled = (adjusted[name][:, 4] for name in (RECENT_SHAPE, SCALED_SHAPE))
        self.assertAlmostEqual(np.median(recent), np.median(scaled))
        self.assertAlmostEqual(np.ptp(scaled), 1.85 * np.ptp(recent))
        self.assertAlmostEqual(audit[0]["spread_multiplier"], 1.85)

    def test_timing_correction_reorders_periods_without_changing_either_days_price_values(self):
        days = pd.date_range("2026-07-14", periods=2).repeat(3)
        median = np.array([30., 10., 20., 9., 1., 5.])
        ranked = apply_timing(median, days, np.array([0.05, 0.95, 0.5, 0.3, 0.9, 0.6]))
        np.testing.assert_array_equal(ranked, [10., 30., 20., 9., 1., 5.])

    def test_second_delivery_day_only_uses_prices_available_at_the_first_gate(self):
        days = pd.date_range("2026-08-01", periods=3)
        gates = pd.to_datetime([Market.DAY_AHEAD.auction_gate(day.date()) for day in days], utc=True)
        frame = pd.DataFrame({"date": days, "quarter": 0, "status": "cleared", "price_eur_mwh": [10., 20., 30.],
                              "volume_report_issued_at": (gates + pd.Timedelta(hours=1)).astype(str)})
        day_ahead = verified_day_ahead_lags(frame, Market.DAY_AHEAD)
        forward = verified_day_ahead_lags(frame, Market.DAY_AHEAD, lead_days=1)
        self.assertEqual(day_ahead["lag_1d"][2], 20.)
        self.assertTrue(np.isnan(forward["lag_1d"][2]))
        self.assertEqual(forward["lag_2d"][2], 10.)

    def test_third_delivery_day_uses_the_first_gate_and_the_three_day_lag(self):
        days = pd.date_range("2026-08-01", periods=4)
        gates = pd.to_datetime([Market.DAY_AHEAD.auction_gate(day.date()) for day in days], utc=True)
        frame = pd.DataFrame({"date": days, "quarter": 0, "status": "cleared", "price_eur_mwh": [10., 20., 30., 40.],
                              "volume_report_issued_at": (gates + pd.Timedelta(hours=1)).astype(str)})
        forecast = verified_day_ahead_lags(frame, Market.DAY_AHEAD, lead_days=2, lag_days=(2, 3))
        self.assertTrue(np.isnan(forecast["lag_2d"][3]))
        self.assertEqual(forecast["lag_3d"][3], 10.)
        frame.loc[0, "volume_report_issued_at"] = str(gates[1])
        delayed = verified_day_ahead_lags(frame, Market.DAY_AHEAD, lead_days=2, lag_days=(3,))
        self.assertTrue(np.isnan(delayed["lag_3d"][3]))
