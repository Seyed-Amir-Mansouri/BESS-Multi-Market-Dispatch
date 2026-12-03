import unittest
import numpy as np
import pandas as pd

from bess_optimizer.backtest import evaluate
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.market import Market


class Forecast:
    def scenarios(self, values, quarters, count, seed):
        return np.broadcast_to(values[:, 4], (count, len(values)))


class BacktestHorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def inputs(self):
        dates = pd.date_range("2026-08-01", periods=3)
        frame = pd.DataFrame({"date": dates.repeat(4), "delivery_utc": pd.date_range(
            "2026-08-01", periods=12, freq="15min", tz="UTC"), "duration_minutes": 15,
            "quarter": np.tile(np.arange(4), 3), "price_eur_mwh": np.repeat([10., 100., 30.], 4),
            "lag_7d": np.repeat([10., 100., 30.], 4), "lag_1d": 30., "previous_daily_mean": 30.})
        prices = np.broadcast_to(frame.price_eur_mwh.to_numpy()[:, None], (12, 9)).copy()
        return frame, (Forecast(), Forecast()), (prices, prices.copy())

    def run_plan(self, frame, models, predicted, **options):
        return evaluate(frame, models, predicted, Battery(4., 4., 8., 4., 1., 1.),
                        TradingCosts(wear_eur_mwh_discharged=0.), self.solver, .1, 2,
                        evaluation_end="2026-08-02", **options)

    def test_default_carries_charge_commits_once_and_closes_at_the_common_target(self):
        frame, models, predicted = self.inputs()
        result = self.run_plan(frame, models, predicted, forward=frame.price_eur_mwh.to_numpy())
        median = result.loc[result.strategy.eq("Median forecast")]
        days = list(median.groupby("date"))
        self.assertEqual(len(median), 8)
        self.assertGreater(days[0][1].soc_mwh.iat[-1], 4.)
        self.assertAlmostEqual(days[1][1].opening_soc_mwh.iat[0], days[0][1].soc_mwh.iat[-1])
        self.assertAlmostEqual(days[-1][1].soc_mwh.iat[-1], 4.)
        self.assertTrue(result.lookahead_days.eq(2).all())
        self.assertGreaterEqual(result.loc[result.strategy.eq("Perfect foresight"), "net_eur"].sum(), median.net_eur.sum() - 1e-6)

    def test_second_day_actual_prices_cannot_change_an_earlier_strategy_commitment(self):
        frame, models, predicted = self.inputs()
        forward = frame.price_eur_mwh.to_numpy().copy()
        first = self.run_plan(frame, models, predicted, forward=forward)
        changed = frame.copy()
        changed.loc[changed.date.gt(changed.date.min()), "price_eur_mwh"] = -1000.
        second = self.run_plan(changed, models, predicted, forward=forward)
        fields = ["imported_mwh", "exported_mwh", "soc_mwh"]
        for result in (first, second):
            self.assertFalse(result.duplicated(["strategy", "delivery_utc"]).any())
        mask = first.strategy.eq("Median forecast") & first.date.eq(frame.date.min())
        np.testing.assert_allclose(first.loc[mask, fields], second.loc[mask, fields])

    def test_requires_a_complete_second_day_and_explicit_forward_forecasts(self):
        frame, models, predicted = self.inputs()
        with self.assertRaisesRegex(ValueError, "requires forecasts"):
            self.run_plan(frame, models, predicted)
        with self.assertRaisesRegex(ValueError, "following delivery day"):
            self.run_plan(frame.iloc[:8], models, predicted, forward=np.zeros(12))

    def test_one_day_option_keeps_daily_resets(self):
        frame, models, predicted = self.inputs()
        result = self.run_plan(frame, models, predicted, lookahead_days=1)
        np.testing.assert_allclose(result.opening_soc_mwh, 4.)
        np.testing.assert_allclose(result.groupby(["strategy", "date"]).soc_mwh.last(), 4.)

    def test_delivery_days_keep_all_intervals_when_clocks_change(self):
        frames = []
        for day, price in zip(pd.date_range("2026-10-24", periods=3), (10., 100., 30.), strict=True):
            timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
            local = timeline.tz_convert("Europe/Madrid")
            frames.append(pd.DataFrame({"date": day, "delivery_utc": timeline, "duration_minutes": 15,
                "quarter": local.hour * 4 + local.minute // 15, "price_eur_mwh": price,
                "lag_7d": price, "lag_1d": price, "previous_daily_mean": price}))
        frame = pd.concat(frames, ignore_index=True)
        predictions = np.broadcast_to(frame.price_eur_mwh.to_numpy()[:, None], (len(frame), 9)).copy()
        result = evaluate(frame, (Forecast(), Forecast()), (predictions, predictions.copy()),
            Battery(4., 4., 8., 4., 1., 1.), TradingCosts(wear_eur_mwh_discharged=0.), self.solver, .1, 2,
            forward=frame.price_eur_mwh.to_numpy(), evaluation_end="2026-10-25")
        median = result.loc[result.strategy.eq("Median forecast")]
        self.assertEqual(median.groupby("date").size().tolist(), [96, 100])
        self.assertFalse(median.delivery_utc.duplicated().any())
        self.assertAlmostEqual(median.soc_mwh.iat[95], median.opening_soc_mwh.iat[96])
        self.assertAlmostEqual(median.soc_mwh.iat[-1], 4.)


if __name__ == "__main__":
    unittest.main()
