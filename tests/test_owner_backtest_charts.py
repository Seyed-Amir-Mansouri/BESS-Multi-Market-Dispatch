import unittest

import pandas as pd

from bess_optimizer.pilot.backtest_charts import battery_schedule, market_contribution, monthly_profit, profit_history, schedule_intervals


class OwnerBacktestChartsTest(unittest.TestCase):
    def test_schedule_preserves_the_repeated_hour_and_starts_with_opening_charge(self):
        periods = pd.date_range("2026-10-24 22:00", periods=100, freq="15min", tz="UTC")
        rows = pd.DataFrame({
            "delivery_utc": periods, "duration_minutes": 15, "imported_mwh": .5, "exported_mwh": 0.,
            "soc_mwh": 10., "reserve_up_mw": 1., "reserve_down_mw": 2.,
        })
        day = schedule_intervals(rows.iloc[::-1])
        figure = battery_schedule(day, opening=9., battery={"usable_mwh": 40., "import_mw": 20., "export_mw": 20.})
        state, export, charging, up, down = figure.data
        self.assertEqual(list(state.x[:2]), [0., .25])
        self.assertEqual(list(state.y[:2]), [9., 10.])
        self.assertEqual(state.x[-1], 25.)
        self.assertEqual(charging.y[0], -2.)
        self.assertEqual(export.y[0], 0.)
        self.assertEqual(up.y[0], 1.)
        self.assertEqual(down.y[0], -2.)
        self.assertEqual([start for start in charging.customdata if start.startswith("02:00")],
                         ["02:00 CEST–02:15 CEST", "02:00 CET–02:15 CET"])

    def test_profit_history_keeps_daily_losses_and_hindsight_bound_separate(self):
        daily = pd.DataFrame({
            "strategy_eur": [100., -50.], "reference_eur": [200., 70.], "reference_upper_eur": [220., 80.],
        }, index=pd.date_range("2026-01-01", periods=2))
        figure = profit_history(daily)
        hindsight, bound, strategy, daily_cash = figure.data
        self.assertEqual(list(hindsight.y), [200., 270.])
        self.assertEqual(list(bound.y), [220., 300.])
        self.assertEqual(list(strategy.y), [100., 50.])
        self.assertEqual(list(daily_cash.y), [100., -50.])
        self.assertNotEqual(daily_cash.marker.color[0], daily_cash.marker.color[1])
        self.assertEqual(figure.layout.xaxis2.dtick, 86_400_000)
        self.assertEqual(figure.layout.xaxis2.tickformat, "%d %b")

    def test_market_chart_plots_negative_costs_and_zero_fills(self):
        market = pd.DataFrame({
            "market": ["DA", "IDA1", "Battery costs"],
            "strategy_eur": [200., 0., -10.], "reference_eur": [180., 50., -15.],
        })
        strategy, hindsight = market_contribution(market).data
        self.assertEqual(list(strategy.y), ["Day-ahead", "IDA1", "Battery costs"])
        self.assertEqual(list(strategy.x), [200., 0., -10.])
        self.assertEqual(list(hindsight.x), [180., 50., -15.])

    def test_monthly_chart_reveals_how_many_days_each_bar_covers(self):
        months = pd.DataFrame({
            "month": ["2026-07", "2026-08"], "days": [10, 31],
            "strategy_eur": [100., 350.], "reference_eur": [130., 475.],
        })
        strategy, hindsight = monthly_profit(months).data
        self.assertEqual(list(strategy.x), ["Jul 2026", "Aug 2026"])
        self.assertEqual(list(strategy.customdata), [10, 31])
        self.assertEqual(list(hindsight.y), [130., 475.])
