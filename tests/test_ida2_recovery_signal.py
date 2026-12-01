import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.ida2_recovery_signal import CONTEXT, forecasts_for_day, published_context
from experiments.ida2_recovery_signal_replay import market_recovery_stage


class Ida2RecoverySignalTests(unittest.TestCase):
    def test_context_excludes_report_published_at_ida2_gate(self):
        days = pd.date_range("2026-03-01", periods=2)
        records = []
        for day in days:
            for market in (Market.DAY_AHEAD, Market.IDA1):
                issued = pd.Timestamp(market.auction_gate(day.date())) + pd.Timedelta(minutes=20)
                if day == days[1] and market == Market.IDA1:
                    issued = Market.IDA2.auction_gate(day.date())
                for delivery in Market.IDA2.periods(day.date()):
                    records.append({"market": market, "delivery_date": day, "delivery_utc": delivery,
                                    "duration_minutes": 15, "price_eur_mwh": 20., "status": "cleared",
                                    "volume_report_issued_at": issued.isoformat()})
        context, _ = published_context(pd.DataFrame(records))
        self.assertEqual(list(context.index), [days[0]])
        self.assertAlmostEqual(context.at[days[0], "late_ida1_spread"], 0.)

    def test_recovery_forecast_excludes_late_settlement_history(self):
        days = pd.date_range("2026-01-01", periods=65)
        date = days[-3]
        context = pd.DataFrame(0., index=days, columns=CONTEXT)
        history = pd.DataFrame(6., index=days, columns=["spread"])
        baseline, last, _ = forecasts_for_day(date, history, context)
        self.assertEqual(last, date - pd.Timedelta(days=3))
        history.loc[date - pd.Timedelta(days=2):, "spread"] = 10000.
        revised, _, _ = forecasts_for_day(date, history, context)
        for label, earlier in baseline.items():
            np.testing.assert_array_equal(revised[label], earlier)

    def test_signed_prices_change_only_forecast_recovery_periods(self):
        rows = pd.DataFrame({"quarter": [91, 92, 93]})
        estimates = np.zeros((3, 9))
        depth, paths = np.array([4.]), np.array([5.])
        medians = pd.Series({("imbalance_up", 92): -12., ("imbalance_down", 92): 25.,
                             ("imbalance_up", 93): 15., ("imbalance_down", 93): -7.})
        _, _, (new_depth, (deficit, surplus), new_paths) = market_recovery_stage((rows, estimates, (depth, (6., 9.), paths)), medians)
        self.assertIs(new_depth, depth)
        self.assertIs(new_paths, paths)
        np.testing.assert_array_equal(deficit, [6., 25., -7.])
        np.testing.assert_array_equal(surplus, [9., 12., -15.])
