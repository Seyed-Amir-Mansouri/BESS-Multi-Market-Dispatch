import unittest

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments.auction_timing_carry import agreed_target, analog_timing, profit_targets, smooth_correction
from experiments.auction_timing_weekends import ADAPTIVE, ANALOG, weekend_schedule
from experiments.overnight_weather import eligible_training


class AuctionTimingCarryTest(unittest.TestCase):
    def test_smoothing_preserves_period_sum_and_scenario_differences(self):
        base = np.array([[13., 15., 29., 48., 51., 20.], [15., 9., 26., 52., 49., 17.]])
        adjusted = base + np.array([-4., 10., 11., -7., 8., -3.])
        result = smooth_correction(base, adjusted)
        self.assertFalse(np.allclose(adjusted, result))
        np.testing.assert_allclose(result.sum(axis=1), adjusted.sum(axis=1))
        np.testing.assert_allclose(result[0] - result[1], adjusted[0] - adjusted[1])

    def test_carry_requires_same_direction_and_limits_the_change(self):
        self.assertEqual(agreed_target(20., 24., 18.), 20.)
        self.assertEqual(agreed_target(20., 26., 29.), 25.)
        self.assertEqual(agreed_target(20., 17., 13.), 17.)

    def test_analog_results_at_or_after_the_decision_cannot_move_prices(self):
        day = pd.Timestamp("2026-04-15")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        history = pd.date_range("2026-03-16", day)
        shapes = pd.DataFrame(np.tile(np.arange(96.), (len(history), 1)), index=history)
        features = pd.DataFrame(5000., index=history, columns=range(3))
        issued = pd.Series(pd.Timestamp("2026-03-10", tz="UTC"), index=history)
        issued.loc[day - pd.Timedelta(days=1):] = gate.tz_convert("UTC")
        paths = np.array([[30., 35., 37., 39.], [34., 35., 36., 41.]])
        new, audit = analog_timing(day, np.arange(4), paths, (shapes, issued, features))
        shapes.loc[day - pd.Timedelta(days=1):] = 100_000.
        revised, _ = analog_timing(day, np.arange(4), paths, (shapes, issued, features))
        self.assertGreater(audit["number_of_analogs"], 10)
        self.assertLess(pd.Timestamp(audit["latest_issue_utc"]), gate)
        self.assertFalse(np.allclose(new, paths))
        np.testing.assert_allclose(new, revised)

    def test_profit_gate_requires_monthly_and_worst_day_improvement_too(self):
        values = {"gain_vs_adaptive_fraction": .005, "positive_months_vs_adaptive": 4, "worst_days_change_vs_adaptive_eur": 0.}
        self.assertTrue(all(profit_targets(values).values()))
        values["worst_days_change_vs_adaptive_eur"] = -.01
        self.assertFalse(all(profit_targets(values).values()))

    def test_second_day_model_excludes_prices_released_at_the_first_day_gate(self):
        first = pd.Timestamp("2026-04-01")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(first.date())).tz_convert("UTC")
        rows = pd.DataFrame({"date": pd.date_range("2026-03-29", periods=4),
                             "known_at": [gate - pd.Timedelta(days=1), gate, gate + pd.Timedelta(hours=1), gate]})
        self.assertEqual(eligible_training(rows, first).index.tolist(), [0])

    def test_calendar_rule_uses_analog_on_weekends_with_the_same_charge_endpoints(self):
        rows = pd.DataFrame({"date": ["2026-03-06", "2026-03-07"] * 2, "policy": [ADAPTIVE] * 2 + [ANALOG] * 2,
                             "net_eur": [15., 20., 100., 40.], "opening_soc_mwh": 20., "closing_soc_mwh": 20.})
        self.assertEqual(weekend_schedule(rows)["net_eur"].tolist(), [15., 40.])
        rows.loc[3, "closing_soc_mwh"] = 25.
        with self.assertRaises(AssertionError):
            weekend_schedule(rows)
