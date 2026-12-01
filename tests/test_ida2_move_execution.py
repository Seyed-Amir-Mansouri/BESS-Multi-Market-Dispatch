import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.ida1 import AuctionAssumptions, AuctionScenarios
from experiments.ida2_move_execution import candidate_forecasts, keep_if_withdrawn, read_moves


class Ida2MoveExecutionTests(unittest.TestCase):
    def test_reads_the_signed_order_at_the_empty_destination(self):
        move = ("2026-03-01T22:15:00+00:00 +0.0 -> -1.9 MW, "
                "2026-03-01T22:30:00+00:00 -2.0 -> +0.0 MW")
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "moves.csv"
            pd.DataFrame([{"date": "2026-03-01", "action": "move", "order_changes": move},
                          {"date": "2026-03-01", "action": "trim", "order_changes": "not a move"}]).to_csv(path, index=False)
            rows = read_moves(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows["delivery_utc"].iat[0], pd.Timestamp("2026-03-01T22:15:00+00:00"))
        self.assertEqual(rows["offered_mw"].iat[0], -1.9)

    def test_fill_screen_prices_buys_and_sales_at_the_same_quotes_and_caps(self):
        study = SimpleNamespace(auction=AuctionAssumptions(opposing_volume_share=.01, marginal_fill=.5))
        timeline = pd.date_range("2026-03-01T20:00Z", periods=3, freq="15min")
        rows = pd.DataFrame({"ida_status": "cleared", "ida_published_at": [timeline[0], timeline[0], pd.NaT],
                             "ida_price": [53., 40., 52.], "ida_buy_volume": [900., 900., 800.],
                             "ida_sell_volume": [100., 500., 700.]}, index=timeline)
        forecasts = np.full((3, 9), 50.)
        depth = np.array([[[100., 900.], [500., 900.], [700., 800.]],
                          [[900., 900.], [500., 900.], [700., 800.]]])
        original = AuctionScenarios(np.array([[50., 45., 50.], [75., 55., 50.]]), depth)
        shifted = AuctionScenarios(np.array([[50., 40., 50.], [54., 40., 50.]]), depth)
        moves = pd.DataFrame({"date": pd.Timestamp("2026-03-01"), "delivery_utc": timeline,
                              "offered_mw": [-4., 4., -4.]})
        result = candidate_forecasts(study, (rows, forecasts, None), moves, original, shifted, np.array([True, True, True]))
        self.assertEqual(len(result), 2)
        np.testing.assert_array_equal(result["fixed_quote_eur_mwh"], [55., 45.])
        np.testing.assert_allclose(result["actual_mwh"], [.25, 0.])
        np.testing.assert_allclose(result["original_mwh"], [.125, .75])
        np.testing.assert_allclose(result["earlier_prices_mwh"], [.625, 0.])
        np.testing.assert_allclose(result["earlier_prices_probability"], [1., 0.])

    def test_skip_guard_keeps_original_orders_and_leaves_other_revisions_alone(self):
        original = (np.array([-2., 2.]), np.array([45., 35.]))
        skipped = (np.zeros(2), np.full(2, np.nan))
        trace = {"choice": "skip", "changed_orders": "withdraw", "forecast_gain_eur": 10.,
                 "reference_recovery_mwh": .32, "selected_recovery_mwh": 0.}
        orders, audit = keep_if_withdrawn(original, skipped, trace)
        self.assertIs(orders, original)
        self.assertEqual(audit["choice"], "current")
        self.assertEqual(audit["forecast_gain_eur"], 0.)
        self.assertEqual(audit["rejected_skip_gain_eur"], 10.)
        self.assertEqual(audit["selected_recovery_mwh"], .32)
        self.assertNotIn("changed_orders", audit)
        self.assertEqual(trace["choice"], "skip")
        revised = {"choice": "trim"}
        self.assertIs(keep_if_withdrawn(original, skipped, revised)[0], skipped)
