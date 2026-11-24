import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.auction_curves import near_price_volume
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.extend_data import extend
from bess_optimizer.forecast import FUNDAMENTALS
from bess_optimizer.fresh_validation import readiness
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.intraday_lookahead import score_orders
from bess_optimizer.market import Market


class ValidationTest(unittest.TestCase):
    def test_archive_refresh_replaces_only_the_requested_madrid_delivery_dates(self):
        with TemporaryDirectory() as directory:
            previous = Path(directory) / "previous.csv"
            recent = Path(directory) / "recent.csv"
            before = "2026-11-12T22:45:00Z"
            midnight = "2026-11-12T23:00:00Z"
            final = "2026-11-13T22:45:00Z"
            pd.DataFrame({"delivery_utc": [before, midnight, final], "demand": [1, 2, 3]}).to_csv(previous, index=False)
            updated = pd.DataFrame({"delivery_utc": [midnight, final], "demand": [4, 5]})
            updated.to_csv(recent, index=False)
            with self.assertRaisesRegex(ValueError, "duplicate delivery keys"):
                extend("esios", previous, recent)
            merged = extend("esios", previous, recent, replace_from=date(2026, 11, 13))
            self.assertEqual(merged["demand"].tolist(), [1, 4, 5])
            updated.iloc[:1].to_csv(recent, index=False)
            with self.assertRaisesRegex(ValueError, "ends before"):
                extend("esios", previous, recent, replace_from=date(2026, 11, 13))

    def test_repeated_hour_requires_all_settlement_intervals(self):
        day = date(2026, 10, 25)
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        auctions = pd.concat([
            pd.DataFrame({"market": market, "delivery_utc": list(market.eligible_periods(day).values()), "status": "cleared",
                          "price_eur_mwh": 20.0, "cleared_buy_mw": 40.0, "cleared_sell_mw": 40.0})
            for market in Market
        ], ignore_index=True)
        esios = pd.DataFrame({"delivery_utc": timeline, "imbalance_up": 20.0, "imbalance_down": 21.0,
                              **{field: 20.0 for field in FUNDAMENTALS}})
        result, = readiness(auctions, esios, day, day)
        self.assertTrue(result["ready"])
        self.assertEqual(result["intervals"], 100)
        esios.at[10, "imbalance_up"] = np.nan
        result, = readiness(auctions, esios, day, day)
        self.assertEqual(result["missing"], ["Imbalance prices"])

    def test_order_curve_excludes_cleared_rows_and_non_spanish_bids_on_split(self):
        orders = pd.DataFrame.from_records([
            ("H1Q1", "ES", "O", "S", "C", 49.00, 3.0),
            ("H1Q1", "ES", "O", "S", "V", 51.00, 7.0),
            ("H1Q1", "CAS", "O", "S", "V", 50.00, 100.0),
            ("H1Q1", "CAS", "C", "S", "V", 50.50, 100.0),
            ("H1Q1", "MI", "O", "S", "V", 50.50, 100.0),
            ("H1Q1", "POR", "O", "S", "V", 50.50, 100.0),
        ], columns=["period", "area", "offered", "type", "side", "price", "power"])
        measured = near_price_volume(orders, pd.Series({"H1Q1": 50.0}), 1.0)
        self.assertEqual(measured.loc["H1Q1"].tolist(), [7.0, 3.0])

    def test_future_order_is_shared_when_current_fills_match(self):
        timeline = pd.date_range("2026-11-10", periods=2, freq="15min", tz="UTC")
        frame = pd.DataFrame({"da_price": [30., 30.]}, index=timeline)
        volume, premium = np.full((2, 2), 100.), np.zeros(2)
        current = frame, None, (volume, premium, np.array([[20., 20.], [25., 20.]]))
        following = frame, None, (volume, premium, np.array([[60., 60.], [40., 40.]]))
        offered, limits = np.array([-1., 0.]), np.array([30., np.nan])
        with patch("bess_optimizer.intraday_lookahead.auction_order", return_value=(
            np.array([0., 1.]), np.array([np.nan, 50.]),
        )) as order:
            scores = score_orders(np.zeros(2), timeline, [(offered, limits)], current, following,
                                  Battery(charge_efficiency=1, discharge_efficiency=1), TradingCosts(),
                                  AuctionAssumptions(), ("unused", None), 0.1, 2.0)
        self.assertTrue(np.isfinite(scores).all())
        order.assert_called_once()
        np.testing.assert_allclose(order.call_args.args[2], [-0.25, 0.])
