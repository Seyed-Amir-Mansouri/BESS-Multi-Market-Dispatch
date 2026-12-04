import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bess_optimizer.fundamental_history import FUNDAMENTALS, load_archive
from bess_optimizer.market import Market
from experiments.forward_prospective import require_closed_window
from experiments.forward_prospective_inputs import check_auction_grid, coverage_calendar
from experiments.forward_prospective_planning import receipt_features


class ProspectiveReplayTests(unittest.TestCase):
    def test_reserved_outcomes_open_only_after_the_final_spanish_delivery_day(self):
        with self.assertRaisesRegex(ValueError, "stay unopened"):
            require_closed_window(pd.Timestamp("2027-05-31T21:59:59Z"))
        require_closed_window(pd.Timestamp("2027-05-31T22:00:00Z"))

    def test_gate_receipt_uses_earlier_value_and_rejects_late_only_series(self):
        delivery = pd.Timestamp("2027-03-01T10:00:00Z")
        gate = pd.Timestamp("2027-02-28T11:00:00Z")
        rows = pd.DataFrame({"delivery_utc": [delivery]})
        receipts = pd.DataFrame([{"delivery_hour_utc": delivery, "received_utc": stamp, "indicator": field, "value": value}
                                 for stamp, value in ((gate - pd.Timedelta(seconds=1), 1.), (gate, 2.),
                                                      (gate + pd.Timedelta(seconds=1), 3.)) for field in FUNDAMENTALS])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "fundamental_vintages.csv"
            receipts.to_csv(path, index=False)
            receipts, _ = load_archive(path)
        selected = receipt_features(rows, receipts, pd.Series([gate]), Market.DAY_AHEAD)
        self.assertEqual(selected[FUNDAMENTALS].iloc[0].tolist(), [1.] * 3)
        with self.assertRaisesRegex(ValueError, "missing a pre-gate fundamental receipt"):
            receipt_features(rows, receipts.loc[receipts.received_utc.ge(gate)], pd.Series([gate]), Market.DAY_AHEAD)

    def test_market_coverage_requires_a_reason_and_every_matched_date(self):
        date = "2027-03-01"
        dates = pd.DatetimeIndex([date])
        rows = pd.DataFrame([{"date": date, "continuous_available": "true", "continuous_reason": "",
                              "afrr_available": "false", "afrr_reason": "no public curves"}])
        ledger = coverage_calendar(rows, dates)
        self.assertEqual(ledger.continuous_available.tolist(), [True])
        self.assertEqual(ledger.afrr_available.tolist(), [False])
        with self.assertRaisesRegex(ValueError, "reason for every unavailable day"):
            coverage_calendar(rows.assign(afrr_reason=""), dates)
        with self.assertRaisesRegex(ValueError, "exact evaluation"):
            coverage_calendar(rows, pd.date_range(date, periods=2))

    def test_spring_dst_replay_requires_all_92_quarters_and_following_day_da(self):
        date = pd.Timestamp("2027-03-28")
        following = date + pd.Timedelta(days=1)
        auctions = pd.DataFrame([{"delivery_date": day.date().isoformat(), "market": market.value, "period": period,
                                  "delivery_utc": stamp, "duration_minutes": 15, "status": "cleared",
                                  "price_eur_mwh": 11., "cleared_buy_mw": 20., "cleared_sell_mw": 20.}
                                 for day, markets in ((date, Market), (following, (Market.DAY_AHEAD,))) for market in markets
                                 for period, stamp in market.eligible_periods(day.date()).items()])
        imbalance = pd.DataFrame({"delivery_utc": list(Market.DAY_AHEAD.periods(date.date())),
                                  "imbalance_up": 9., "imbalance_down": 13.})
        self.assertEqual(len(imbalance), 92)
        dates = pd.DatetimeIndex([date])
        check_auction_grid(auctions, imbalance, dates)
        with self.assertRaisesRegex(ValueError, "incomplete imbalance"):
            check_auction_grid(auctions, imbalance.iloc[:-1], dates)
        with self.assertRaisesRegex(ValueError, "missing auction records"):
            check_auction_grid(auctions.loc[auctions.delivery_date.eq(date.date().isoformat())], imbalance, dates)
