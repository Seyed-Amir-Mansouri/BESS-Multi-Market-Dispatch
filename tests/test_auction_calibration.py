import unittest

import numpy as np
import pandas as pd

from bess_optimizer.auction_calibration import rolling_quantiles
from bess_optimizer.forecast import Forecast, QUANTILES
from bess_optimizer.market import Market


class ZeroModel:
    def predict(self, frame, *, num_threads):
        return np.zeros(len(frame))


def whole_day(day, market, *, value=10.):
    timeline = list(market.eligible_periods(day.date()).values())
    gate = pd.Timestamp(market.intraday_gate(day.date())).tz_convert("UTC")
    return pd.DataFrame({"date": day, "delivery_utc": timeline, "gate": gate, "da_known": True,
                         "ida_status": "cleared", "price_eur_mwh": value,
                         "ida_issued_at": gate + pd.Timedelta(minutes=12)})


class AuctionCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.market = Market.IDA1
        self.model = Forecast([ZeroModel()] * len(QUANTILES), [], np.zeros(len(QUANTILES)),
                              np.empty((0, 96)), rolling=False)
        self.test = whole_day(pd.Timestamp("2026-11-04"), self.market, value=1_000.)

    def predict(self, history):
        return rolling_quantiles(self.model, history, self.test, self.market, train_end="2026-05-31")

    def test_recent_calibration_uses_completed_earlier_days_and_strict_gate_cutoff(self):
        earlier = pd.concat([whole_day(day, self.market) for day in pd.date_range("2026-10-23", periods=10)],
                            ignore_index=True)
        original, counters = self.predict(earlier)
        self.assertEqual(counters, {"updated_days": 1, "fallback_days": 0})
        gate = self.test["gate"].iat[0]
        pending = whole_day(pd.Timestamp("2026-11-02"), self.market, value=700.)
        pending.loc[pending.index[-1], "ida_issued_at"] = gate
        masked, _ = self.predict(pd.concat([earlier, pending, self.test], ignore_index=True))
        np.testing.assert_array_equal(masked, original)
        pending.loc[pending.index[-1], "ida_issued_at"] = gate - pd.Timedelta(seconds=1)
        updated, _ = self.predict(pd.concat([earlier, pending, self.test], ignore_index=True))
        self.assertGreater(updated[0, -1], original[0, -1])

    def test_a_missing_product_keeps_an_entire_day_out_of_recent_calibration(self):
        earlier = pd.concat([whole_day(day, self.market) for day in pd.date_range("2026-10-23", periods=10)],
                            ignore_index=True)
        self.assertEqual(len(earlier.loc[earlier["date"].eq(pd.Timestamp("2026-10-25"))]), 100)
        one_missing = earlier.drop(index=earlier.index[0])
        result, counters = self.predict(one_missing)
        np.testing.assert_array_equal(result, 0.)
        self.assertEqual(counters, {"updated_days": 0, "fallback_days": 1})
