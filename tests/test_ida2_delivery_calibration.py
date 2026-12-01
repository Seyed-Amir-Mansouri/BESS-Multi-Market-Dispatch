import unittest

import pandas as pd

from experiments.ida2_delivery_calibration import COMPONENTS, LABEL_DELAY_DAYS, corrected_scores


class IDA2DeliveryCalibrationTests(unittest.TestCase):
    def test_settled_outcomes_inside_label_delay_cannot_change_predictions(self):
        dates = pd.date_range("2026-03-01", periods=30)
        frame = pd.DataFrame([
            {"date": day.strftime("%Y-%m-%d"), "forecast_all": -float(i), "action": "trim",
             "changes": "2026-03-01T22:15:00+00:00 +2.0 -> +1.0 MW",
             **{f"predicted_{name}": float(i) for name in COMPONENTS},
             **{f"actual_{name}": float(i + day.day) for name in COMPONENTS}}
            for day in dates for i in range(1, 8)
        ])
        scores, audit = corrected_scores(frame)
        final_day = dates[-1]
        final_mask = frame["date"].eq(final_day.strftime("%Y-%m-%d"))
        last_excluded = final_day - pd.Timedelta(days=LABEL_DELAY_DAYS)
        self.assertLess(pd.Timestamp(audit[final_day.strftime("%Y-%m-%d")]["last_delivery"]), last_excluded)
        rejected = pd.to_datetime(frame["date"]).ge(last_excluded)
        frame.loc[rejected, "actual_imbalance_cash"] = 100_000.
        mutated, _ = corrected_scores(frame)
        pd.testing.assert_frame_equal(mutated.loc[final_mask], scores.loc[final_mask])


if __name__ == "__main__":
    unittest.main()
