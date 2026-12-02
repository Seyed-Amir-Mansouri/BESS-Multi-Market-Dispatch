import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd

from experiments.ida2_response_learning_replay import (
    CONDITIONAL_FIELDS,
    LABEL_DELAY_DAYS,
    ORDER_FIELDS,
    fit_before,
    response_correction,
)


class IDA2ResponseLearningTests(unittest.TestCase):
    def test_settlement_inside_release_buffer_cannot_change_predictions(self):
        days = pd.date_range("2026-02-01", periods=30)
        decision = days[-1]
        cutoff = decision - pd.Timedelta(days=LABEL_DELAY_DAYS)
        labels = pd.DataFrame([
            {"date": day.date().isoformat(), "actual_ida3_response": 2. * size + day.day,
             **{field: float(size) for field in CONDITIONAL_FIELDS},
             **{field: float(size) for field in ORDER_FIELDS}}
            for day in days for size in range(1, 5)
        ])
        original, audit = fit_before(decision, labels)
        labels.loc[pd.to_datetime(labels["date"]).ge(cutoff), "actual_ida3_response"] = 1_000.
        updated, after = fit_before(decision, labels)
        self.assertEqual(audit, after)
        self.assertLess(pd.Timestamp(audit["latest_label"]), cutoff)
        features = labels[[*CONDITIONAL_FIELDS, *ORDER_FIELDS]].iloc[:4].to_numpy()
        np.testing.assert_array_equal(original.predict(features, num_threads=1), updated.predict(features, num_threads=1))

    def test_each_fill_state_is_scored_with_the_same_submitted_order(self):
        model = Mock()
        model.predict.return_value = [-90., 4., 90.]
        fill_values = np.arange(12.).reshape(3, 4)
        order = np.arange(6.)
        np.testing.assert_array_equal(response_correction(model, fill_values, order), [-12.5, 2., 12.5])
        scored = model.predict.call_args.args[0]
        np.testing.assert_array_equal(scored[:, :4], fill_values)
        np.testing.assert_array_equal(scored[:, 4:], np.tile(order, (3, 1)))


if __name__ == "__main__":
    unittest.main()
