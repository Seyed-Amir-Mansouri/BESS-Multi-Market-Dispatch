import unittest

import numpy as np
import pandas as pd

from experiments.ida2_learned_trim_review import ALTERNATIVES, BOTH, CURRENT, LEARNED, RULE, fit_review, select_orders, training_mask


class IDA2LearnedTrimReviewTests(unittest.TestCase):
    def test_training_excludes_april_and_recent_march_settlements(self):
        dates = pd.date_range("2026-03-01", "2026-04-04").strftime("%Y-%m-%d")
        frame = pd.DataFrame([{"date": date, "action": ALTERNATIVES[i % len(ALTERNATIVES)], "settled_gain_eur": float(i)}
                              for date in dates for i in range(5)])
        features = pd.DataFrame({"forecast_gain": np.tile(np.arange(5), len(dates))}, index=frame.index)
        mean, tail, used = fit_review(frame, features)
        self.assertEqual(used.max(), "2026-03-24")
        frame.loc[frame["date"].gt("2026-03-24"), "settled_gain_eur"] = -1_000.
        another_mean, another_tail, _ = fit_review(frame, features)
        np.testing.assert_array_equal(mean.predict(features), another_mean.predict(features))
        np.testing.assert_array_equal(tail.predict(features), another_tail.predict(features))

    def test_agreement_keeps_original_when_model_and_rule_choose_different_orders(self):
        rows = pd.DataFrame({"action": ["current", "trim", "skip"], "forecast_all": [0., 4., 10.],
                             "learned_score_eur": [0., 5., 8.]})
        self.assertEqual(select_orders(rows), {CURRENT: 0, RULE: 1, LEARNED: 2, BOTH: 0})
        rows.loc[2, "learned_score_eur"] = 3.
        self.assertEqual(select_orders(rows)[BOTH], 1)

    def test_march_training_uses_only_winter_alternatives_past_the_release_buffer(self):
        rows = pd.DataFrame({"date": ["2026-01-05", "2026-02-21", "2026-02-22", "2026-03-01", "2026-02-21"],
                             "action": ["trim", "skip", "trim", "resize_down", "current"]})
        np.testing.assert_array_equal(training_mask(rows, "2026-03-01"), [True, True, False, False, False])


if __name__ == "__main__":
    unittest.main()
