import unittest

import pandas as pd

from experiments.ida2_directional_error_review import LOWER, MEDIAN, directional_winners, score_winners, trimmed_side


class IDA2DirectionalErrorReviewTests(unittest.TestCase):
    def test_selects_the_best_forecast_within_each_direction(self):
        buy = "2026-03-01T20:00:00+00:00 -4.0 -> -0.0 MW"
        sale = "2026-03-01T20:15:00+00:00 +4.0 -> +0.0 MW"
        rows = pd.DataFrame({"date": ["2026-03-01"] * 3, "forecast_all": [5., 8., 4.],
                             "settled_gain_eur": [100., -40., 10.], "action": ["trim"] * 3,
                             "changes": [buy, buy, sale]})

        self.assertEqual(directional_winners(rows).index.tolist(), [1, 2])
        self.assertEqual(trimmed_side(f"{buy}, {sale}"), "both")

    def test_error_penalty_uses_only_settlements_past_the_buffer(self):
        dates = pd.date_range("2026-02-10", periods=8).strftime("%Y-%m-%d").tolist()
        rows = pd.DataFrame({"date": [*dates, "2026-02-22", "2026-03-01"], "direction": "buy",
                             "forecast_all": 10., "settled_gain_eur": [8.] * 8 + [-100., -999.], "changes": ""})
        decision = score_winners(rows).iloc[0]

        self.assertEqual(decision["earlier_label_days"], 8)
        self.assertEqual(decision["latest_label_date"], "2026-02-17")
        self.assertEqual(decision[MEDIAN], 8.)
        self.assertEqual(decision[LOWER], 8.)


if __name__ == "__main__":
    unittest.main()
