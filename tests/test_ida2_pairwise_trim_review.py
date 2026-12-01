import unittest

import numpy as np
import pandas as pd

from experiments.ida2_pairwise_trim_review import missed_value, pair_data, preferences


class IDA2PairwiseTrimReviewTests(unittest.TestCase):
    def test_pairs_stay_within_delivery_day_and_give_each_date_equal_weight(self):
        date = ["2026-03-01"] * 3 + ["2026-03-02"] * 3
        frame = pd.DataFrame({"date": date, "settled_gain_eur": [0., 0., 90., 0., 1., 3.]})
        pairs = pair_data(frame)
        self.assertEqual(len(pairs), 5)
        for pair in pairs.itertuples():
            self.assertEqual(frame.at[pair.left, "date"], frame.at[pair.right, "date"])
            self.assertNotEqual(pair.gain_eur, 0.)
        np.testing.assert_allclose(pairs.groupby("date")["weight"].sum(), [1., 1.])

    def test_pair_preference_is_reciprocal_with_a_neutral_tie(self):
        class Predictor:
            def predict(self, feature, *, num_threads):
                return np.clip(.7 + .1 * feature[:, 0], 0., 1.)

        differences = np.array([[-3.], [0.], [1.], [4.]])
        forward = preferences(Predictor(), differences)
        np.testing.assert_allclose(forward + preferences(Predictor(), -differences), np.ones(len(differences)))
        self.assertEqual(forward[1], .5)

    def test_missed_value_separates_rejected_trades_from_poor_trim_selection(self):
        daily = pd.DataFrame({"policy": ["test"] * 3, "date": ["a", "b", "c"],
                              "action": ["current", "trim", "trim"], "gain_eur": [0., -3., 1.]})
        options = pd.DataFrame({"date": ["a", "b", "c"], "settled_gain_eur": [8., 0., 5.]})
        self.assertEqual(missed_value(daily, options)["test"], {"while_keeping_bids_eur": 8.,
                                                              "on_unprofitable_trim_days_eur": 3., "from_choice_of_trim_eur": 4.})


if __name__ == "__main__":
    unittest.main()
