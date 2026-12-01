import unittest

import numpy as np

from experiments.ida2_buyback_guard import MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR
from experiments.ida2_replacement_scenario_check import CONFIRMED, LIMIT_UPSIDE, MAJORITY, ORIGINAL, POOLED, scenario_scores


class IDA2ReplacementScenarioCheckTests(unittest.TestCase):
    def test_one_large_gain_cannot_pass_the_majority_or_batch_confirmation(self):
        profit = np.full((3, 32), -1.)
        profit[0, 0] = 160.
        scores = scenario_scores(profit, extra_recovery=0., risk=0.)

        self.assertGreater(scores[ORIGINAL], MIN_GAIN_EUR)
        self.assertEqual(scores[MAJORITY], 0.)
        self.assertEqual(scores[LIMIT_UPSIDE], -31. / 32.)
        self.assertLess(scores[POOLED], MIN_GAIN_EUR)
        self.assertEqual(scores[CONFIRMED], 0.)
        self.assertEqual(scores["positive_batches"], 1)
        self.assertEqual(scores["top_upside_share"], 1.)

    def test_tied_paths_do_not_count_as_losses_in_the_majority(self):
        profit = np.zeros((3, 32))
        profit[:, 0] = 100.
        scores = scenario_scores(profit, extra_recovery=0., risk=0.)

        self.assertEqual(scores["active_paths"], 1)
        self.assertEqual(scores["winning_share"], 1.)
        self.assertEqual(scores[MAJORITY], scores[ORIGINAL])
        self.assertEqual(scores[CONFIRMED], scores[POOLED])

    def test_pooled_recovery_guard_applies_even_when_all_batches_are_profitable(self):
        profit = np.full((3, 32), 20.)
        scores = scenario_scores(profit, extra_recovery=MAX_EXTRA_RECOVERY_MWH + .01, risk=.05)

        self.assertEqual(scores["positive_batches"], 3)
        self.assertGreater(scores[ORIGINAL], MIN_GAIN_EUR)
        self.assertEqual(scores[POOLED], 0.)
        self.assertEqual(scores[CONFIRMED], 0.)


if __name__ == "__main__":
    unittest.main()
