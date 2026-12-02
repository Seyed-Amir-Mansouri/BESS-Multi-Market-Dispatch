import unittest

import numpy as np

from experiments.ida2_replacement_sizing import partial_bid


class IDA2ReplacementSizingTests(unittest.TestCase):
    def test_partial_move_keeps_original_quotes_and_uses_destination_quotes(self):
        original = np.array([-1.1, 1.3, 0., 0., -.4])
        original_quotes = np.array([43., 71., np.nan, np.nan, 36.])
        replacement = np.array([0., 0., -.9, 1.1, -.4])
        replacement_quotes = np.array([np.nan, np.nan, 52., 79., 36.])

        quantities, quotes = partial_bid(original, original_quotes, replacement, replacement_quotes, .5)

        np.testing.assert_array_equal(quantities, [-.6, .7, -.4, .5, -.4])
        np.testing.assert_array_equal(quotes, [43., 71., 52., 79., 36.])

    def test_rounding_cannot_turn_a_pair_into_a_one_sided_move(self):
        original = np.array([-.7, .8, 0., 0.])
        replacement = np.array([0., 0., -.1, .2])
        quotes = np.array([40., 70., 42., 72.])

        self.assertIsNone(partial_bid(original, quotes, replacement, quotes, .75))


if __name__ == "__main__":
    unittest.main()
