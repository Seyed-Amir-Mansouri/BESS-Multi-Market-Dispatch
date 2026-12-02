import unittest

import numpy as np

from experiments.ida2_single_additions import additions


class IDA2SingleAdditionTests(unittest.TestCase):
    def test_retains_existing_orders_and_rounds_every_new_leg_to_a_lot(self):
        existing = np.array([-1.3, 0., 0.])
        room = np.array([[0., .075, 0.], [0., 0., .025]])
        proposals, sides, periods = additions(existing, room)

        np.testing.assert_array_equal(proposals[:, 0], np.full(3, -1.3))
        np.testing.assert_array_equal((proposals != existing).sum(axis=1), np.ones(3))
        np.testing.assert_allclose(np.sort(proposals[np.arange(3), periods]), [-.3, -.1, .1], atol=1e-8, rtol=0.)
        np.testing.assert_array_equal(np.sign(proposals[np.arange(3), periods]), 2 * sides - 1)


if __name__ == "__main__":
    unittest.main()
