import unittest

import numpy as np
import pandas as pd

from experiments.ida2_buy_offset_review import protected_scores
from experiments.ida2_mixed_trim import MIXED_PROTECTED, bid_lots, ida1_confirms, mixed_sizes


class IDA2MixedTrimTests(unittest.TestCase):
    def test_orders_can_be_reduced_independently_on_the_exchange_lot_grid(self):
        proposed = {bid_lots(offer) for offer in mixed_sizes(np.array([-1.9, 0., 1.3]))}
        self.assertEqual(len(proposed), 24)
        self.assertNotIn((-19, 0, 13), proposed)
        self.assertIn((-19, 0, 6), proposed)
        self.assertIn((-4, 0, 13), proposed)
        self.assertIn((-9, 0, 3), proposed)
        self.assertIn((0, 0, 0), proposed)

    def test_earlier_price_confirms_only_late_offsets_with_current_publication(self):
        confirmed = ida1_confirms(
            np.array([-1., -1., 1., -1., 1., .2, -1.]),
            np.array([4., 4., -4., 4., -4., -4., -4.]),
            np.array([25., 25., 25., 25., 25., 25., 25.]),
            np.array([26., 26., 24., np.nan, 26., 24., 24.]),
            recovery=1,
        )
        np.testing.assert_array_equal(confirmed, [False, True, True, False, False, False, False])

    def test_confirmed_buy_guard_ranks_from_gate_inputs_without_settled_fills(self):
        first, second = "2026-03-01T19:00:00+00:00", "2026-03-01T20:00:00+00:00"
        gate = pd.DataFrame({"date": ["2026-03-01"] * 2, "delivery_utc": pd.to_datetime([first, second], utc=True),
                             "current_bid_mw": [-4., -4.], "pre_gate_position_mwh": [1., 1.],
                             "day_ahead_eur_mwh": [40., 40.], "ida1_known_spread": [-20., 0.],
                             "bid_buy_limit_eur_mwh": [30., 30.]})
        options = pd.DataFrame({"date": ["2026-03-01"] * 2,
                                "changed_orders": [f"{time} -4.0 -> +0.0 MW" for time in (first, second)],
                                MIXED_PROTECTED: [20., 10.]})
        scores, _ = protected_scores(options, gate)
        np.testing.assert_array_equal(scores, [0., 10.])


if __name__ == "__main__":
    unittest.main()
