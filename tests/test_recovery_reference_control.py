from unittest import TestCase

import numpy as np

from experiments import recovery_reference_control as reference
from tests.test_recovery_reference import sample


class ControlBounds(TestCase):
    def test_fractional_knapsack_and_zero_duty(self):
        # Three equally stressed calls, but room for only two full calls.
        # The zero-duty quarter consumes only the single-call guard.
        price = np.array([.2, .8, .5, .1])
        duty = np.array([.5, .5, .5, 0.])
        self.assertAlmostEqual(reference.exposure(price, duty, 2., 2.), -2.+4.*1.4)
        self.assertAlmostEqual(reference.exposure(price, duty, 0., 2.), -2.+2.*1.4)
        self.assertEqual(reference.exposure(price*0., duty, 2., 2.), 2.)
        with self.assertRaisesRegex(ValueError, "activation"):
            reference.exposure(price, duty-1., 2., 2.)

    def test_bound_covers_independent_synthetic_call_patterns(self):
        rng = np.random.default_rng(42)
        for _ in range(150):
            profile = rng.uniform(size=12)
            stress = rng.uniform(size=12)
            own, other = rng.uniform(0., 2., 2)
            v = rng.uniform(-other, own)
            calls = rng.uniform(size=12)
            calls *= (own-v)/max(stress@calls, calls.max())
            bound = reference.exposure(profile, stress, own, other)
            self.assertLessEqual(v+profile@calls, bound+1e-8)

    def test_ordinary_branch_needs_no_uplift(self):
        tape = sample()
        self.assertGreater(reference.extra(tape), 0.)
        tape.update(status="position unconfirmed", da_known="NaT")
        self.assertEqual(reference.extra(tape), 0.)

    def test_charge_window_and_single_direction_physical_guard(self):
        tape = sample()
        _, bid, awards, _ = reference.protected(tape, tape["signed"])
        np.testing.assert_array_equal(bid.sum(axis=0), [7, 7])
        self.assertFalse(awards[91:].any())
        self.assertFalse((awards.min(axis=1) > 0).any())
        for target, direction in [(0., 0), (40., 1)]:
            tape["endpoints"][:] = target
            _, bid, _, _ = reference.protected(tape, tape["signed"])
            self.assertFalse(bid[:, direction].any())
