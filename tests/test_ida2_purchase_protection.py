import unittest

import numpy as np

from bess_optimizer.dispatch import Battery
from experiments.ida2_purchase_protection import EXPECTED, PROBABILITY, WITH_SALES, guard_scores, shortage


class IDA2PurchaseProtectionTests(unittest.TestCase):
    def test_shortage_uses_stored_energy_and_ignores_surplus(self):
        scenarios = np.array([[-1., 0.], [0., .95], [-1., .95]])
        np.testing.assert_allclose(shortage(scenarios, Battery()), [0., 1., .05], atol=1e-8, rtol=0.)

    def test_guard_does_not_offset_a_larger_shortage_with_other_scenarios(self):
        extra = guard_scores(np.ones(4), np.array([0., 0., 0., 2.2]), 5., 4.)
        self.assertEqual(extra[PROBABILITY], 5.)
        self.assertEqual(extra[WITH_SALES], 4.)
        self.assertEqual(extra[EXPECTED], 0.)
        self.assertAlmostEqual(extra["expected_extra_shortage_mwh"], .3)

    def test_half_the_paths_with_material_extra_shortage_fail_probability_guard(self):
        extra = guard_scores(np.ones(2), np.array([1.25, 1.]), 5., 4.)
        self.assertEqual(extra[PROBABILITY], 0.)
        self.assertEqual(extra[WITH_SALES], 0.)
        self.assertEqual(extra[EXPECTED], 4.)


if __name__ == "__main__":
    unittest.main()
