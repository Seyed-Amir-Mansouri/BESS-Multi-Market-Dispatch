import unittest

import numpy as np

from experiments import multistage_headroom as diagnostic


class HeadroomTests(unittest.TestCase):
    def setUp(self):
        self.plan = np.zeros(96)
        self.zero = np.zeros((96, 2))

    def test_inventory_and_power_are_independent(self):
        power, energy = diagnostic.spare(self.plan, (0., 0.), self.zero, self.zero)
        self.assertTrue(power.all())
        self.assertFalse(energy[:, 0].any())
        self.assertTrue(energy[:, 1].all())

    def test_calls_at_later_times_still_bind(self):
        reserve = self.zero.copy()
        reserve[80, 0] = 2.
        power, energy = diagnostic.spare(self.plan, (.7, .7), reserve, self.zero)
        self.assertTrue(power[0, 0])
        self.assertFalse(energy[0, 0])
        self.assertTrue(energy[0, 1])

    def test_shoulders_and_distinct_categories(self):
        manual = self.zero.copy()
        manual[4, 1] = 2.
        results = []
        diagnostic.record(results, "test", "example", self.plan, (20., 20.), self.zero, manual,
                          np.full((91, 2), 3.))
        for row in results:
            self.assertEqual(row["feasible"], 88)
            self.assertEqual(row["power_only"], 3)
            self.assertEqual(row["possible_best_eur"], 3.)
            self.assertEqual(row["inventory_best_eur"], 0.)
