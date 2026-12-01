import unittest

import numpy as np
import pyomo.environ as pyo

from bess_optimizer.dispatch import Battery, load_solution, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from experiments.ida2_discrete_fills import lot_model, simulated_fills, utility


class Ida2DiscreteFillTests(unittest.TestCase):
    def test_exact_fills_apply_depth_and_lot_rounding_to_the_submitted_size(self):
        auction = AuctionAssumptions()
        volume = np.array([-.8, -.1, 1.2])
        quote = np.array([55., 55., 45.])
        prices = np.array([50., 55., 50.])
        book = np.array([[100., 100.], [1000., 1000.], [100., 100.]])
        exact = simulated_fills(volume, quote, prices, book, 10., auction, True)
        ratio = simulated_fills(volume, quote, prices, book, 10., auction, False)
        np.testing.assert_allclose(exact, [-.2, 0., .25])
        np.testing.assert_allclose(ratio, [-.02, -.0125, .03])

    def test_discrete_model_protects_the_charge_target_under_one_sided_fills(self):
        options = {
            (0, -1, 56): (1.33, np.array([1.33, 0.]), np.array([14., 0.])),
            (1, -1, 56): (1.33, np.array([1.33, 1.33]), np.array([8., 8.])),
        }
        model = lot_model(options, np.zeros(2), Battery(), 0, (0., 0.), 2, .1)
        load_solution(model, make_solver("highs"))
        self.assertAlmostEqual(pyo.value(model.submit[0, -1, 56]), 0.)
        self.assertAlmostEqual(pyo.value(model.submit[1, -1, 56]), 1.)
        self.assertAlmostEqual(pyo.value(model.objective), utility(np.array([8., 8.]), .1) - .00014)
