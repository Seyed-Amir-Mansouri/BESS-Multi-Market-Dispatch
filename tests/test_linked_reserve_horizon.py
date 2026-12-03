import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_segments
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, load_solution
from bess_optimizer.five_market_benchmark import solve_benchmark_model
from bess_optimizer.overnight_hindsight import DeliveryDay, compare, linked_model, verify_linked_delivery
from bess_optimizer.reserve_activation import clamp_recovery_soc, recovery_soc_bounds


class LinkedReserveHorizonTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_completed_reference_blocks_resume_and_reject_a_changed_replay(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        days = [DeliveryDay(pd.Timestamp("2026-07-18") + pd.Timedelta(days=i), np.full(4, price),
                np.zeros(4), np.zeros(4), (), 3, 4., 4., 0.) for i, price in enumerate((10., 100.))]
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "blocks.csv"
            original = compare(days, 1, (0., 8.), battery, costs, 0., 0., self.solver, checkpoint=checkpoint)
            with patch("bess_optimizer.overnight_hindsight.solve_benchmark_model", side_effect=AssertionError("Unexpected repeat solve")):
                restored = compare(days, 1, (0., 8.), battery, costs, 0., 0., self.solver, checkpoint=checkpoint)
                pd.testing.assert_frame_equal(original, restored)
                with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                    compare([replace(days[0], net_eur=1.), days[1]], 1, (0., 8.), battery, costs, 0., 0.,
                            self.solver, checkpoint=checkpoint)

    def test_variable_target_recovery_matches_the_physical_projection(self):
        battery = Battery(4., 4., 8., 4., .8, .9)
        for target in (0., 2., 8.):
            for hours in (0., .25, 2.):
                for proposed in (-1., 3., 9.):
                    with self.subTest(target=target, hours=hours, proposed=proposed):
                        model = pyo.ConcreteModel()
                        model.target = pyo.Var(bounds=(0., 8.))
                        model.target.fix(target)
                        model.actual = pyo.Var(bounds=(0., 8.))
                        model.below = pyo.Var(domain=pyo.Binary)
                        model.above = pyo.Var(domain=pyo.Binary)
                        model.rules = pyo.ConstraintList()
                        clamp_recovery_soc(model.rules, proposed, model.actual, model.below, model.above,
                                           battery, hours, 10., target_soc=model.target)
                        model.objective = pyo.Objective(expr=model.actual)
                        load_solution(model, self.solver)
                        low, high = recovery_soc_bounds(replace(battery, terminal_soc_mwh=target), hours)
                        self.assertAlmostEqual(pyo.value(model.actual), np.clip(proposed, low, high), places=6)

    def test_linked_capacity_has_one_shared_midnight_charge_and_exact_recovery(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        menu = {(0, 0): capacity_segments([(0, 0, 0.), (1, 1, 20.)])}
        reserve = JointReserve(pd.Timestamp("2026-07-17T14:00Z"), menu, np.zeros((4, 2)),
                               np.zeros((4, 2)), EnergyPriceLimits(-1000., 1000.), True, False, 2.)
        days = [DeliveryDay(pd.Timestamp("2026-07-18") + pd.Timedelta(days=i), np.full(4, price),
                np.zeros(4), np.zeros(4), (), 3, 4., 4., 0., joint_reserve=reserve) for i, price in enumerate((10., 100.))]
        model = linked_model(days, (0., 8.), battery, costs, 0., 0., self.solver)
        result = solve_benchmark_model(model, self.solver)
        midnight = pyo.value(model.day[0].soc[3])
        self.assertAlmostEqual(midnight, pyo.value(model.day[1].opening_soc))
        self.assertGreater(midnight, 4.)
        self.assertAlmostEqual(pyo.value(model.day[1].soc[3]), 4.)
        self.assertGreater(result.feasible_eur, 40.)
        for block in model.day.values():
            self.assertAlmostEqual(sum(pyo.value(v) for v in block.market_cash.values()), pyo.value(block.net_eur))
        verify_linked_delivery(model, days, battery, costs, 0.)

    def test_midnight_activation_starts_from_the_linked_charge(self):
        battery = Battery(4., 4., 8., 4., .95, .95)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        menu = {(0, side): capacity_segments([(0, 0, 0.), (1, 1, 100.)]) for side in range(2)}
        fractions = np.zeros((4, 2))
        fractions[0] = [.4, .4]
        reserve = JointReserve(pd.Timestamp("2026-07-17T14:00Z"), menu, fractions,
                               np.full((4, 2), 20.), EnergyPriceLimits(-1000., 1000.), True, False, 2.)
        days = [DeliveryDay(pd.Timestamp("2026-07-18") + pd.Timedelta(days=i), np.full(4, price),
                np.zeros(4), np.zeros(4), (), 3, 4., 4., 0., joint_reserve=reserve) for i, price in enumerate((10., 100.))]
        model = linked_model(days, (0., 8.), battery, costs, 0., 0., self.solver)
        solve_benchmark_model(model, self.solver)
        self.assertGreater(pyo.value(model.day[1].opening_soc), 4.)
        verify_linked_delivery(model, days, battery, costs, 0.)


if __name__ == "__main__":
    unittest.main()
