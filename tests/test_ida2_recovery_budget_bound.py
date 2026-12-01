import unittest

import numpy as np
import pyomo.environ as pyo

from bess_optimizer.dispatch import Battery, battery_model, load_solution, make_solver
from bess_optimizer.ida1 import dispatch_after_fills, scheduled_dispatch
from experiments.ida2_recovery_budget_bound import keep_recovery, keep_recovery_method


class Ida2RecoveryBudgetTests(unittest.TestCase):
    def test_fixed_adjustments_hold_the_same_signed_volume_in_each_quarter(self):
        model = pyo.ConcreteModel()
        model.over = pyo.Var([2, 3], bounds=(0., 5.))
        model.under = pyo.Var([2, 3], bounds=(0., 5.))
        keep_recovery(model, np.array([0., 0., -.4, -.6]), True)
        self.assertEqual([model.over[t].value for t in (2, 3)], [0., 0.])
        self.assertEqual([model.under[t].value for t in (2, 3)], [.4, .6])
        self.assertTrue(all(v.fixed for v in [*model.over.values(), *model.under.values()]))

    def test_directional_budget_can_move_the_charge_within_the_window(self):
        model = pyo.ConcreteModel()
        model.over = pyo.Var([2, 3], bounds=(0., 5.))
        model.under = pyo.Var([2, 3], bounds=(0., 5.))
        keep_recovery(model, np.array([0., 0., -.4, -.6]), False)
        model.objective = pyo.Objective(expr=8. * model.under[2] + model.under[3] + 30. * model.over[3],
                                        sense=pyo.maximize)
        load_solution(model, make_solver("highs"))
        self.assertAlmostEqual(pyo.value(model.under[2]), 1., places=6)
        self.assertAlmostEqual(pyo.value(model.under[3]), 0.)
        self.assertEqual(pyo.value(model.over[3]), 0.)

    def test_adjustment_outside_recovery_is_rejected(self):
        model = pyo.ConcreteModel()
        model.over = pyo.Var([2, 3], bounds=(0., 5.))
        model.under = pyo.Var([2, 3], bounds=(0., 5.))
        with self.assertRaisesRegex(ValueError, "outside the approved window"):
            keep_recovery(model, np.array([0., .2, 0., 0.]), True)

    def test_exact_recovery_constraint_matches_the_ordinary_forward_dispatch(self):
        solver = make_solver("highs")
        for planned, battery in (
            ([0., 5., 0., 0., 0., -5.], Battery()),
            ([-5., -2., 0., 0., 0., 5.], Battery()),
            ([-5., 2., 0., 0., 0., -1.], Battery(initial_soc_mwh=34., terminal_soc_mwh=39.)),
        ):
            nominal = np.asarray(planned)
            hours = np.full(len(planned), .25)
            expected = dispatch_after_fills(nominal, hours, battery, solver, 4)
            committed = scheduled_dispatch(nominal, hours, battery, solver)
            model = battery_model(hours, battery)
            model.over = pyo.Var(range(4, len(planned)), domain=pyo.NonNegativeReals)
            model.under = pyo.Var(range(4, len(planned)), domain=pyo.NonNegativeReals)
            model.batch = pyo.Block([0])
            model.batch[0].soc = pyo.Param(model.period, initialize=dict(enumerate(committed.soc_mwh)))
            model.first = pyo.Constraint(range(4), rule=lambda m, t: m.discharge[t] - m.charge[t] == nominal[t])
            keep_recovery_method(model, nominal, battery)
            model.objective = pyo.Objective(expr=0.)
            load_solution(model, solver)
            np.testing.assert_allclose([pyo.value(model.soc[t]) for t in model.period], expected.soc_mwh, atol=1e-8)
