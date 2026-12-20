from dataclasses import replace
import unittest

import gurobipy as gp
import numpy as np

from experiments.recovery_dispatch import (
    Window, backup, late, meter, oracle, replay, settlement, stored, verify,
)


class RecoveryDecisions(unittest.TestCase):
    def test_equal_error_and_empty_position(self):
        w = Window(26., 20., np.zeros(3))
        actions, _, failures = replay(w)
        np.testing.assert_allclose(actions, np.full(3, 1.9))
        self.assertFalse(failures)
        self.assertAlmostEqual(late(w)[-1], 5.)
        neg = replace(w, soc=14.)
        np.testing.assert_allclose(replay(neg)[0], np.full(3, -2./.95))
        self.assertFalse(replay(replace(w, soc=20.))[0].any())

    def test_power_saturation_and_forced_earlier_recovery(self):
        w = Window(13., 0., np.array([0., 5., 5.]))
        flow, _, _ = replay(w)
        np.testing.assert_allclose(flow, [2.35, 5., 5.])
        verify(w, flow)
        # A nonzero closing target cannot be used to pass through negative SOC.
        other = Window(1., 5., np.array([2., -4.]))
        flow, _, _ = replay(other)
        self.assertLessEqual(flow[0], .95+1e-8)
        self.assertAlmostEqual(other.soc-stored(flow).sum(), other.target)

    def test_invalid_state_requires_operator_review(self):
        w = Window(10., 20., np.zeros(2))
        for invalid in [w, replace(w, target=np.nan), replace(w, schedule=np.array([0., 5.1])),
                        replace(w, schedule=np.zeros(0)), replace(w, soc=-.2),
                        replace(w, schedule=np.zeros(9))]:
            with self.assertRaises(ValueError):
                replay(invalid)
        with self.assertRaises(ValueError):
            backup(Window(0., 0., np.array([4.75, -5.])))

    def test_errors_and_deadline_keep_valid_fallback(self):
        w = Window(24., 20., np.zeros(4))

        def fail(_):
            raise RuntimeError("Unavailable solver")

        for policy in (fail, lambda _: 10., lambda _: None, lambda _: np.nan, lambda _: -1.):
            flow, _, failures = replay(w, policy=policy)
            np.testing.assert_allclose(flow, late(w))
            self.assertEqual(len(failures), 4)
        ticks = iter(np.arange(30, dtype=float))
        flow, _, missed = replay(w, clock=lambda: next(ticks))
        self.assertTrue(all(reason == "TimeoutError" for _, reason in missed))
        np.testing.assert_allclose(flow, late(w))

    def test_terminal_failure_after_one_valid_step(self):
        w = Window(23., 20., np.zeros(4))
        actions, _, failures = replay(w, policy=lambda sub: .95 if len(sub.schedule) == 4 else 5.)
        self.assertEqual(len(failures), 3)
        np.testing.assert_allclose(actions, [.95, 0., 0., 1.9])
        with self.assertRaises(ValueError):
            settlement(w, actions, np.full((4, 2), np.nan))

    def test_random_profiles_always_reach_target_with_no_reversal(self):
        rng = np.random.default_rng(42)
        for _ in range(60):
            program = rng.uniform(-3., 3., 5)
            direction = rng.choice([-1., 1.])
            witness = program + direction*rng.uniform(0., 1., 5)
            target = 20.-stored(witness).sum()
            w = Window(20., target, program)
            actions, _, _ = replay(w)
            self.assertTrue(np.all(direction*(actions-program) >= -1e-6))
            self.assertAlmostEqual(20.-stored(actions).sum(), target)

    def test_conditional_solve_matches_enumerated_kinks_and_endpoint(self):
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            try:
                env.start()
            except gp.GurobiError as exc:
                self.skipTest(f"Local solver unavailable ({exc.errno})")
            rates = np.array([[-50., 70.], [90., -40.]])
            for schedule in (np.array([-2., 2.]), np.array([2., -3.])):
                for end in (18., 23.):
                    w = Window(20., end, schedule)
                    best = -np.inf
                    # A two-period piecewise linear optimum is on a boundary,
                    # a zero crossing or at a scheduled injection.
                    for t in (0, 1):
                        for ac in (-5., 0., 5., schedule[t]):
                            other = float(meter(w.soc - end - stored(ac)))
                            actions = np.roll([ac, other], t)
                            try:
                                cash = sum(settlement(w, actions, rates))
                            except ValueError:
                                continue
                            best = max(best, cash)
                    _, value, bound = oracle(w, rates, env)
                    self.assertAlmostEqual(value, best, places=5)
                    self.assertAlmostEqual(bound, best, places=5)
