from itertools import product
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.overnight_hindsight import DeliveryDay, linked_model
from experiments.balancing_opportunity_bounds import relaxed_gain
from experiments.balancing_reference import add_phase2, extend, frontier, verify_phase2
from experiments.balancing_reference_report import MONEY, bracket, compare, unilateral_stress
from experiments.mfrr_scheduled_replay import ETA, WEAR
from experiments.phase2_policy import Outcome
from tests.test_mfrr_scheduled_replay import example


def book(side, *levels):
    return Outcome(side, levels, (), ())


def synthetic(records):
    solver = make_solver("highs")
    n = len(records)
    prices = np.full(n, 40.)
    rates = np.zeros(n)
    day = DeliveryDay(pd.Timestamp("2026-03-20"), prices, rates, rates, (), n - 8, 20., 20., 0.)
    model = linked_model([day], (0., 40.), Battery(), TradingCosts(), .0407, 2., solver)
    add_phase2(model, day, records)
    return model, day, solver[1]


class PhaseTwoReference(unittest.TestCase):
    def test_strict_price_and_partial_tick(self):
        bids = list(frontier(book("down", (4., .037), (5., 20.)), (0., 500.)))
        self.assertEqual(bids, [(4.01, 1, 0.), (4.01, 2, .037), (5.01, 50, 0.)])
        self.assertEqual(list(frontier(book("up", (40., 4.)), (0., 500.))), [(39.99, 50, 0.)])
        self.assertEqual(list(frontier(book("down", (0., 2.)), (0., 500.))), [(.01, 50, 0.)])
        with self.assertRaisesRegex(ValueError, "mandatory defensive"):
            list(frontier(book("down", (-1., 1.)), (0., 500.)))
        with self.assertRaisesRegex(ValueError, "tick"):
            list(frontier(book("up", (40.009, 1.)), (0., 500.)))

    def test_unrelated_system_direction_does_not_constrain_day_ahead(self):
        records = [book("down", (4., 1.))] * 12
        model, day, solver = synthetic(records)
        p = model.day[0].reduction
        # First interval is a purchase while the system buys back sales.
        model.same = pyo.Constraint(expr=p.da[0] == -4.)
        model.end = pyo.Constraint(expr=p.da[1] == 4. * ETA**2)
        for t in range(2, 12):
            p.pre[t].fix(20.)
        model.offer = pyo.Constraint(expr=sum(p.offer.values()) == 0.)
        result = solver.solve(model)
        self.assertTrue(pyo.check_optimal_termination(result))
        self.assertAlmostEqual(verify_phase2(model.day[0], day, records, pd.DataFrame()), 0.)

    def test_partial_award_reconstructed_and_charge_budget_binds(self):
        records = [book("down", (4., .037))] + [book("down", (5., 10.))] * 11
        model, day, solver = synthetic(records)
        p = model.day[0].reduction
        model.choose = pyo.Constraint(expr=p.fill[0] == -.037)
        model.objective.set_value(sum(p.offer.values()))
        self.assertTrue(pyo.check_optimal_termination(solver.solve(model)))
        trace = pd.DataFrame()
        paid = verify_phase2(model.day[0], day, records, trace)
        self.assertAlmostEqual(trace.phase2_offer_mwh.sum(), 1.9)
        self.assertAlmostEqual(trace.phase2_offer_mwh.iat[0], .05)
        self.assertAlmostEqual(paid, -.037 * 4.01 - 1.85 * 5.01)
        self.assertAlmostEqual(trace.phase2_fill_mwh.iloc[4:].abs().sum(), 0.)

    def test_up_direction_reduces_import_and_restores_da_mark(self):
        records = [book("up", (105., 3.))] * 12
        model, day, solver = synthetic(records)
        p = model.day[0].reduction
        model.order = pyo.Constraint(expr=p.offer[0] == 1.)
        self.assertTrue(pyo.check_optimal_termination(solver.solve(model)))
        trace = pd.DataFrame()
        paid = verify_phase2(model.day[0], day, records, trace)
        self.assertAlmostEqual(paid, trace.phase2_fill_mwh.sum() * 104.99)
        self.assertLessEqual(trace.original_da_mwh.iat[0], -1. + 1e-6)
        self.assertAlmostEqual(pyo.value(p.adjust), paid - 40 * trace.phase2_fill_mwh.sum())
        self.assertLessEqual(trace.phase2_offer_mwh.sum(), 2. / ETA + 1e-7)


class ScheduledBound(unittest.TestCase):
    def test_pending_credit_matches_enumeration(self):
        rates = np.array([[0, 0], [240., 5.], [110., -120.], [200., -10.], [170., -210.], [0, 0]])
        caps = np.array([[5, 5], [5, 0], [0, 5], [5, 0], [2, 4], [5, 5]])
        for pending in (False, True):
            best = 0.
            for path in product(*(range(-d, u+1) for u, d in caps[1:-1])):
                a = np.array(path)
                u, d = np.maximum(0, a).cumsum(), np.maximum(0, -a).cumsum()
                prior_u, prior_d = (np.r_[0, 0, v[:-2]] if pending else v for v in (u, d))
                if (np.any((a > 0) & (u > 8 * ETA + ETA**2 * prior_d))
                        or np.any((a < 0) & (d > 8 * ETA + ETA**2 * prior_u))):
                    continue
                cash = (a * np.where(a > 0, rates[1:-1, 0], rates[1:-1, 1])).sum() * .25
                for slope in (-80., 110.):
                    variation = np.maximum(-slope * ETA * a, -(slope / ETA + WEAR) * a)
                    best = max(best, cash + variation.sum() * .25)
            value = relaxed_gain(rates, caps, 6, -80., 110., pending=pending)
            self.assertAlmostEqual(value, best)
            if pending:
                self.assertLess(value, relaxed_gain(rates, caps, 6, -80., 110.))

    def test_recovery_and_entry_guards(self):
        rows = example()
        prices = np.full((len(rows), 2), 320.)
        cap = np.zeros_like(prices, dtype=int)
        cap[[0, -1, -6]] = 5
        self.assertEqual(relaxed_gain(prices, cap, len(rows) - 5, -50., 100.), 0.)
        cap[70, 0] = 4
        cash = dict.fromkeys(MONEY, 0.)
        combined, status = extend(rows, cash, (prices, cap, cap, 0))
        self.assertEqual(status, "priced")
        self.assertGreater(sum(combined.values()), 0.)
        self.assertLessEqual(sum(combined.values()), relaxed_gain(prices, cap, len(rows)-5, -50., 100., pending=True))
        combined, status = extend(rows.assign(da_known_at=pd.NaT), cash, (prices, cap, cap, 0))
        self.assertEqual(status, "late initial position")
        self.assertEqual(combined, cash)
        with self.assertRaises(ValueError):
            relaxed_gain(prices, cap + 6, len(rows)-5, 20., 50.)


class ReferenceBrackets(unittest.TestCase):
    def test_fill_pair_cannot_hide_one_sided_risk(self):
        orders = example()
        orders.loc[2, "ida2_filled_mwh"] = -4.
        orders.loc[3, "ida2_filled_mwh"] = 4. * ETA**2
        outcome = unilateral_stress(orders)
        self.assertTrue(outcome["ida2_physical"])
        self.assertFalse(outcome["ida2_buffer"])
        self.assertTrue(outcome["ida3_buffer"])
        orders["opening_mwh"] = orders["closing_mwh"] = 2.
        self.assertFalse(unilateral_stress(orders)["ida2_physical"])

    def test_late_confirmation_prevents_reuse(self):
        cash = dict.fromkeys(MONEY, 0.)
        cash["cash_DA"] = 110.
        parent = pd.Series(dict(cash, upper_eur=112., capacity_access=True))
        options = pd.DataFrame([dict(cash, conditional_eur=52.)], index=["D public"])
        options["cash_DA"] = 50.
        trial = dict(redispatch=True, reserve=False, upper=70.)
        report = dict(paths={"phase2_ordinary": trial}, timely=False, access=True, date="2026-07-24")
        bound = SimpleNamespace(ordinary_pending=35., reserve_pending=90., possible=True)
        for enabled, amount in ((False, 70.), (True, 105.)):
            certified = bracket(report, parent, bound, options, True, enabled)
            self.assertEqual(certified["upper_eur"], amount)
            self.assertEqual(certified["lower_eur"], 50.)
        report["timely"] = True
        with self.assertRaisesRegex(ValueError, "below feasible"):
            bracket(report, parent, bound, options, True, False)

    def test_percentages_use_ratio_of_totals(self):
        parts = {f"pf_{k}": 0. for k in MONEY}
        parts["pf_cash_DA"] = 120.
        table = compare(pd.DataFrame([dict(parts, lower_eur=120., upper_eur=150., net_eur=90.,
                                           baseline_eur=75., gain_eur=15.)]))
        self.assertAlmostEqual(table.gain_pct.iat[0], 20.)
        self.assertAlmostEqual(table.capture_low_pct.iat[0], 60.)
        self.assertAlmostEqual(table.capture_high_pct.iat[0], 75.)


if __name__ == "__main__":
    unittest.main()
