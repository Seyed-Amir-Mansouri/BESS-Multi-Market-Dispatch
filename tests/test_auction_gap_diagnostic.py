import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import Opportunity, TradingBatch, build_benchmark, solve_benchmark_model
from experiments.auction_gap_diagnostic import CASES, partial_fill_limits, summarize, verify_solution


class AuctionGapDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        self.costs = TradingCosts(wear_eur_mwh_discharged=0.)
        self.solver = make_solver("highs")
        self.zero = np.zeros(4)
        self.batches = (TradingBatch(pd.Timestamp("2026-08-01T10:00Z"), (
            Opportunity(0, 2., 0., 10., 0.), Opportunity(1, 0., 2., 0., 100.)), "IDA1"),)

    def solve(self, *, protected=False):
        model = build_benchmark(self.zero, self.zero, self.zero, self.batches, 4, 0.,
                                self.battery, self.costs, 0., self.solver, fixed_day_ahead=self.zero)
        if protected:
            partial_fill_limits(model, self.batches, self.zero, self.battery, 4, 0.)
        model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
        return model, solve_benchmark_model(model, self.solver)

    def test_perfect_fill_round_trip_is_excluded_when_each_side_must_preserve_target(self):
        _, perfect = self.solve()
        _, protected = self.solve(protected=True)
        self.assertAlmostEqual(perfect.feasible_eur, 180.)
        self.assertAlmostEqual(protected.upper_eur, 0.)

    def test_cash_audit_reconstructs_fills_and_rejects_a_changed_execution_price(self):
        model, _ = self.solve()
        verify_solution(model, self.batches, self.zero, self.zero, self.zero, self.zero, self.battery, self.costs, 0.)
        changed = (replace(self.batches[0], orders=(replace(self.batches[0].orders[0], buy_cost=11.),
                                                   self.batches[0].orders[1])),)
        with self.assertRaisesRegex(RuntimeError, "cash audit"):
            verify_solution(model, changed, self.zero, self.zero, self.zero, self.zero, self.battery, self.costs, 0.)

    def test_effect_ranges_account_for_uncertainty_in_both_benchmarks(self):
        row = {"date": "2026-08-01", "strategy_eur": 100.}
        bounds = {"recovery_only": (100., 101.), "free_ida3": (110., 112.),
                  "free_ida2_ida3": (130., 135.), "free_all_auctions": (145., 150.),
                  "partial_fill_ceiling": (105., 108.), "free_day_ahead": (180., 190.)}
        for case, (feasible, upper) in bounds.items():
            row[f"{case}_feasible_eur"] = feasible
            row[f"{case}_upper_eur"] = upper
        with TemporaryDirectory() as folder:
            _, effects = summarize(pd.DataFrame([row]), Path(folder))
        self.assertEqual(effects[1]["gain_lower_eur"], 9.)
        self.assertEqual(effects[1]["gain_upper_eur"], 12.)
        self.assertEqual(effects[-1]["gain_lower_eur"], 30.)
        self.assertEqual(effects[-1]["gain_upper_eur"], 45.)


if __name__ == "__main__":
    unittest.main()
