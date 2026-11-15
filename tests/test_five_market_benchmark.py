import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from pyomo.opt import SolverResults, TerminationCondition

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import FixedReserve, Opportunity, TradingBatch, solve_benchmark


class FiveMarketBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def plan(self, batches, *, recovery_start=3, up=None, down=None):
        battery = Battery(charge_efficiency=1, discharge_efficiency=1)
        price = np.zeros(4)
        result = solve_benchmark(price, price if up is None else up, price if down is None else down,
                                 batches, recovery_start, 0, battery, TradingCosts(wear_eur_mwh_discharged=0),
                                 0, self.solver, fixed_day_ahead=price)
        self.assertAlmostEqual(result.upper_eur, result.feasible_eur)
        return result.feasible_eur

    def test_hindsight_respects_matched_volume_and_one_quote_per_contract(self):
        time = pd.Timestamp("2026-08-03T20:00:00Z")
        window = TradingBatch(time, (Opportunity(0, .60, .60, 10, 100), Opportunity(1, 0, .60, 0, 90)),
                              "Continuous")
        self.assertAlmostEqual(self.plan([window]), 48.0)

    def test_unpublished_auction_blocks_trading_until_confirmation(self):
        first = pd.Timestamp("2026-08-03T17:00:00Z")
        second = first + pd.Timedelta(hours=1)
        auction = TradingBatch(first, (Opportunity(0, .50, 0, 10, 0), Opportunity(1, 0, .50, 0, 65)),
                               "IDA2", pd.NaT)
        tape = TradingBatch(second, (Opportunity(0, .50, 0, 20, 0), Opportunity(1, 0, .50, 0, 60)),
                             "Continuous")
        self.assertAlmostEqual(self.plan([auction, tape]), 27.50)
        confirmed = TradingBatch(first, auction.orders, auction.market, first + pd.Timedelta(minutes=30))
        self.assertAlmostEqual(self.plan([confirmed, tape]), 47.50)

    def test_hindsight_cannot_cycle_through_imbalance(self):
        credit = np.full(4, 500.)
        self.assertAlmostEqual(self.plan([], recovery_start=1, up=credit, down=-credit), 0.)

    def test_time_limit_keeps_certified_bound_without_an_incumbent(self):
        results = SolverResults()
        results.solver.termination_condition = TerminationCondition.maxTimeLimit
        results.problem.upper_bound = 250.0
        prices = np.zeros(4)
        result = solve_benchmark(prices, prices, prices, [], 3, 0, Battery(), TradingCosts(), 0,
                                 ("highs", Mock(solve=Mock(return_value=results))), fixed_day_ahead=prices)
        self.assertIsNone(result.feasible_eur)
        self.assertEqual(result.upper_eur, 250.0)

    def test_fixed_reserve_uses_gross_metering_and_preserves_awarded_power(self):
        prices = np.full(2, 40.)
        battery = Battery(4, 4, 4, 2, .8, .8)
        reserve = FixedReserve(np.zeros(2), 50., 10., np.array([[4., 4.], [0., 0.]]),
                               np.array([[.5, .5], [0., 0.]]), np.array([[200., 50.], [0., 0.]]), True)
        batch = TradingBatch(pd.Timestamp("2026-08-03T20:00:00Z"), (Opportunity(0, 0, .5, 0, 500),), "Continuous")
        result = solve_benchmark(prices, prices, prices, [batch], 1, 2, battery, TradingCosts(wear_eur_mwh_discharged=0),
                                 0, self.solver, fixed_reserve=reserve)
        self.assertAlmostEqual(result.feasible_eur, 50 + 10 + 75 - .28125 * 40)
        self.assertAlmostEqual(result.upper_eur, result.feasible_eur)
