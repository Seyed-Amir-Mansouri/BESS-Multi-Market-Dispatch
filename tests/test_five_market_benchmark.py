import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
from pyomo.opt import SolverResults, TerminationCondition

from bess_optimizer.auction_stack import solve_auction_plan
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from bess_optimizer.five_market_benchmark import (
    BenchmarkSolution, FixedReserve, Opportunity, TradingBatch, auction_opportunities, check_continuous_fills, continuous_batches,
    monthly_performance, solve_benchmark, solve_benchmark_model, summarize_ledger,
)
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market_inputs import read_market_inputs
from bess_optimizer.overnight_hindsight import DeliveryDay, compare
from bess_optimizer.reserve_activation import activation_ledger


class FiveMarketBenchmarkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_reference_precision_keeps_the_callers_trading_options(self):
        solver = make_solver("highs")
        solver[1].options["primal_feasibility_tolerance"] = 1e-6
        original = dict(solver[1].options)
        prices = np.array([10., 20., 30.])
        result = solve_benchmark(prices, prices, prices, (), 3, 0., Battery(), TradingCosts(), 0., solver)
        self.assertIsNotNone(result.feasible_eur)
        self.assertEqual(dict(solver[1].options), original)

    def test_market_input_hashes_allow_copies_and_reject_a_revised_csv(self):
        with TemporaryDirectory() as folder:
            auctions, esios, gas, copy = (Path(folder) / name for name in ("auctions.csv", "esios.csv", "gas.csv", "copy.csv"))
            for path in (auctions, esios, gas, copy):
                path.write_bytes(b"price\n45.10\n")
            frames, original = read_market_inputs(auctions, esios, gas)
            _, copied = read_market_inputs(auctions, esios, copy, expected=original)
            self.assertEqual(original, copied)
            self.assertEqual(frames[2]["price"].iat[0], 45.1)
            copy.write_bytes(b"price\n45.11\n")
            with self.assertRaisesRegex(ValueError, "The gas input differs"):
                read_market_inputs(auctions, esios, copy, expected=original)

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

    def test_market_cash_matches_one_joint_solution_and_deducts_shared_wear(self):
        zeros = np.zeros(4)
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        costs = TradingCosts(wear_eur_mwh_discharged=5.)
        auction = TradingBatch(pd.Timestamp("2026-08-01T13:00Z"),
                               (Opportunity(0, 1., 0., 10., 0.), Opportunity(1, 0., 1., 0., 30.)), "IDA1")
        continuous = TradingBatch(pd.Timestamp("2026-08-01T17:00Z"),
                                  (Opportunity(2, 1., 0., 10., 0.), Opportunity(3, 0., 1., 0., 100.)), "Continuous")
        result = solve_benchmark(zeros, zeros, zeros, (auction, continuous), 3, 0., battery, costs,
                                 0., self.solver, fixed_day_ahead=zeros)
        self.assertAlmostEqual(result.market_cash["IDA1"], 20.)
        self.assertAlmostEqual(result.market_cash["Continuous"], 90.)
        self.assertAlmostEqual(result.market_cash["Battery costs"], -10.)
        self.assertAlmostEqual(sum(result.market_cash.values()), result.feasible_eur)

    def test_full_hindsight_uses_the_same_day_ahead_fill_and_recovery_limits(self):
        battery = Battery(20, 20, 20, 10, 1., 1.)
        prices = np.tile([0., 100.], 4)
        hours, costs = np.full(len(prices), .25), TradingCosts()
        limits = {"minimum_day_ahead_fill": .5, "day_ahead_recovery_periods": 1}
        plan = solve_dispatch(prices, hours, battery, costs, self.solver, **limits)
        arguments = (prices, prices, prices, (), 7, 0., battery, costs, 0., self.solver)
        guarded = solve_benchmark(*arguments, **limits)
        original = solve_benchmark(*arguments)
        self.assertAlmostEqual(guarded.feasible_eur, plan.settle(prices, costs, hours=hours).sum())
        self.assertAlmostEqual(guarded.upper_eur, guarded.feasible_eur)
        self.assertLess(guarded.feasible_eur, original.feasible_eur)
        empty = np.zeros_like(prices)
        auction_only, _ = solve_auction_plan(prices, [(empty, empty, empty)] * 3, battery, costs,
                                             AuctionAssumptions(final_import_fee_eur_mwh=0.), self.solver, **limits)
        self.assertAlmostEqual(auction_only, guarded.feasible_eur)

    def test_timeout_without_an_incumbent_reports_the_feasible_day_ahead_plan(self):
        battery = Battery(20, 20, 20, 10, .95, .95)
        prices = np.tile([-5., 100.], 4)
        costs = TradingCosts(export_eur_mwh=.50, revenue_tax_fraction=.049, high_power_wear_mw=12., high_power_wear_eur_mwh=2.)
        args = (prices, prices, prices, (), 7, 0., battery, costs, .0407, self.solver)
        guard = {"minimum_day_ahead_fill": .8, "day_ahead_recovery_periods": 1}
        exact = solve_benchmark(*args, **guard)
        bound = exact.upper_eur + 20.
        with patch("bess_optimizer.five_market_benchmark.solve_benchmark_model", return_value=BenchmarkSolution(None, bound)):
            timed = solve_benchmark(*args, **guard, fallback_solver=self.solver)
        self.assertAlmostEqual(timed.feasible_eur, exact.feasible_eur)
        self.assertEqual(timed.upper_eur, bound)
        self.assertTrue(timed.used_day_ahead_fallback)
        self.assertAlmostEqual(sum(timed.market_cash.values()), timed.feasible_eur)
        self.assertAlmostEqual(timed.market_cash["Continuous"], 0.)

    def test_gurobi_time_limit_can_report_a_placeholder_without_an_incumbent(self):
        result = SolverResults()
        result.solver.termination_condition = TerminationCondition.maxTimeLimit
        result.problem.upper_bound = 120.
        result.problem.number_of_solutions = 0
        result.solution.add()
        model = Mock()
        backend = Mock(options={})
        backend.solve.return_value = result
        self.assertEqual(solve_benchmark_model(model, ("gurobi", backend)), BenchmarkSolution(None, 120.))
        model.solutions.load_from.assert_not_called()

    def test_auction_only_profit_tightens_the_full_benchmark_lower_bound(self):
        prices = np.zeros(4)
        battery = Battery(charge_efficiency=1., discharge_efficiency=1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        auction = TradingBatch(pd.Timestamp("2026-08-01T13:00Z"),
                               (Opportunity(0, 1., 0., 10., 0.), Opportunity(1, 0., 1., 0., 60.)), "IDA1")
        continuous = TradingBatch(pd.Timestamp("2026-08-01T17:00Z"), (Opportunity(2, 0., 1., 0., 100.),), "Continuous")
        setup = (3, 0., battery, costs, 0., self.solver)
        full = solve_benchmark(prices, prices, prices, (auction, continuous), *setup)
        restricted = solve_benchmark(prices, prices, prices, (auction,), *setup)

        def timeout_full(model, solver, *, known_upper_eur=None):
            if known_upper_eur is not None:
                return solve_benchmark_model(model, solver, known_upper_eur=known_upper_eur)
            return BenchmarkSolution(None, full.upper_eur)

        with patch("bess_optimizer.five_market_benchmark.solve_benchmark_model", side_effect=timeout_full):
            result = solve_benchmark(prices, prices, prices, (auction, continuous), *setup, auction_floor_solver=self.solver)
        self.assertGreater(restricted.feasible_eur, 0.)
        self.assertAlmostEqual(result.feasible_eur, restricted.feasible_eur)
        self.assertAlmostEqual(result.upper_eur, full.upper_eur)
        self.assertTrue(result.used_auction_floor)

    def test_monthly_profit_gap_uses_totals_and_preserves_partial_month_dates(self):
        ledger = pd.DataFrame({"date": ["2026-06-29", "2026-06-30", "2026-07-01"],
                               "rolling_eur": [40., 160., -5.], "full_five_market_feasible_eur": [80., 200., 5.],
                               "full_five_market_eur": [120., 200., 10.]})
        june, july = monthly_performance(ledger)
        self.assertEqual((june["first"], june["last"], june["days"]), ("2026-06-29", "2026-06-30", 2))
        np.testing.assert_allclose(june["gap_fraction"], [1 - 200 / 280, 1 - 200 / 320])
        self.assertEqual(june["worst_10pct_daily_eur"], 40.)
        self.assertIsNone(july["gap_fraction"])
        self.assertEqual(july["worst_10pct_daily_eur"], -5.)

    def test_gap_attribution_uses_opposing_bounds_for_the_day_ahead_difference(self):
        ledger = pd.DataFrame({"date": ["2026-06-29", "2026-06-30"], "rolling_eur": [80., 80.],
                               "fixed_five_market_feasible_eur": [120., 100.], "fixed_five_market_eur": [140., 140.],
                               "full_five_market_feasible_eur": [180., 110.], "full_five_market_eur": [200., 160.]})
        self.assertEqual(summarize_ledger(ledger)["gap_attribution_eur"], {
            "improve_later_trades_at_fixed_day_ahead": [60., 120.], "also_change_day_ahead": [40., 140.],
        })
        ledger = ledger.assign(auctions_eur=[75., 85.], fixed_auction_feasible_eur=[90., 90.],
                               fixed_auction_hindsight_eur=[100., 130.])
        self.assertEqual(summarize_ledger(ledger)["fixed_day_ahead_market_comparison_eur"], {
            "improve_intraday_auctions": [20., 70.], "add_continuous_in_hindsight": [20., 100.],
            "continuous_in_replay": 0.,
        })

    def test_market_revenue_tax_uses_gross_sales_and_excludes_ineligible_markets(self):
        time = pd.Timestamp("2026-08-03T20:00:00Z")
        orders = (Opportunity(0, 1., 0., 11., 0.), Opportunity(1, 0., 1., 0., 99., fee_eur_mwh=1.))
        prices = np.zeros(4)
        battery = Battery(charge_efficiency=1, discharge_efficiency=1)
        costs = TradingCosts(export_eur_mwh=.50, wear_eur_mwh_discharged=0., revenue_tax_fraction=.049,
                             revenue_tax_markets=("IDA2",))
        for market, expected in (("IDA2", 82.60), ("Continuous", 87.50)):
            result = solve_benchmark(prices, prices, prices, (TradingBatch(time, orders, market),),
                                     3, 0., battery, costs, 0., self.solver, fixed_day_ahead=prices)
            self.assertAlmostEqual(result.feasible_eur, expected)
            self.assertAlmostEqual(result.upper_eur, expected)

    def test_hindsight_cannot_combine_the_best_limit_with_another_quotes_fill_size(self):
        time = pd.Timestamp("2026-08-03T20:00:00Z")
        offer = Opportunity(0, 0., 1., 0., 100., sell_tiers=((.5, 100.), (1., 60.)))
        offset = Opportunity(1, 1., 0., 0., 0.)
        self.assertAlmostEqual(self.plan([TradingBatch(time, (offer, offset), "Continuous")]), 60.)

    def test_hindsight_contains_an_adaptive_bid_that_could_not_fill_at_the_fixed_limit(self):
        timeline = pd.date_range("2026-08-03", periods=2, freq="15min", tz="UTC")
        rows = pd.DataFrame({"ida_status": "cleared", "ida_price": -20., "ida_buy_volume": 0., "ida_sell_volume": 8.},
                            index=timeline)
        estimates = np.tile([-50, -48, -45, -43, -40, -25, -15, -10, -5], (2, 1))
        stage = rows, estimates, (np.tile([4., 0.], (2, 1)), np.zeros(2), estimates.T)
        assumptions = AuctionAssumptions(opposing_volume_share=1.)
        self.assertEqual(auction_opportunities(stage, timeline, Battery(), assumptions), ())
        quotes = auction_opportunities(stage, timeline, Battery(), assumptions, quote_quantiles=(.90,))
        self.assertEqual([quote.buy_mwh for quote in quotes], [1., 1.])

    def test_hindsight_can_fill_at_the_calibrated_limit(self):
        decision = pd.Timestamp("2026-08-03T20:00:00Z")
        timeline = pd.DatetimeIndex([decision + pd.Timedelta(hours=2)])
        expiry = decision + pd.Timedelta(minutes=30)
        stamp = (decision + pd.Timedelta(seconds=4)).value
        tape = {0: (np.array([stamp]), np.array([106.]), np.array([4.]))}
        volume = np.array([[4., 4.]])
        window = decision, np.full((1, 9), 150.), volume, {0: decision - pd.Timedelta(minutes=2)}, pd.DatetimeIndex([expiry])
        quote = Mock(predict_window=Mock(return_value=(None, np.full((1, 9), 100.), None)))
        args = (timeline, tape, decision, expiry, np.array([150.]), Battery(),
                AuctionAssumptions(opposing_volume_share=1., quote_buffer_eur_mwh=3.), 2.)
        with patch("bess_optimizer.five_market_benchmark.continuous_windows", return_value=[window]):
            recent, = continuous_batches(*args)
            calibrated, = continuous_batches(*args, price_model=quote)
        self.assertEqual(recent.orders[0].sell_mwh, 0.)
        self.assertAlmostEqual(calibrated.orders[0].sell_credit, 96.90)
        self.assertEqual(calibrated.orders[0].sell_mwh, 1.)

    def test_calibrated_fill_audit_requires_the_same_limit_and_position(self):
        day = pd.Timestamp("2026-08-03T00:00:00Z")
        timeline = pd.DatetimeIndex([day + pd.Timedelta(hours=2)])
        baseline = pd.DataFrame({"exported_mwh": [1.], "imported_mwh": [0.], "price_eur_mwh": [40.]})
        delivered = pd.DataFrame({"ida1_filled_mwh": [-.025], "ida2_filled_mwh": [0.], "ida3_filled_mwh": [0.],
                                  "da_trade_eur": [40.], "scheduled_mwh": [1.025]})
        batches = [TradingBatch(day, (Opportunity(0, 0., .1, 0., 96.9),), "Continuous")]
        orders = pd.DataFrame({"delivery_utc": timeline, "decision_utc": [day], "filled_mwh": [.05], "limit_eur_mwh": [97.]})
        check_continuous_fills(day, timeline, baseline, delivered, batches, orders, .1)
        with self.assertRaisesRegex(ValueError, "cannot reproduce a recorded continuous fill"):
            check_continuous_fills(day, timeline, baseline, delivered, batches, orders.assign(limit_eur_mwh=96.), .1)
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            check_continuous_fills(day, timeline, baseline, delivered, batches, orders.iloc[:0], .1)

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
                                 ("highs", Mock(options={}, solve=Mock(return_value=results))), fixed_day_ahead=prices)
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

    def test_benchmark_and_activation_ledger_charge_wear_on_the_same_burst(self):
        prices = np.zeros(2)
        battery = Battery(4., 4., 4., 2., 1., 1.)
        costs = TradingCosts(high_power_wear_mw=3., high_power_wear_eur_mwh=20.)
        awards = np.array([[4., 0.], [0., 0.]])
        activity = np.array([[.5, 0.], [0., 0.]])
        rates = np.full((2, 2), 100.)
        reserve = FixedReserve(prices, 0., 0., awards, activity, rates, True)
        rows = pd.DataFrame({"delivery_utc": pd.date_range("2026-08-01", periods=2, freq="15min", tz="UTC"),
                             "scheduled_mwh": prices, "imbalance_up": prices, "imbalance_down": prices})
        summary, ledger = activation_ledger(rows, awards, (activity, rates), battery, costs, 1, export_first=True)
        self.assertTrue(summary["fully_delivered"])
        self.assertAlmostEqual(ledger["high_power_export_mwh"].iat[0], .125)
        self.assertAlmostEqual(ledger["wear_eur"].sum(), 5.)
        claimed = (ledger["activation_eur"] - ledger["wear_eur"]).sum()
        result = solve_benchmark(prices, prices, prices, [], 1, 2, battery, costs, 0., self.solver, fixed_reserve=reserve)
        self.assertAlmostEqual(result.feasible_eur, claimed)
        self.assertAlmostEqual(result.upper_eur, claimed)

    def test_overnight_benchmark_buys_on_one_day_and_sells_on_the_next(self):
        dates = pd.date_range("2026-08-01", periods=2)
        imbalance = np.zeros(2)
        days = [DeliveryDay(date, np.full(2, price), imbalance, imbalance, (), 2, 2., 2., 0.)
                for date, price in zip(dates, (10., 100.), strict=True)]
        battery = Battery(4, 4, 4, 2, 1, 1)
        shared = ((1., 3.), battery, TradingCosts(wear_eur_mwh_discharged=0), 0., 0., self.solver)
        linked = compare(days, 2, *shared)
        partitioned = compare(days, 1, *shared)
        self.assertAlmostEqual(linked["hindsight_feasible_eur"].sum(), 90.)
        self.assertAlmostEqual(linked["priced_upper_eur"].sum(), 90.)
        self.assertAlmostEqual(partitioned["hindsight_feasible_eur"].sum(), 0.)
        self.assertAlmostEqual(partitioned["priced_upper_eur"].sum(), 90.)

    def test_linked_benchmark_uses_feasible_day_ahead_profit_if_full_solve_stops_early(self):
        day = pd.Timestamp("2026-08-03")
        batch = TradingBatch(day.tz_localize("UTC"), (Opportunity(0, .05, 0., 50., 0.),), "Continuous")
        delivery = DeliveryDay(day, np.array([10., 100.]), np.zeros(2), np.zeros(2), (batch,), 2, 2., 2., 0.)
        battery = Battery(4, 4, 4, 2, 1, 1)

        def solve(model, solver):
            if len(model.day[0].batch):
                return BenchmarkSolution(None, 95.)
            return solve_benchmark_model(model, solver)

        with patch("bess_optimizer.overnight_hindsight.solve_benchmark_model", side_effect=solve):
            result = compare([delivery], 1, (1., 3.), battery, TradingCosts(wear_eur_mwh_discharged=0), 0., 0., self.solver)
        self.assertAlmostEqual(result["hindsight_feasible_eur"].iat[0], 90.)
        self.assertAlmostEqual(result["priced_upper_eur"].iat[0], 95.)
