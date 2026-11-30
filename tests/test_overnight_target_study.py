import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from bess_optimizer.day_ahead_horizon import previous_intraday_spread
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import TradingBatch, build_benchmark, solve_benchmark_model
from bess_optimizer.ida1 import (
    AuctionAssumptions, AuctionContinuation, dispatch_after_fills, estimate_bid_economics, make_bids, scheduled_dispatch,
)
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import FIXED, replay_contract, verify_reference


class OvernightTargetStudyTest(unittest.TestCase):
    def test_linked_benchmark_rejects_a_control_with_different_market_access(self):
        dates = pd.date_range("2026-11-01", "2026-11-02")
        reference = pd.DataFrame(index=dates)
        contract = replay_contract({}, {"auctions": "archive"}, (10., 30.), (Market.IDA1, Market.IDA2, Market.IDA3))
        settings = {**contract, "dates": dates.strftime("%Y-%m-%d").to_list(), "strategies": [FIXED]}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "replay.json"
            path.write_text(json.dumps(settings), encoding="utf-8")
            verify_reference(path.parent, reference, contract)
            settings["markets"] = ["DA", "IDA2", "IDA3"]
            path.write_text(json.dumps(settings), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "match the benchmark"):
                verify_reference(path.parent, reference, contract)

    def test_forward_spread_requires_publication_before_the_decision(self):
        tomorrow = pd.Timestamp("2026-05-03")
        day = (tomorrow - pd.Timedelta(days=1)).date()
        delivery = Market.DAY_AHEAD.periods(day)
        gate = pd.Timestamp(Market.IDA3.intraday_gate(day))
        history = pd.DataFrame({"date": [tomorrow] * 2, "quarter": [0, 1], "lag_1d": [30., 35.]})
        auctions = pd.DataFrame({"market": [Market.IDA2] * 2, "status": ["cleared"] * 2, "delivery_utc": delivery[:2],
                                 "price_eur_mwh": [40., 55.],
                                 "volume_report_issued_at": [gate - pd.Timedelta(minutes=1), gate]})
        np.testing.assert_equal(previous_intraday_spread(history, auctions, Market.IDA3), [10., np.nan])

    def test_target_has_to_be_reachable_if_no_bids_fill(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        solver = make_solver("highs")
        costs, assumptions = TradingCosts(wear_eur_mwh_discharged=0.), AuctionAssumptions()
        schedule = np.zeros(4)
        hours = np.full(len(schedule), .25)
        quantiles = np.repeat(np.full((len(schedule), 1), 5.), 9, axis=1)
        path = quantiles[:, 4][None, :]
        baseline = scheduled_dispatch(schedule, hours, battery, solver)
        economics = estimate_bid_economics(np.full(len(schedule), 5.), quantiles, path, np.zeros((len(schedule), 2)),
                                          (0., 0.), battery, costs, assumptions)
        audit = {}
        future = AuctionContinuation((0., 8.), hours, np.full(len(schedule), 100.), 4.)
        bids, _ = make_bids(baseline, hours, quantiles, battery, costs, assumptions, solver, economics,
                           max_terminal_error_mwh=2., recovery_start=3, quote_audit=audit, continuation=future)
        np.testing.assert_array_equal(bids, 0.)
        self.assertAlmostEqual(audit["closing_target_mwh"], 5.)
        physical = dispatch_after_fills(schedule, hours, replace(battery, terminal_soc_mwh=5.), solver, first_period=3)
        np.testing.assert_allclose(physical.soc_mwh, [4., 4., 4., 5.])

    def test_revision_requires_the_buffer_after_forecast_recovery_cost(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        solver = make_solver("highs")
        costs, assumptions = TradingCosts(wear_eur_mwh_discharged=0.), AuctionAssumptions()
        hours = np.full(4, .25)
        quantiles = np.full((4, 9), 5.)
        baseline = scheduled_dispatch(np.zeros(4), hours, battery, solver)
        economics = estimate_bid_economics(np.full(4, 5.), quantiles, quantiles[:, 4][None, :], np.zeros((4, 2)),
                                          (0., 0.), battery, costs, assumptions)
        # Charging one MWh today has a forecast value of €100 tomorrow and a €5 recovery cost.
        future = AuctionContinuation((0., 8.), hours, np.full(4, 100.), 4.)
        for buffer, target in ((94., 5.), (96., 4.)):
            with self.subTest(buffer=buffer):
                audit = {}
                bids, _ = make_bids(baseline, hours, quantiles, battery, costs, assumptions, solver, economics,
                                   max_terminal_error_mwh=2., recovery_start=3, quote_audit=audit,
                                   continuation=replace(future, revision_buffer_eur=buffer))
                np.testing.assert_equal(bids, 0.)
                self.assertAlmostEqual(audit["closing_target_mwh"], target)

    def test_hindsight_can_change_the_target_at_an_auction_even_with_no_executable_lots(self):
        battery = Battery(4., 4., 8., 4., 1., 1.)
        costs = TradingCosts(wear_eur_mwh_discharged=0.)
        solver = make_solver("highs")
        prices = np.full(4, 30.)
        up, down = np.zeros(4), np.full(4, -100.)
        batch = TradingBatch(pd.Timestamp("2026-05-02T08:00Z"), (), Market.IDA3)
        def profit(batches):
            model = build_benchmark(prices, up, down, batches, 2, 2., battery, costs, 0., solver,
                                    revisable_overnight_bounds=(2., 6.))
            model.objective = pyo.Objective(expr=model.net_eur, sense=pyo.maximize)
            result = solve_benchmark_model(model, solver)
            return result.feasible_eur

        self.assertAlmostEqual(profit(()), 0.)
        self.assertAlmostEqual(profit((batch,)), 260.)


if __name__ == "__main__":
    unittest.main()
