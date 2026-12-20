from unittest import TestCase

import numpy as np
import pandas as pd

from experiments import recovery_reference_market as market
from experiments import recovery_reference_model as model
from experiments import recovery_reference_study as study
from tests.test_recovery_coord import example


def sample():
    tape = example()
    tape["da_median"] = tape["da_paths"][0]
    tape["pre_capacity"] = tape["cap_forecast"][:, :, 4]
    return tape


class Menus(TestCase):
    def test_book_reclears_all_sizes_including_tied_and_displaced_prices(self):
        tape = sample()
        tape["quotes"] = np.tile([2., 4., 7.], 192)
        tape["offered"] = np.tile([60., 10., 50.], 192)
        tape["boundaries"] = np.arange(193)*3
        tape["procurement"][:, 1] = 62.
        quote, fill, paid = market.capacity_menu(tape)
        bids = np.zeros((96, 2), dtype=int)
        for k in range(21):
            bids[:91] = k
            accepted, cash = market.replay.auction(tape, bids, quote)
            np.testing.assert_array_equal(accepted[:91], fill[:, :, k])
            np.testing.assert_allclose(cash[:91], paid[:, :, k])
        self.assertEqual(paid[0, 0, 10], 40.)
        self.assertEqual(paid[0, 0, 9], 63.)

    def test_marketable_quotes_either_side_partial_fills_and_volume(self):
        tape = sample()
        tape["ida2_price"][:3] = [100., 95., 105.]
        tape["ida2_depth"][0, 1] = 129.
        aware = market.clocks(tape)[2]
        menu = market.ida_menu(tape, market.Market.IDA2, aware)
        self.assertEqual(menu[0, 0].lots, 25)
        self.assertEqual(menu[0, 1].lots, 12)
        self.assertEqual(menu[1, 0].ratio, 2)
        self.assertEqual(menu[2, 1].ratio, 2)
        self.assertEqual(menu[1, 0].lots, 20)
        self.assertNotIn((91, 0), menu)
        x = np.zeros(96)
        x[:3] = [-12, 20, -20]
        bid, _, actual, cash, _ = market.execute_ida(
            tape, market.Market.IDA2, tape["signed"], np.zeros((96, 2)), x, aware)
        np.testing.assert_allclose(bid[:3], [-1.2, 4., -4.])
        np.testing.assert_allclose(actual*40., x)
        self.assertAlmostEqual(cash.sum(), -.3*100.+.5*95.-.5*105.-.13)
        x[0] = -13
        with self.assertRaisesRegex(ValueError, "oversized"):
            market.execute_ida(tape, market.Market.IDA2, tape["signed"], np.zeros((96, 2)), x, aware)

    def test_late_auction_blocks_later_decisions(self):
        tape = sample()
        tape["ida2_known"] = "NaT"
        zero = np.zeros((96, 2), dtype=int)
        lots = zero.T.copy()
        lots[0, 1] = lots[1, 52] = 1
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            market.witness(tape, tape["signed"], zero, lots, 500.)
        lots[1] = 0
        _, led = market.witness(tape, tape["signed"], zero, lots, 500.)
        self.assertFalse(led["manual_bid"].any())
        tape["da_known"] = "NaT"
        tape["status"] = "position unconfirmed"
        self.assertFalse(market.manual_caps(tape).any())
        self.assertFalse(market.capacity_menu(tape)[1].any())
        self.assertFalse(market.ida_menu(tape, market.Market.IDA2, pd.NaT))

    def test_pending_orders_cannot_net_opposing_partial_fills_or_cross_modes(self):
        tape = sample()
        tape["ida2_price"][:] = 100.
        x = np.zeros(96)
        x[0], x[1] = 20, -20
        tape["endpoints"][:] = .1
        aware = market.clocks(tape)[2]
        with self.assertRaisesRegex(ValueError, "offsetting"):
            market.execute_ida(tape, market.Market.IDA2, tape["signed"], np.zeros((96, 2)), x, aware)
        tape["endpoints"][:] = 20.
        pos = np.zeros(96)
        pos[0] = -.25
        with self.assertRaisesRegex(ValueError, "mode"):
            market.execute_ida(tape, market.Market.IDA2, pos, np.zeros((96, 2)), x, aware)

    def test_distinct_limits_on_identical_scenario_cash(self):
        tape = sample()
        tape["da_paths"][:, 0] = 200.
        position = np.zeros(96)
        position[:2] = [-1., .95**2]
        zeros = np.zeros((96, 2), dtype=int)
        market.witness(tape, position, zeros, zeros.T, 500.)
        with self.assertRaisesRegex(ValueError, "cash budget"):
            market.witness(tape, position, zeros, zeros.T, 100.)

    def test_charge_call_and_metered_network_repair_do_not_double_count(self):
        tape = sample()
        bids = np.zeros((96, 2), dtype=int)
        bids[40, 0] = 10
        row, led = market.witness(tape, tape["signed"], bids, np.zeros((2, 96)), 500., with_manual=False)
        self.assertEqual(row.capacity, 70.)
        self.assertEqual(row.activated_mwh, .75)
        self.assertAlmostEqual(row.recovery_mwh, .75/.95**2)
        self.assertAlmostEqual(row.net_eur, 70.+75.-3.75-45.*.75/.95**2)
        self.assertAlmostEqual(led["soc"][-1], 20.)
        self.assertAlmostEqual(study.amounts(row, led)["cap_up_mw_quarters"], 10.)

    def test_invalid_budget_before_solver(self):
        with self.assertRaises(ValueError):
            model.solve(None, sample(), 1.e8, 2.)


    def test_nesting_and_missing_pairs_are_checked_per_date(self):
        from experiments.recovery_reference_report import check_bounds, summarize
        frame = pd.DataFrame(dict(date=["2025-11-01"]*2, policy_eur=[50., 52.],
                                  net_eur=[90., 80.], upper_eur=[100., 100.], raw_upper_eur=[100., 120.],
                                  tail_eur=[-300., -100.], branch=list(study.BUDGET)))
        check_bounds(frame)
        for column, altered in (("net_eur", 95.), ("upper_eur", 101.), ("tail_eur", -100.5),
                                ("policy_eur", 81.), ("date", "2025-11-02")):
            changed = frame.copy()
            changed.loc[1, column] = altered
            with self.assertRaises((ValueError, AssertionError)):
                check_bounds(changed)
        for field in [*study.results.FIELDS, *study.results.PHYSICAL, "solver_seconds",
                      "elapsed", "handoff_error_mwh"]:
            frame[field] = 0.
        stats = summarize(frame.iloc[:1])
        self.assertEqual(stats["min_gap_eur"], 40.)
        self.assertEqual(stats["max_gap_eur"], 50.)
        self.assertEqual(stats["min_capture_pct"], 50.)
        self.assertAlmostEqual(stats["max_capture_pct"], 5000./90.)

    def test_hindsight_on_two_price_levels_has_known_optimum(self):
        # One free charge at the beginning, followed by EUR 100/MWh.
        # All other gates closed. Every additional cycle would destroy value.
        import gurobipy as gp
        tape = sample()
        tape.update(status="position unconfirmed", da_known="NaT")
        tape["da_price"][:] = 100.
        tape["da_price"][0] = 0.
        tape["da_paths"][:] = tape["da_price"]
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.start()
            for risk in study.BUDGET.values():
                info, inputs = model.solve(env, tape, risk, 5.)
                self.assertIsNotNone(inputs)
                row, _ = market.witness(tape, *inputs, risk)
                optimum = 5.*.95**2*95.-.0407*5.
                self.assertAlmostEqual(row.net_eur, optimum, places=4)
                self.assertGreaterEqual(info["upper_eur"]+1e-6, optimum)
                self.assertLessEqual(info["upper_eur"], optimum*1.004)
