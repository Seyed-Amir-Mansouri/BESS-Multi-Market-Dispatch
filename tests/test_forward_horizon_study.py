import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Dispatch, TradingCosts
from bess_optimizer.market import Market
from experiments.forward_cash_screen_prepare import screen
from experiments.forward_cash_screen_replay import matching_donor
from experiments.forward_horizon_prepare import decision_shifts
from experiments.forward_horizon_selection import choose


class ForwardHorizonTest(unittest.TestCase):
    def test_recent_correction_excludes_current_future_and_gate_time_publications(self):
        days = pd.date_range("2026-03-17", "2026-03-30")
        gates = pd.Series([Market.DAY_AHEAD.auction_gate(day.date()) for day in days])
        gate = gates.iat[-2]
        planning = pd.DataFrame({"date": days, "price_eur_mwh": 70., "forward_frozen": 60., "q50": 50.,
                                 "known_at": gates + pd.Timedelta(hours=2)})
        planning.loc[planning.date.eq(days[-3]), ["known_at", "price_eur_mwh"]] = [gate, 1000.]
        planning.loc[planning.date.ge(days[-2]), "price_eur_mwh"] = 2000.

        shifts = decision_shifts(planning).set_index("date")
        self.assertEqual(shifts.loc[days[4], "forward_recent_shift"], 0.)
        self.assertEqual(shifts.loc[days[-2], "recent_days"], 11)
        self.assertAlmostEqual(shifts.loc[days[-2], "forward_recent_shift"], 8.5)
        self.assertAlmostEqual(shifts.loc[days[-2], "forward_aligned_shift"], -10.)
        self.assertLess(shifts.loc[days[-2], "latest_publication_utc"], gate)
        earlier = decision_shifts(planning.loc[planning.date.le(days[-2])]).set_index("date")
        pd.testing.assert_series_equal(shifts.loc[days[-2]], earlier.loc[days[-2]])

    def test_selection_checks_both_activation_orders_and_downside(self):
        annual = pd.DataFrame([("forward_aligned", "auctions", False, 120., 8.),
                               ("forward_recent", "auctions", False, 90., 4.)],
                              columns=["variant", "mode", "export_first", "gain_eur", "worst_decile_gain_eur"])
        combined = pd.DataFrame([("forward_aligned", "all_markets", False, 70., 2.),
                                 ("forward_aligned", "all_markets", True, 50., 3.),
                                 ("forward_recent", "all_markets", False, 90., 5.),
                                 ("forward_recent", "all_markets", True, 90., -5.)], columns=annual.columns)
        label, rows = choose(annual, combined)
        self.assertEqual(label, "forward_aligned")
        self.assertEqual(len(rows), 3)
        with self.assertRaisesRegex(ValueError, "Every challenger failed"):
            choose(annual, combined.drop(index=1))

    def test_cash_screen_uses_only_first_day_scenario_cash(self):
        aligned = Dispatch(np.zeros(2), np.array([1., 8.]), np.array([5., 0.]), "test")
        frozen = Dispatch(np.zeros(2), np.zeros(2), np.array([6., 6.]), "test")
        costs, hours = TradingCosts(wear_eur_mwh_discharged=0.), np.array([.25])
        scenarios = np.array([[-600.], [50.], [100.], [120.]])
        chosen, tail, stopped = screen(aligned, frozen, scenarios, hours, costs, budget=500.)
        self.assertTrue(stopped)
        self.assertEqual(tail, -600.)
        np.testing.assert_array_equal(chosen.exported_mwh, [0.])
        chosen, tail, stopped = screen(aligned, frozen, scenarios + 100., hours, costs, budget=500.)
        self.assertFalse(stopped)
        self.assertEqual(tail, -500.)
        np.testing.assert_array_equal(chosen.exported_mwh, [1.])

    def test_only_exact_delivery_schedules_can_reuse_market_cash(self):
        day = pd.Timestamp("2026-07-01")
        schedule = pd.DataFrame({"imported_mwh": [0., 4.], "exported_mwh": [3., 0.],
                                 "opening_soc_mwh": [5., 5.], "target_soc_mwh": [6., 6.]})
        donors = {"forward_aligned": {day: schedule}}
        self.assertEqual(matching_donor(schedule.copy(), day, donors), "forward_aligned")
        self.assertIsNone(matching_donor(schedule.assign(opening_soc_mwh=5.00000001), day, donors))


if __name__ == "__main__":
    unittest.main()
