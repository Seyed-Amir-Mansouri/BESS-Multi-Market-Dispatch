import unittest

import pandas as pd

from bess_optimizer.market import Market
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


if __name__ == "__main__":
    unittest.main()
