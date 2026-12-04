import unittest

import pandas as pd

from bess_optimizer.market import Market
from experiments.forward_horizon_prepare import decision_shifts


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


if __name__ == "__main__":
    unittest.main()
