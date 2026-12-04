import unittest
from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market
from experiments.forecast_coordination_study import charge_matched_dispatch


class ForecastCoordinationTest(unittest.TestCase):
    def test_recent_dispatch_keeps_two_day_target_and_excludes_realized_prices(self):
        delivery = date(2026, 8, 1)
        periods = list(Market.DAY_AHEAD.periods(delivery))
        fixed = pd.DataFrame({"delivery_utc": periods, "decision_utc": Market.DAY_AHEAD.auction_gate(delivery),
                              "duration_minutes": 15, "price_eur_mwh": 70., "q10": 20., "q50": 50., "q90": 80.})
        median = np.repeat([10., 150.], len(periods) // 2)
        recent = fixed.assign(q10=median - 10., q50=median, q90=median + 10.)
        battery = Battery(import_mw=4., export_mw=3., usable_mwh=8., initial_soc_mwh=3., terminal_soc_mwh=6.)
        study = SimpleNamespace(costs=TradingCosts(), auction=AuctionAssumptions(), solver=make_solver("highs"))

        result = charge_matched_dispatch(fixed, recent, study, battery)
        changed = charge_matched_dispatch(fixed.assign(price_eur_mwh=-70.), recent.assign(price_eur_mwh=-70.), study, battery)
        self.assertAlmostEqual(result.soc_mwh.iat[-1], 6.)
        self.assertEqual(result.opening_soc_mwh.iat[0], 3.)
        self.assertGreater(result.exported_mwh.sum(), 0.)
        np.testing.assert_array_equal(result.imported_mwh, changed.imported_mwh)
        np.testing.assert_array_equal(result.exported_mwh, changed.exported_mwh)
        self.assertNotAlmostEqual(result.net_eur.sum(), changed.net_eur.sum())
        with self.assertRaisesRegex(ValueError, "same gate"):
            charge_matched_dispatch(fixed, recent.assign(decision_utc=pd.NaT), study, battery)


if __name__ == "__main__":
    unittest.main()
