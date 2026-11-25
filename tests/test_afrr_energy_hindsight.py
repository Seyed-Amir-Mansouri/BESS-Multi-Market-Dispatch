import unittest
from itertools import product

import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, effective_price_profile
from bess_optimizer.afrr_energy_hindsight import AFRR_CASH_TERMS, price_hindsight
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.reserve_activation import activation_ledger


class AFRREnergyHindsightTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = make_solver("highs")

    def test_binary_prices_match_exhaustive_metering_for_both_orders(self):
        battery = Battery(4, 4, 3, initial_soc_mwh=1.5, terminal_soc_mwh=1.8, charge_efficiency=.8, discharge_efficiency=.9)
        costs = TradingCosts(import_eur_mwh=2, export_tax_eur_mwh=3, wear_eur_mwh_discharged=4,
                             high_power_wear_mw=1, high_power_wear_eur_mwh=10)
        rows = pd.DataFrame({"delivery_utc": pd.date_range("2026-08-01", periods=6, freq="15min", tz="UTC"),
                             "scheduled_mwh": [.25, -.4, .2, -.3, .1, .0], "imbalance_up": [10, 20, 30, 50, -20, 85],
                             "imbalance_down": [90, 80, 70, 40, 85, -20]})
        awards = np.array([[2., 3.], [1., 2.], [2., 2.], [0., 0.], [0., 0.], [0., 0.]])
        fractions = np.array([[.4, .4], [.6, .3], [.4, .5], [0., 0.], [0., 0.], [0., 0.]])
        rates = np.array([[120., -6.], [49., -110.], [13., 130.], [0., 0.], [0., 0.], [0., 0.]])
        limits = EnergyPriceLimits(-100., 100.)
        active = awards > 0
        for export_first in (True, False):
            expected = []
            for ticks in product([-100., 100.], repeat=int(active.sum())):
                quotes = np.full(awards.shape, np.nan)
                quotes[active] = ticks
                profile = effective_price_profile((fractions, rates), quotes)
                summary, ledger = activation_ledger(rows, awards, profile, battery, costs, 3, export_first=export_first)
                if summary["fully_delivered"]:
                    expected.append(float(ledger[list(AFRR_CASH_TERMS)].sum().to_numpy() @ [1, 1, -1, -1, -1]))
            result, quotes = price_hindsight(rows, awards, (fractions, rates), battery, costs, 3, limits,
                                              self.solver, export_first=export_first)
            self.assertAlmostEqual(result.feasible_eur, max(expected))
            self.assertAlmostEqual(result.upper_eur, max(expected))
            accepted, _ = effective_price_profile((fractions, rates), quotes)
            self.assertEqual(accepted[0, 0], .4)
            self.assertEqual(accepted[1, 1], .3)
            self.assertEqual(accepted[2, 1], 0.)
            self.assertTrue(np.isnan(quotes[~active]).all())
