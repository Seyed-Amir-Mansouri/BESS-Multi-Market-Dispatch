from datetime import date
import unittest

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery
from bess_optimizer.reserve_commitment import ReserveCommitment
from experiments.recovery_cohort import independent_meter, protocol, verify_development
from experiments.recovery_single_call import ETA, LAG, LATE, screen, simulate


class IsolatedReserveTest(unittest.TestCase):
    def test_empty_close_can_use_last_discharge_only_if_recovered(self):
        plan = np.zeros(12)
        plan[-1] = ETA * 4
        up = screen(plan, 4., 0., 1)
        self.assertEqual(up["original"][0], 0)
        self.assertEqual(up["fixed_path"][0], 0)
        self.assertEqual(up["late_buffered"][0], 7)
        self.assertEqual(up["late"][0], 15)
        self.assertTrue(simulate(plan, 4., 0., 0, 1, 15, len(plan)-LATE))
        self.assertFalse(simulate(plan, 4., 0., 0, 1, 16, len(plan)-LATE))

    def test_early_repair_must_arrive_before_the_battery_empties(self):
        plan = np.zeros(18)
        plan[7] = 4 * ETA
        caps = screen(plan, 4., 0., 1)
        self.assertEqual(caps["late"][0], 0)
        self.assertGreaterEqual(caps["earlier"][0], 5)
        self.assertEqual(caps["earlier"][3], 0)
        self.assertFalse(simulate(plan, 4., 0., 3, 1, 1, 3 + LAG))

    def test_fixed_mode_and_budget_are_distinct(self):
        plan = np.zeros(16)
        plan[0] = -.25
        target = 20 + .25 * ETA
        caps = screen(plan, 20, target, 1)
        self.assertEqual(caps["power"][0], 20)
        self.assertEqual(caps["mode"][0], 1)
        self.assertEqual(caps["original"][1], 7)
        self.assertEqual(caps["fixed_path"][1], 20)
        self.assertEqual(caps["earlier_switch"][0], 20)
        down = screen(plan, 20, target, -1)
        self.assertEqual(down["original"][1], 8)

    def test_frozen_one_call_agrees_with_protected_reserve(self):
        rng = np.random.default_rng(1284)
        plan = rng.integers(-12, 13, size=17) / 4.
        target = 20 + np.sum(np.where(plan < 0., -plan * ETA, -plan / ETA))
        battery = Battery(initial_soc_mwh=20., terminal_soc_mwh=target)
        n = len(plan)
        hours = np.full(n, .25)
        duty = rng.uniform(0., .4, (n, 2))
        for side in range(2):
            sign = 1 - 2 * side
            limits = screen(plan, 20., target, sign)
            for t, limit in enumerate(limits["original"]):
                for size in (limit, limit+1):
                    held = np.zeros((2, n))
                    held[side, t] = size
                    contract = ReserveCommitment(*held, 1, 2., repeat_fractions=duty, combine_full_call=True,
                                                 mode_specific_efficiency=True)
                    ok = contract.baseline_is_feasible(plan, hours, battery, n-LATE, 2.)
                    self.assertEqual(ok, size == limit)
                for key, first in (("earlier", t + LAG), ("late", n-LATE)):
                    for size in range(1, limits["mode"][t] + 1):
                        self.assertEqual(simulate(plan, 20., target, t, sign, size, first), size <= limits[key][t])

    def test_invalid_schedule_or_endpoint(self):
        for plan in ([0.]*4, [0.]*10 + [6.], [0.]*10 + [float("nan")], [0.]*10 + [-1.]):
            with self.assertRaises(ValueError):
                screen(plan, 20., 20., -1)


class RecoveryRegistrationTest(unittest.TestCase):
    def test_chronological_separation(self):
        rules = protocol()
        development = rules["development"]
        first, last = map(date.fromisoformat, rules["prospective"]["dates"])
        self.assertEqual((last-first).days + 1, 91)
        self.assertGreater(first, date.fromisoformat(rules["protected_earlier_studies"][1]))
        self.assertLess(development["dates"][-1], rules["protected_earlier_studies"][0])
        for labels in (["2027-03-01"], ["2027-12-01"], ["2026-03-01"]*254, ["2025-11-01"]):
            with self.assertRaises(ValueError):
                verify_development(labels, development)

    def test_signed_energy_and_costs(self):
        row = dict(date="2026-02-01", opening_mwh=20., imported_mwh=1., exported_mwh=0.,
                   soc_mwh=20.+ETA, da_mwh=-.75, ida2_filled_mwh=0., ida3_filled_mwh=0.,
                   delivered_up_mwh=0., delivered_down_mwh=.25, deviation_mwh=0.,
                   scheduled_mwh=-.75, imbalance_up=30., imbalance_down=90., price_eur_mwh=10.,
                   award_up_mw=0., award_down_mw=1., rate_up=50., rate_down=20., recovery_period=False,
                   cash_Imbalance=0., cash_DA=-7.5, **{"cash_aFRR energy": -5., "cash_Battery costs": -.75*.0407})
        independent_meter(pd.DataFrame([row]))
        for field in ("cash_aFRR energy", "cash_Battery costs", "soc_mwh", "cash_Imbalance"):
            with self.assertRaises(ValueError):
                independent_meter(pd.DataFrame([{**row, field: row[field]+1}]))


if __name__ == "__main__":
    unittest.main()
