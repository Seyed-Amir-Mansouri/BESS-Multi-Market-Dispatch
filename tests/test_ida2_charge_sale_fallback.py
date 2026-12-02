import unittest

import pandas as pd

from experiments.ida2_charge_sale_fallback import CONTROL, FALLBACK, LIKELY, POLICY, combine


class IDA2ChargeSaleFallbackTests(unittest.TestCase):
    def setUp(self):
        self.dates = ["2026-03-01", "2026-03-02"]
        fixed = self.rows(CONTROL, [100., 100.])
        self.primary = pd.concat([fixed, self.rows(LIKELY, [90., 100.])])
        self.secondary = pd.concat([fixed, self.rows(FALLBACK, [120., 110.])])
        self.decisions = pd.DataFrame({"date": self.dates, "changed_quarters": [1, 0]})

    def rows(self, policy, cash):
        return pd.DataFrame({"date": self.dates, "policy": policy, "net_eur": cash, "net_with_inventory_eur": cash,
                             "opening_soc_mwh": 20., "closing_soc_mwh": 20.})

    def test_selects_at_the_gate_even_when_the_unselected_result_earned_more(self):
        daily, selected = combine(self.primary, self.secondary, self.decisions)
        self.assertEqual(selected.tolist(), [LIKELY, FALLBACK])
        self.assertEqual(daily.loc[daily["policy"].eq(POLICY), "net_eur"].tolist(), [90., 110.])

    def test_rejects_a_fallback_with_a_different_charge_handoff(self):
        self.secondary.loc[self.secondary["policy"].eq(FALLBACK), "closing_soc_mwh"] = 19.
        with self.assertRaises(AssertionError):
            combine(self.primary, self.secondary, self.decisions)


if __name__ == "__main__":
    unittest.main()
