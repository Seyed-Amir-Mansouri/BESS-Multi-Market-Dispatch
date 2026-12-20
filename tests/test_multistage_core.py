from unittest import TestCase
from pathlib import Path

import pandas as pd
import numpy as np

from experiments import multistage_core as core


class WholeScheduleBounds(TestCase):
    def setUp(self):
        dates = pd.Index(["2025-11-01", "2025-11-02"], name="date")
        self.ref = pd.DataFrame(0., index=dates, columns=core.FIELDS)
        self.ref["da_cash"] = [5., 5.]
        self.ref["net_eur"] = [5., 5.]
        self.ref["upper_eur"] = [7., 8.]
        policies = {name: self.ref.copy() for name in core.CORE | {"C"}}
        policies["C"].loc[:, ["da_cash", "net_eur"]] = 25.  # Different feasible set.
        policies["linked"].loc[dates[0], ["capacity", "costs", "net_eur"]] = [5., -4., 6.]
        policies["refined"].loc[dates[1], ["da_cash", "capacity", "net_eur"]] = [1., 7., 8.]
        self.base = pd.concat(policies, names=["branch", "date"])

    def test_selects_complete_witness_on_each_day(self):
        bound = core.common_bound(self.base, self.ref)
        self.assertEqual(list(bound.witness), ["linked", "refined"])
        self.assertEqual(list(bound.lower_eur), [6., 8.])
        self.assertEqual(list(bound.da_cash), [5., 1.])
        self.assertEqual(list(bound.costs), [-4., 0.])

    def test_violated_upper_bound_and_mismatched_days_stop(self):
        with self.assertRaises(ValueError):
            core.common_bound(self.base, self.ref.iloc[::-1])
        self.ref["upper_eur"] = 5.
        with self.assertRaises(ValueError):
            core.common_bound(self.base, self.ref)


class ReportReconciliation(TestCase):
    def test_published_cash_and_capture(self):
        docs = Path("docs")
        series = pd.read_csv(docs/"multistage-core.csv")
        month = pd.read_csv(docs/"multistage-months.csv")
        witness = pd.read_csv(docs/"multistage-reference.csv")
        total = series[series.period == "all"].set_index("branch").sort_index()
        monthly = month.groupby("branch")[core.MONEY].sum().loc[total.index]
        np.testing.assert_allclose(monthly, total[core.MONEY], rtol=0., atol=1.e-5)
        np.testing.assert_allclose(series[core.evidence.CASH].sum(axis=1), series.net_eur, rtol=0., atol=1.e-5)
        np.testing.assert_allclose(witness[core.evidence.CASH].sum(axis=1), witness.net_eur, rtol=0., atol=1.e-5)
        self.assertTrue(total.days.eq(254).all())
        self.assertTrue(month.groupby("branch").days.sum().eq(254).all())
        self.assertTrue(total.loc[["A", "C", "restore"]].capture_min_pct.isna().all())
        for name in core.CORE:
            row = total.loc[name]
            self.assertAlmostEqual(row.capture_min_pct, 100*row.net_eur/witness.upper_eur.sum(), places=6)
            self.assertAlmostEqual(row.capture_max_pct, 100*row.net_eur/witness.net_eur.sum(), places=6)
            self.assertAlmostEqual(row.delta_eur, row.net_eur-total.loc["C"].net_eur, places=5)

    def test_no_candidate_qualified_on_design(self):
        series = pd.read_csv("docs/multistage-core.csv")
        initial = series[series.period == "design"].set_index("branch")
        for trial in ("selector", "linked", "refined"):
            self.assertLess(initial.loc[trial].delta_eur, 0)
            self.assertLess(initial.loc[trial].tail_eur, initial.loc["C"].tail_eur)
