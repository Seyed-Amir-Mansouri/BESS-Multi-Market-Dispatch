import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from experiments.balancing_control_trace import CASH, ORDERS, local_day, read_day, validate
from experiments.balancing_flexibility import probe


class TestControlTrace(unittest.TestCase):
    def setUp(self):
        day = date(2026, 3, 29)
        self.label = day.isoformat()
        fields = dict.fromkeys(CASH, 0.)
        fields.update(status="position unconfirmed", net_eur=0., opening_mwh=20., closing_mwh=20.)
        self.expected = pd.DataFrame([dict(fields, requested_mwh=0.) for _ in ORDERS], index=list(ORDERS))
        self.rows = pd.concat([pd.DataFrame(dict(
            fields, date=self.label, delivery_utc=local_day(day), export_first=order,
            delivered_up_mwh=0., delivered_down_mwh=0., deviation_mwh=0., scheduled_mwh=0.,
            da_mwh=0., ida2_filled_mwh=0., ida3_filled_mwh=0., exported_mwh=0., imported_mwh=0.,
            soc_mwh=20., wear_eur=0., award_up_mw=0., award_down_mw=0.,
        )) for order in ORDERS], ignore_index=True)

    def test_orders_stay_separate_across_spring_clock_change(self):
        self.assertEqual(len(self.rows), 184)
        validate(self.rows, self.expected)
        for trace in (self.rows.iloc[1:], self.rows.iloc[::-1], self.rows.assign(export_first=True)):
            with self.assertRaises(ValueError):
                validate(trace, self.expected)

    def test_offsetting_cash_cannot_conceal_market_errors(self):
        self.rows.loc[0, ["cash_DA", "cash_IDA2"]] = [2., -2.]
        with self.assertRaisesRegex(ValueError, "cash_DA"):
            validate(self.rows, self.expected)

    def test_interval_physics_checked_in_addition_to_totals(self):
        for field in ("opening_mwh", "closing_mwh", "soc_mwh", "da_mwh", "exported_mwh",
                      "deviation_mwh", "delivered_up_mwh", "award_down_mw", "wear_eur"):
            trace = self.rows.copy()
            trace.loc[10, field] = 21.
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate(trace, self.expected)

    def test_resume_rechecks_intervals_and_receipt(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "days"
            folder.mkdir()
            (folder / f"{self.label}.json").write_text(json.dumps({"date": self.label, "sha256": "stale"}))
            self.rows.to_csv(folder / f"{self.label}.csv", index=False)
            with self.assertRaisesRegex(ValueError, "receipt"):
                read_day(Path(tmp), self.label, self.expected)

    def test_isolated_energy_requires_future_charge_and_restoration(self):
        test = self.rows.iloc[:5].assign(duty_up=0., duty_down=0., recovery_period=[False] * 4 + [True])
        idle = probe(test).set_index(["side", "mw"])
        self.assertTrue(idle.free_power.all())
        self.assertEqual(idle.buffered.sum(), len(idle))
        empty = probe(test.assign(opening_mwh=0., closing_mwh=0.))
        self.assertFalse(empty.loc[empty.side == "up", "inventory"].any())
        self.assertTrue(empty.loc[empty.side == "down", "buffered"].all())
        # A later sale empties the battery. An earlier upward call would displace it.
        sell = test.assign(scheduled_mwh=[0., 0., 0., 4.75, 0.], opening_mwh=5., closing_mwh=0.)
        before = probe(sell, (1,)).iloc[0]
        self.assertTrue(before.free_power)
        self.assertFalse(before.can_restore)

    def test_reserve_and_program_crossings_reject_reuse_of_headroom(self):
        test = self.rows.iloc[:5].assign(duty_up=0., duty_down=0., recovery_period=[False] * 4 + [True])
        partial = test.assign(scheduled_mwh=[-.25, 0., 0., 0., 0.])
        self.assertFalse(probe(partial, (5,)).iloc[0].mode_ok)
        committed = test.assign(award_down_mw=[2., 0., 0., 0., 0.])
        self.assertFalse(probe(committed, (5,)).iloc[0].mode_ok)
        with self.assertRaisesRegex(ValueError, "closing window"):
            probe(test.assign(award_up_mw=1.))
