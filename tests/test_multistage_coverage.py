from datetime import date, timedelta
import json
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_archive as evidence
from experiments import multistage_coverage as coverage
from experiments import recovery_cohort


class CalendarTests(TestCase):
    def setUp(self):
        self.rules = json.loads(evidence.PROTOCOL.read_bytes())
        self.prior = recovery_cohort.protocol()
        self.rows = pd.read_csv(evidence.DOCS / self.rules["date_manifest"])

    def checked(self):
        return evidence.calendar(self.rules, self.prior, self.rows)

    def test_calendar_precedes_all_protected_delivery_dates(self):
        self.assertEqual(len(self.checked()), 254)
        self.rules["prospective"]["dates"][0] = "2028-02-29"
        with self.assertRaises(ValueError):
            self.checked()

    def test_inventory_distinguishes_signed_and_control_programs(self):
        frame = pd.read_csv(evidence.DOCS / "multistage-coverage.csv")
        self.assertEqual(frame.date.tolist(), list(self.checked()))
        confirmed = frame[frame.capacity_position_confirmed]
        self.assertEqual(len(confirmed), 206)
        self.assertEqual(confirmed.up_one_mw_slots.eq(0).sum(), 119)
        self.assertEqual(confirmed.c_up_one_mw_slots.eq(0).sum(), 110)
        self.assertEqual(confirmed.c_up_one_mw_slots.sum(), 3423)
        for prefix in ("", "c_"):
            for side in ("up", "down"):
                base = prefix + side
                self.assertTrue(frame[base+"_one_mw_slots"].le(frame[base+"_power_slots"]).all())
        self.assertTrue(frame.loc[frame.september_event_check, "paired_event_archives"].all())

    def test_no_date_substitution_or_segment_changes(self):
        self.rows.loc[0, "period"] = "rolling"
        with self.assertRaises(ValueError):
            self.checked()
        self.rows.loc[0, "period"] = "design"
        self.rows.loc[253, "date"] = "2028-03-01"
        with self.assertRaises(ValueError):
            self.checked()
        with self.assertRaises(ValueError):
            evidence.tape(Path("."), {"design": {"outputs": {}}}, "design", "2028-03-01")

    def test_receipt_paths_reject_escapes(self):
        for value in ("../runs", "runs/../secret", "C:/private/data.csv"):
            with self.assertRaises(ValueError):
                evidence.local_path(Path("."), value)

    def test_paired_daily_cash(self):
        rows = pd.DataFrame([{**dict.fromkeys(evidence.CASH, 0.), "date": "2026-01-01",
                              "da_cash": 45., "costs": -5., "net_eur": 40.}])
        evidence.check_daily(rows, ["2026-01-01"])
        with self.assertRaises(ValueError):
            evidence.check_daily(pd.concat([rows, rows]), ["2026-01-01"])
        rows.loc[0, "net_eur"] = 40.03
        with self.assertRaises(ValueError):
            evidence.check_daily(rows, ["2026-01-01"])


class TimingTests(TestCase):
    day = date(2026, 9, 1)

    def setUp(self):
        self.gate = Market.IDA1.auction_gate(self.day)
        self.capacity = afrr_capacity_times(self.day)[0]
        self.frame = pd.DataFrame(dict(delivery_utc=Market.IDA1.periods(self.day),
                                       duration_minutes=15, price_eur_mwh=0.,
                                       cleared_buy_mw=1., cleared_sell_mw=1., status="cleared",
                                       volume_report_issued_at=self.capacity-timedelta(minutes=1)))

    def test_both_confirmations_are_strict_and_separate(self):
        result = coverage.ida1(self.day, self.frame, self.gate)
        self.assertFalse(result["da_before_ida1"])
        self.assertTrue(result["ida1_report_before_capacity"])
        self.frame.loc[1, "volume_report_issued_at"] = self.capacity
        result = coverage.ida1(self.day, self.frame, self.gate-timedelta(minutes=1))
        self.assertTrue(result["da_before_ida1"])
        self.assertFalse(result["ida1_report_before_capacity"])
        self.assertFalse(coverage.before("NaT", self.gate))
        with self.assertRaises(ValueError):
            coverage.before("2026-08-31 13:15", self.gate)

    def test_bad_grid_rejected_and_early_report_withheld(self):
        with self.assertRaises(ValueError):
            coverage.ida1(self.day, self.frame.iloc[1:], self.gate)
        for stamp in (self.gate, self.gate-timedelta(minutes=1), "2026-08-31 15:10"):
            self.frame["volume_report_issued_at"] = stamp
            result = coverage.ida1(self.day, self.frame, self.gate)
            self.assertTrue(result["ida1_unusable_clock"])
            self.assertFalse(result["ida1_report_before_capacity"])

    def test_cancelled_is_not_a_zero_price_trade(self):
        self.frame["status"] = "cancelled"
        result = coverage.ida1(self.day, self.frame, self.gate)
        self.assertEqual(result["ida1_cleared_quarters"], 0)
        self.assertFalse(result["ida1_report_before_capacity"])

    def test_both_sessions_required_for_each_source(self):
        dates = {self.day, self.day-timedelta(days=1)}
        self.assertTrue(coverage.paired(self.day, dict(orders=dates, trades=dates)))
        self.assertFalse(coverage.paired(self.day, dict(orders={self.day}, trades=dates)))

    def test_spare_power_is_not_deliverable_energy(self):
        result = coverage.independent_room(dict(signed=np.zeros(96), endpoints=(0., 0.)))
        self.assertEqual(result["up_power_slots"], 91)
        self.assertEqual(result["up_one_mw_slots"], 0)
        self.assertEqual(result["down_one_mw_slots"], 91)
        flat = coverage.independent_room(dict(signed=np.zeros(96), endpoints=(20., 20.)))
        self.assertEqual(flat["up_one_mw_slots"], 91)
        self.assertEqual(flat["down_one_mw_slots"], 91)
