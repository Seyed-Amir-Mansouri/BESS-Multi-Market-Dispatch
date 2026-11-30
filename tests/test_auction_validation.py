import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_validation import TAIL, append_archives, check_coverage, decision, validation_dates
from bess_optimizer.forecast import FUNDAMENTALS
from bess_optimizer.market import Market


class AuctionValidationTest(unittest.TestCase):
    def setUp(self):
        self.plan = {"dates": ["2026-12-01", "2027-02-28"], "earlier_evaluation_end": "2026-11-29",
                     "dry_run_dates": ["2026-11-24", "2026-11-29"], "candidate": "adaptive", "limitations": [],
                     "targets": {"min_profit_gain_fraction": .02, "min_positive_months": 2,
                                 "min_worst_day_average_change_eur": 0}}

    def test_window_waits_until_all_three_months_have_ended(self):
        with self.assertRaisesRegex(ValueError, "Wait for the delivery window"):
            validation_dates(self.plan, date(2027, 2, 28), dry_run=False)
        dates = validation_dates(self.plan, date(2027, 3, 1), dry_run=False)
        self.assertEqual(len(dates), 90)
        self.plan["dates"][0] = "2026-12-02"
        with self.assertRaisesRegex(ValueError, "three full months"):
            validation_dates(self.plan, date(2027, 3, 1), dry_run=False)
        self.assertEqual(len(validation_dates(self.plan, date(2026, 11, 30), dry_run=True)), 6)

    def test_all_three_thresholds_must_pass_and_dry_run_never_counts(self):
        dates = pd.date_range(*self.plan["dates"])
        adaptive = {"net_profit_eur": 1020, TAIL: 10, "monthly_gain_eur": {"2026-12": 11, "2027-01": -1, "2027-02": 10}}
        report = {"dates": self.plan["dates"], "days": len(dates), "markets": list(Market),
                  "submission_audit": "partial_fill_extrema", "perfect_foresight_eur": [1400, 1600],
                  "results": {"current": {"net_profit_eur": 1000, TAIL: 10}, "adaptive": adaptive}}
        self.assertEqual(decision(report, self.plan, dates, dry_run=False)["status"], "passed")
        self.assertEqual(decision(report, self.plan, dates, dry_run=True)["status"], "dry_run")
        adaptive[TAIL] = 9
        adaptive["monthly_gain_eur"] = {"2026-12": 21, "2027-01": -1, "2027-02": 0}
        result = decision(report, self.plan, dates, dry_run=False)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["checks"], {"net_profit": True, "monthly_consistency": False, "worst_days": False})
        report["days"] -= 1
        with self.assertRaisesRegex(ValueError, "full specified window"):
            decision(report, self.plan, dates, dry_run=False)

    def test_coverage_requires_settlement_but_reports_unverifiable_issue_times(self):
        delivery = date(2026, 12, 1)
        periods = Market.DAY_AHEAD.periods(delivery)
        auctions = pd.DataFrame.from_records(
            {"delivery_date": delivery, "market": market.value, "delivery_utc": stamp, "duration_minutes": 15,
             "status": "cleared", "price_eur_mwh": 100., "cleared_buy_mw": 100., "cleared_sell_mw": 90.,
             "volume_report_issued_at": None if market == Market.IDA1 else market.auction_gate(delivery).isoformat()}
            for market in Market for stamp in market.eligible_periods(delivery).values()
        )
        esios = pd.DataFrame({"delivery_utc": periods, **dict.fromkeys(FUNDAMENTALS, 50.),
                              "imbalance_up": 20., "imbalance_down": 30.})
        with tempfile.TemporaryDirectory() as folder:
            paths = {key: Path(folder) / f"{key}.csv" for key in ("auctions", "esios", "gas")}
            auctions.to_csv(paths["auctions"], index=False)
            esios.to_csv(paths["esios"], index=False)
            paths["gas"].write_text("gas_delivery_date,gas_eur_mwh\n2026-11-30,70\n", encoding="utf-8")
            dates = pd.date_range(delivery, periods=1)
            self.assertEqual(check_coverage(paths, dates)["IDA1"], ["2026-12-01"])
            esios.iloc[:-1].to_csv(paths["esios"], index=False)
            with self.assertRaisesRegex(ValueError, "incomplete ESIOS"):
                check_coverage(paths, dates)

    def test_archive_extension_preserves_history_and_rejects_repeated_utc_periods(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            existing, new = root / "existing.csv", root / "new.csv"
            existing.write_text("delivery_utc,demand_d1\n2026-11-29 22:00:00+00:00,29000\n", encoding="utf-8")
            new.write_text("delivery_utc,demand_d1\n2026-11-29 23:00:00+00:00,28000\n", encoding="utf-8")
            history, extension = {"esios": existing}, {"esios": new}
            combined = append_archives(history, extension, root / "combined")
            self.assertEqual(pd.read_csv(combined["esios"])["demand_d1"].tolist(), [29000, 28000])
            self.assertEqual(pd.read_csv(existing)["demand_d1"].tolist(), [29000])
            new.write_text("delivery_utc,demand_d1\n2026-11-29 23:00:00+01:00,28000\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                append_archives(history, extension, root / "combined")
