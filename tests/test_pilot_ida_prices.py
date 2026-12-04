import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from bess_optimizer.market import Market
from experiments.pilot_ida_prices import DAY, FIELDS, checked_imbalance, checked_reports, forecast_history, issue


DA = Market.DAY_AHEAD


class PilotIdaPricesTest(unittest.TestCase):
    day = date(2026, 10, 25)
    market = Market.IDA3
    gate = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC")
    snapshot = gate - pd.Timedelta(minutes=2)

    def test_selects_observed_revision_and_never_opens_own_auction(self):
        receive = self.snapshot - pd.Timedelta(seconds=30)
        with TemporaryDirectory() as work:
            root = Path(work)
            for label in (DA, Market.IDA2, self.market):
                folder = root / str(self.day) / label.value
                folder.mkdir(parents=True)
                for version in ("first", "late"):
                    (folder / f"{version}.zip").touch()
            opened = []

            def read(path, day, market, _now):
                opened.append((market, path.stem))
                arrived = receive if path.stem == "first" else self.snapshot
                rows = [{"market": market.value, "delivery_utc": list(market.periods(day))[0],
                         "status": "cleared", "price_eur_mwh": 31 if path.stem == "first" else 85,
                         "volume_report_issued_at": (receive - pd.Timedelta(days=1)).isoformat(),
                         "cleared_buy_mw": 120., "cleared_sell_mw": 100.}]
                return rows, {"available_utc": arrived.isoformat()}

            with patch("experiments.pilot_ida_prices.verify_capture", side_effect=read):
                rows, evidence = checked_reports(root, self.day, self.market, self.snapshot, self.gate)
            self.assertEqual(opened, [(DA, "first"), (DA, "late"), (Market.IDA2, "first"), (Market.IDA2, "late")])
            self.assertEqual(len(evidence), 2)
            self.assertTrue(rows["price_eur_mwh"].eq(31.).all())
            self.assertTrue(rows["volume_report_issued_at"].eq(receive.isoformat()).all())

    def test_current_day_inputs_require_observed_receipts(self):
        day = self.day
        earliest = self.snapshot - pd.Timedelta(hours=2)
        rows = pd.DataFrame([{"market": market.value, "delivery_utc": market.periods(day)[0], "status": "cleared",
                              "price_eur_mwh": 15., "volume_report_issued_at": earliest.isoformat(),
                              "cleared_buy_mw": 20., "cleared_sell_mw": 18.}
                             for market in (DA, Market.IDA1, self.market)], columns=FIELDS)
        windows = forecast_history(rows, None, day, self.market, self.snapshot, rehearsal=False)
        self.assertTrue(windows.empty)
        observed = rows.loc[rows["market"].eq(DA)]
        windows = forecast_history(rows, observed, day, self.market, self.snapshot, rehearsal=False)
        self.assertEqual(windows["market"].tolist(), [DA.value])
        history = forecast_history(rows, None, day, self.market, self.snapshot, rehearsal=True)
        self.assertEqual(history["market"].tolist(), [DA.value, Market.IDA1.value])

    def test_imbalance_receipts_exclude_at_snapshot_revisions_and_reject_pre_delivery_prices(self):
        delivery = pd.Timestamp(DA.periods(self.day - 5 * DAY)[0])
        historical = pd.DataFrame({"delivery_utc": [delivery], "imbalance_up": [19.], "imbalance_down": [22.]})
        observed = pd.DataFrame({"delivery_utc": [delivery, delivery],
                                 "received_utc": [self.snapshot - pd.Timedelta(seconds=1), self.snapshot],
                                 "imbalance_up": [21., 99.], "imbalance_down": [18., 99.]})
        self.assertEqual(checked_imbalance(historical, observed, self.snapshot).iloc[0].tolist(), [21., 18.])
        observed.loc[0, "received_utc"] = delivery
        with self.assertRaisesRegex(ValueError, "received after delivery"):
            checked_imbalance(historical, observed, self.snapshot)
        observed.loc[0, "received_utc"] = self.snapshot - pd.Timedelta(seconds=1)
        observed.loc[0, "imbalance_up"] = float("inf")
        with self.assertRaisesRegex(ValueError, "directions must be finite"):
            checked_imbalance(historical, observed, self.snapshot)

    def test_closed_and_early_forecast_requests_read_no_evidence(self):
        args = SimpleNamespace(date=self.day, market=self.market, command="issue", output=Path("unused"))
        with patch("experiments.pilot_ida_prices.frozen_inputs") as load:
            for time in (self.gate, self.snapshot - pd.Timedelta(days=2)):
                with self.assertRaisesRegex(ValueError, "before its own gate closes"):
                    issue(args, clock=lambda: time)
            load.assert_not_called()
