import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

import test_owner_intraday
from bess_optimizer.market import Market, afrr_capacity_times, continuous_gate
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.continuous import continuous_status, read_continuous_preview, session


class OwnerContinuousTest(unittest.TestCase):
    def fixture(self, folder):
        helper = test_owner_intraday.OwnerIntradayTest()
        _, files, _, _ = helper.fixture(folder, Market.IDA3)
        snapshot = pd.Timestamp("2026-10-25T14:00:00Z")
        timeline, latest_gate, _, _ = session(helper.day, snapshot)
        reopened = latest_gate + pd.Timedelta(minutes=21)
        receipt = snapshot - pd.Timedelta(seconds=23)
        alive = np.flatnonzero([continuous_gate(delivery) > snapshot for delivery in timeline])
        reserved, has_sell, has_buy = alive[0], alive[1], alive[-2]
        position = pd.DataFrame({"delivery_utc": timeline, "received_utc": snapshot - pd.Timedelta(seconds=10),
                                 "committed_mwh": 0., "da_clearing_eur_mwh": 35., "reserve_up_mw": 0.,
                                 "reserve_down_mw": 0., "repeat_up_fraction": 0., "repeat_down_fraction": 0.,
                                 "pending_buy_mw": 0., "pending_sell_mw": 0.})
        position.loc[reserved, ["reserve_up_mw", "repeat_up_fraction"]] = [.5, .15]
        position.loc[has_sell, "pending_sell_mw"] = .4
        position.loc[has_buy, "pending_buy_mw"] = .4
        position.to_csv(files["positions"], index=False)
        files["opening"].write_text(json.dumps({"delivery_utc": timeline[0].isoformat(),
             "received_utc": (snapshot - pd.Timedelta(seconds=8)).isoformat(), "soc_mwh": 3.}))
        quotes = [{"delivery_utc": delivery.isoformat(), "bid_eur_mwh": price, "ask_eur_mwh": price + 2.,
                   "bid_mw": 300., "ask_mw": 300.}
                  for delivery, price in zip(timeline, np.where(np.arange(len(timeline)) < 14, -43., 110.), strict=True)]
        files["book"] = folder / "book.json"
        files["book"].write_text(json.dumps({"delivery_date": helper.day.isoformat(), "trading_state": "open",
                                            "received_utc": receipt.isoformat(), "reopened_utc": reopened.isoformat(),
                                            "quotes": quotes, "recovery_premiums_eur_mwh": [15., 20.]}))
        command = ["plan-continuous", "--solver", "highs", "--as-of", snapshot.isoformat()]
        for field in ("plan", "asset-config", "opening", "positions", "book", "output"):
            command.extend((f"--{field}", str(files[field])))
        return command, files, snapshot, (reserved, has_sell, has_buy)

    def test_orders_respect_depth_expiry_awards_and_working_orders(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            command, files, snapshot, (reserved, has_sell, has_buy) = self.fixture(Path(work))
            self.assertEqual(main(command), 0)
            report = json.loads(files["output"].read_bytes())
            rows = read_continuous_preview(report)
            self.assertTrue(rows.offered_mw.lt(0.).any() and rows.offered_mw.gt(0.).any())
            self.assertGreater(report["forecast_cash"]["displayed_fill_increment_eur"], 0.)
            self.assertEqual(report["forecast_cash"]["tested_fill_combinations"], 16)
            self.assertGreaterEqual(rows.offered_mw.iat[reserved], 0.)
            self.assertGreaterEqual(rows.offered_mw.iat[has_sell], 0.)
            self.assertLessEqual(rows.offered_mw.iat[has_buy], 0.)
            self.assertTrue(rows.loc[rows.delivery_utc.map(continuous_gate).le(snapshot), "offered_mw"].eq(0.).all())
            self.assertTrue(np.allclose(rows.loc[rows.offered_mw.lt(0.), "limit_eur_mwh"],
                                        rows.loc[rows.offered_mw.lt(0.), "ask_eur_mwh"] + 2.))
            expiry = pd.Timestamp(report["expires_utc"])
            self.assertEqual(expiry, snapshot + pd.Timedelta(seconds=7))
            self.assertEqual(continuous_status(report, expiry)["status"], "snapshot_expired")
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), str(files["plan"]), "--continuous", str(files["output"])]):
                app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("Continuous review", [tab.label for tab in app.tabs])
            self.assertEqual(len(app.dataframe[1].value), len(rows))

    def test_invalid_or_late_book_leaves_previous_review_intact(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            command, files, snapshot, _ = self.fixture(Path(work))
            self.assertEqual(main(command), 0)
            saved = files["output"].read_bytes()
            book = json.loads(files["book"].read_bytes())
            receipt = book["received_utc"]
            book["received_utc"] = (snapshot - pd.Timedelta(seconds=30)).isoformat()
            files["book"].write_text(json.dumps(book))
            with self.assertRaises(SystemExit) as late:
                main(command)
            self.assertEqual(late.exception.code, 1)
            self.assertEqual(files["output"].read_bytes(), saved)
            book["received_utc"] = receipt
            book["quotes"][0]["bid_eur_mwh"] = 1000.
            files["book"].write_text(json.dumps(book))
            with self.assertRaises(SystemExit) as crossed:
                main(command)
            self.assertEqual(crossed.exception.code, 1)
            self.assertEqual(files["output"].read_bytes(), saved)

    def test_edits_to_working_orders_and_early_validity_fail_independent_review(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            command, files, _, _ = self.fixture(Path(work))
            self.assertEqual(main(command), 0)
            artifact = json.loads(files["output"].read_bytes())
            buy = next(row for row in artifact["orders"] if row["offered_mw"] < 0.)
            buy["pending_sell_mw"] = .1
            with self.assertRaisesRegex(ValueError, "independent fill outcome|does not reconcile"):
                read_continuous_preview(artifact)
        day = test_owner_intraday.OwnerIntradayTest.day
        award = pd.Timestamp(afrr_capacity_times(day)[1]).tz_convert("UTC")
        _, _, pause, _ = session(day, award - pd.Timedelta(seconds=5))
        self.assertEqual(pause, award)
