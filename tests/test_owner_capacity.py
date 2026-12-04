import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import timedelta
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
from streamlit.testing.v1 import AppTest

import test_owner_intraday
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.capacity import activation_profile, capacity_status, read_capacity_preview


class OwnerCapacityTest(unittest.TestCase):
    def fixture(self, folder):
        helper = test_owner_intraday.OwnerIntradayTest()
        _, files, _, _ = helper.fixture(folder, Market.IDA1)
        day = helper.day
        gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
        snapshot = gate - pd.Timedelta(minutes=12)
        receipt = snapshot - pd.Timedelta(minutes=2)
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        ledger = pd.DataFrame({"delivery_utc": timeline, "received_utc": receipt, "committed_mwh": 0.,
                               "da_clearing_eur_mwh": 35., "reserve_up_mw": 0., "reserve_down_mw": 0.,
                               "repeat_up_fraction": 0., "repeat_down_fraction": 0., "pending_buy_mw": 0., "pending_sell_mw": 0.})
        ledger.loc[0, "pending_buy_mw"] = .5
        ledger.loc[1, "pending_sell_mw"] = .5
        ledger.to_csv(files["positions"], index=False)
        files["opening"].write_text(json.dumps({"delivery_utc": timeline[0].isoformat(), "received_utc": receipt.isoformat(), "soc_mwh": 3.}))
        files["qualification"] = folder / "qualification.json"
        files["qualification"].write_text(json.dumps({"asset_sha256": sha256(files["asset-config"].read_bytes()).hexdigest(),
            "valid_from": "2026-01-01", "valid_through": "2026-11-30", "received_utc": "2026-01-01T10:00:00Z",
            "max_up_mw": 2., "max_down_mw": 3., "full_call_quarters": 1, "recovery_quarters": 5, "terminal_margin_mwh": 2.}))
        files["model-lock"] = folder / "capacity-gate-evidence-lock.json"
        model = "c" * 64
        files["model-lock"].write_text(json.dumps({"kind": "capacity_gate_evidence_lock", "window": ["2026-10-01","2026-10-31"],
            "first_gate_utc": "2026-09-30T10:00:00Z", "locked_at_utc": "2026-09-29T10:00:00Z", "model_sha256": model}))
        quotes = pd.DataFrame({"date": day.isoformat(), "delivery_utc": timeline, "received_utc": receipt})
        for side, fields in enumerate(CAPACITY_QUANTILE_FIELDS):
            for quartile, field in enumerate(fields):
                quotes[field] = 15. + side * 4. + quartile
        quote_bytes = quotes.to_csv(index=False).encode()
        upstream = {"auctions": b"fixture", "fundamentals": b"fixture", "market": b"fixture"}
        receipt_body = {"kind": "pre_gate_capacity_forecast", "schema_version": 1, "date": day.isoformat(),
                        "snapshot_utc": (receipt - pd.Timedelta(minutes=1)).isoformat(), "received_utc": receipt.isoformat(),
                        "gate_utc": gate.isoformat(), "model_sha256": model, "quotes_sha256": sha256(quote_bytes).hexdigest(),
                        "inputs": {name: sha256(value).hexdigest() for name, value in upstream.items()}}
        files["forecast-archive"] = folder / "capacity-forecast.zip"
        with ZipFile(files["forecast-archive"], "w", compression=ZIP_DEFLATED) as book:
            book.writestr("receipt.json", json.dumps(receipt_body))
            book.writestr("quotes.csv", quote_bytes)
            for name, value in upstream.items():
                book.writestr(f"sources/{name}.csv", value)
        earlier = pd.DatetimeIndex([stamp for offset in range(3, 11) for stamp in Market.DAY_AHEAD.periods(day - timedelta(days=offset))])
        history = pd.DataFrame({"delivery_utc": earlier, "received_utc": earlier + pd.Timedelta(hours=24),
                                "afrr_reserve_up_mw": 4., "afrr_reserve_down_mw": 4.,
                                "afrr_activation_up_mwh": .04, "afrr_activation_down_mwh": .03})
        late = history.assign(received_utc=snapshot, afrr_activation_up_mwh=.5)
        files["activation-history"] = folder / "activation.csv"
        pd.concat([late, history]).to_csv(files["activation-history"], index=False)
        command = ["plan-capacity", "--solver", "highs", "--as-of", snapshot.isoformat()]
        for name in ("plan", "asset-config", "opening", "positions", "qualification", "model-lock", "forecast-archive",
                     "activation-history", "output"):
            command.extend((f"--{name}", str(files[name])))
        return command, files, timeline, snapshot

    def test_capacity_offers_respect_working_fills_and_render_dashboard(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            command, files, timeline, snapshot = self.fixture(Path(work))
            self.assertEqual(len(timeline), 100)
            self.assertEqual(main(command), 0)
            report = json.loads(files["output"].read_bytes())
            rows = read_capacity_preview(report)
            self.assertEqual(len(rows), 100)
            self.assertGreater(rows.offer_up_mw.sum(), 0.)
            self.assertGreater(rows.offer_down_mw.sum(), 0.)
            self.assertGreater(report["modeled_capacity_receipts_eur"], 0.)
            self.assertEqual(rows.offer_up_mw.iat[0], 0.)
            self.assertEqual(rows.offer_down_mw.iat[1], 0.)
            self.assertTrue(rows[["offer_up_mw", "offer_down_mw"]].tail(5).eq(0.).all().all())
            self.assertTrue(rows.history_repeat_up.eq(.04).all())
            self.assertEqual(capacity_status(report, snapshot)["status"], "historical_snapshot")
            self.assertEqual(capacity_status(report, pd.Timestamp(report["expires_utc"]))["status"], "capacity_preview_expired")
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), str(files["plan"]), "--capacity", str(files["output"])]):
                app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("aFRR capacity review", [tab.label for tab in app.tabs])
            self.assertEqual(len(app.dataframe[1].value), 100)

    def test_model_lock_mismatch_preserves_existing_preview_file(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            command, files, _, _ = self.fixture(Path(work))
            files["output"].write_bytes(b"previous")
            lock = json.loads(files["model-lock"].read_bytes())
            lock["model_sha256"] = "f" * 64
            files["model-lock"].write_text(json.dumps(lock))
            with self.assertRaises(SystemExit) as mismatch:
                main(command)
            self.assertEqual(mismatch.exception.code, 1)
            self.assertEqual(files["output"].read_bytes(), b"previous")

    def test_activation_cannot_be_observed_before_the_delivery_quarter_ends(self):
        with TemporaryDirectory() as work:
            _, files, timeline, snapshot = self.fixture(Path(work))
            history = pd.read_csv(files["activation-history"])
            history.loc[0, "received_utc"] = history.delivery_utc.iat[0]
            with self.assertRaisesRegex(ValueError, "predates the end"):
                activation_profile(history.to_csv(index=False).encode(), timeline, snapshot)
