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

import test_owner_capacity
from bess_optimizer.market import afrr_capacity_times, afrr_energy_gate
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.balancing import balancing_status, read_balancing_preview
from bess_optimizer.pilot.capacity import read_capacity_preview


class OwnerBalancingTest(unittest.TestCase):
    def fixture(self, folder, *, day_ahead=None):
        command, files, timeline, _ = test_owner_capacity.OwnerCapacityTest().fixture(folder)
        if day_ahead is not None:
            files["plan"] = day_ahead
            command[command.index("--plan") + 1] = str(day_ahead)
        if main(command) != 0:
            raise RuntimeError("Capacity fixture failed")
        files["capacity"] = files["output"]
        report = json.loads(files["capacity"].read_bytes())
        capacity = read_capacity_preview(report)
        day = pd.Timestamp(report["delivery_date"]).date()
        award_time = pd.Timestamp(afrr_capacity_times(day)[1]).tz_convert("UTC") + pd.Timedelta(minutes=2)
        active = (capacity.offer_up_mw.gt(0.) & (np.arange(len(timeline)) >= 15)).to_numpy()
        chosen = np.flatnonzero(active)
        if not len(chosen):
            raise RuntimeError("The capacity fixture needs an upward offer after the first 15 delivery quarters")
        tracked = int(chosen[0])
        awarded = pd.DataFrame({"delivery_utc": timeline, "received_utc": award_time,
                                "awarded_up_mw": np.minimum(capacity.offer_up_mw.to_numpy(), 1.),
                                "awarded_down_mw": np.minimum(capacity.offer_down_mw.to_numpy(), 1.)})
        files["awards"] = folder / "awards.csv"
        awarded.to_csv(files["awards"], index=False)
        files["limits"] = folder / "limits.json"
        files["limits"].write_text(json.dumps({"min_eur_mwh": -1000., "max_eur_mwh": 1000.}))
        files["recovery"] = folder / "recovery.csv"
        return files, capacity, report, awarded, timeline, tracked, award_time

    def prepare(self, fixture, mode, snapshot, *, opening=3.):
        files, capacity, report, awarded, timeline, tracked, _ = fixture
        receipt = snapshot - pd.Timedelta(minutes=1)
        target = timeline[tracked]
        remaining = timeline if mode == "backup" else timeline[timeline > snapshot]
        positions = capacity[["delivery_utc", "committed_mwh", "da_clearing_eur_mwh",
                              "repeat_up_fraction", "repeat_down_fraction", "pending_buy_mw", "pending_sell_mw"]].copy()
        positions["received_utc"] = receipt
        positions[["reserve_up_mw", "reserve_down_mw"]] = awarded[["awarded_up_mw", "awarded_down_mw"]].to_numpy()
        positions.loc[positions.delivery_utc.isin(remaining)].to_csv(files["positions"], index=False)
        files["opening"].write_text(json.dumps({"delivery_utc": remaining[0].isoformat(), "received_utc": receipt.isoformat(), "soc_mwh": opening}))
        pd.DataFrame({"delivery_utc": timeline[report["recovery_start_index"]:], "received_utc": receipt,
                      "recovery_sell_eur_mwh": 60., "recovery_buy_eur_mwh": 100.}).to_csv(files["recovery"], index=False)
        files["output"] = files["capacity"].with_name(f"{mode}-energy.json")
        command = ["plan-balancing", "--mode", mode, "--as-of", snapshot.isoformat()]
        if mode == "rolling":
            command.extend(("--delivery-utc", target.isoformat()))
        for field in ("plan", "asset-config", "capacity", "awards", "positions", "opening", "recovery", "limits", "output"):
            command.extend((f"--{field}", str(files[field])))
        return command, files["output"], target

    def test_backup_covers_awards_and_rolling_reprices_from_latest_charge(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            fixture = self.fixture(Path(work))
            files, _, _, award, _, _, award_time = fixture
            command, backup_file, target = self.prepare(fixture, "backup", award_time + pd.Timedelta(minutes=3))
            self.assertEqual(main(command), 0)
            backup = json.loads(backup_file.read_bytes())
            backup_rows = read_balancing_preview(backup)
            self.assertEqual(backup_rows.mandatory_mw.sum(), award[["awarded_up_mw", "awarded_down_mw"]].sum().sum())
            self.assertTrue(backup_rows.mandatory_mw.eq(backup_rows.reviewed_mw).all())
            gate = pd.Timestamp(afrr_energy_gate(target))
            now = gate - pd.Timedelta(minutes=1)
            command, rolling_file, _ = self.prepare(fixture, "rolling", now, opening=3.3)
            self.assertEqual(main(command), 0)
            rolling = json.loads(rolling_file.read_bytes())
            rows = read_balancing_preview(rolling)
            self.assertEqual(rows.delivery_utc.unique().tolist(), [target.isoformat()])
            quoted_before = backup_rows.loc[backup_rows.delivery_utc.eq(target.isoformat()) & backup_rows.direction.eq("up"), "quote_eur_mwh"].iat[0]
            self.assertLess(rows.loc[rows.direction.eq("up"), "quote_eur_mwh"].iat[0], quoted_before)
            self.assertEqual(balancing_status(rolling, gate)["status"], "balancing_preview_expired")
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), str(files["plan"]), "--capacity", str(files["capacity"]),
                                              "--balancing", str(rolling_file)]):
                app.run()
            self.assertFalse(app.exception)
            self.assertFalse(app.error)
            self.assertIn("aFRR energy review", [tab.label for tab in app.tabs])
            self.assertEqual(len(app.dataframe[2].value), len(rows))

    def test_price_and_delivery_exceptions_keep_mandatory_mw_visible(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            fixture = self.fixture(Path(work))
            files, _, _, _, _, _, award_time = fixture
            snapshot = award_time + pd.Timedelta(minutes=3)
            command, output, _ = self.prepare(fixture, "backup", snapshot)
            files["limits"].write_text(json.dumps({"min_eur_mwh": -1., "max_eur_mwh": 1.}))
            self.assertEqual(main(command), 2)
            preview = json.loads(output.read_bytes())
            self.assertGreater(preview["quote_exceptions"], 0)
            self.assertEqual(balancing_status(preview, snapshot)["status"], "price_exceptions")
            command, output, _ = self.prepare(fixture, "backup", snapshot, opening=0.)
            self.assertEqual(main(command), 2)
            blocked = json.loads(output.read_bytes())
            rows = read_balancing_preview(blocked)
            self.assertEqual(balancing_status(blocked, snapshot)["status"], "delivery_exceptions")
            self.assertTrue(rows.reviewed_mw.eq(0.).all() and rows.mandatory_mw.gt(0.).all())
            self.assertTrue(rows.quote_eur_mwh.isna().all())

    def test_late_or_excess_awards_leave_the_prior_preview_intact(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            fixture = self.fixture(Path(work))
            files, _, _, award, timeline, tracked, award_time = fixture
            command, output, _ = self.prepare(fixture, "backup", award_time + pd.Timedelta(minutes=3))
            self.assertEqual(main(command), 0)
            saved = output.read_bytes()
            award.loc[0, "awarded_up_mw"] = 20.
            award.to_csv(files["awards"], index=False)
            with self.assertRaises(SystemExit) as excess:
                main(command)
            self.assertEqual(excess.exception.code, 1)
            self.assertEqual(output.read_bytes(), saved)
            gate = pd.Timestamp(afrr_energy_gate(timeline[tracked]))
            command, rolling, _ = self.prepare(fixture, "rolling", gate)
            with self.assertRaises(SystemExit) as late:
                main(command)
            self.assertEqual(late.exception.code, 1)
            self.assertFalse(rolling.exists())
