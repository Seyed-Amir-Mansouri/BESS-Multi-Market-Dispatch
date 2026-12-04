import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.market import Market
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.intraday import INTRADAY, intraday_status, read_preview


class OwnerIntradayTest(unittest.TestCase):
    day = pd.Timestamp("2026-10-25").date()

    def fixture(self, folder, market):
        source = {name: folder / f"{name}.json" for name in ("plan", "asset-config", "opening", "forecast", "output")}
        source["positions"] = folder / "positions.csv"
        asset = Battery(import_mw=4., export_mw=3., usable_mwh=8., initial_soc_mwh=3., terminal_soc_mwh=3.)
        costs = TradingCosts(wear_eur_mwh_discharged=3.)
        source["asset-config"].write_text(json.dumps({"battery": asdict(asset), "costs": asdict(costs)}))
        da = pd.DatetimeIndex(Market.DAY_AHEAD.periods(self.day))
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(self.day))
        initial = gate - pd.Timedelta(hours=1)
        planned = pd.DataFrame({"delivery_utc": da.map(pd.Timestamp.isoformat), "forecast_received_utc": initial.isoformat(),
                                "price_eur_mwh": 30., "imported_mwh": 0., "exported_mwh": 0., "soc_mwh": 3.,
                                "expected_net_eur": 0.})
        source["plan"].write_text(json.dumps({
            "schema_version": 1, "kind": "day_ahead_shadow_plan", "delivery_date": self.day.isoformat(),
            "schedule_intervals": len(da), "planning_intervals": len(da) + 96, "as_of_utc": initial.isoformat(),
            "expires_utc": gate.isoformat(), "battery": asdict(asset), "costs": asdict(costs),
            "closing_soc_mwh": 3., "expected_net_eur": 0., "scheduled_import_fee_eur_mwh": 0.,
            "oldest_forecast_received_utc": initial.isoformat(), "max_forecast_age_hours": 24., "runtime_seconds": 0.,
            "solver": "fixture", "asset_sha256": sha256(source["asset-config"].read_bytes()).hexdigest(),
            "schedule": planned.to_dict("records")}))
        timeline = pd.DatetimeIndex(market.eligible_periods(self.day).values())
        as_of = pd.Timestamp(market.auction_gate(self.day)) - pd.Timedelta(minutes=15)
        receipt = as_of - pd.Timedelta(minutes=5)
        position = pd.DataFrame({"delivery_utc": timeline, "received_utc": receipt, "committed_mwh": 0.,
                                 "da_clearing_eur_mwh": 30., "reserve_up_mw": 0., "reserve_down_mw": 0.,
                                 "repeat_up_fraction": 0., "repeat_down_fraction": 0.})
        if market == Market.IDA2:
            position.loc[0, ["reserve_up_mw", "repeat_up_fraction"]] = [.5, .15]
        position.to_csv(source["positions"], index=False)
        source["opening"].write_text(json.dumps({"delivery_utc": timeline[0].isoformat(), "received_utc": receipt.isoformat(),
                                                 "soc_mwh": 3.}))
        prices = np.where(np.arange(len(timeline)) < len(timeline) // 2, -40., 110.)
        source["forecast"].write_text(json.dumps({"delivery_date": self.day.isoformat(), "market": market.value,
            "received_utc": receipt.isoformat(), "delivery_utc": timeline.map(pd.Timestamp.isoformat).tolist(),
            "quantiles_eur_mwh": np.broadcast_to(prices[:, None], (len(timeline), len(QUANTILES))).tolist(),
            "price_scenarios_eur_mwh": [(prices + shock).tolist() for shock in (-2., 0., 2., 4.)],
            "opposing_market_sell_mw": [500.] * len(timeline), "opposing_market_buy_mw": [500.] * len(timeline),
            "recovery_premiums_eur_mwh": [15., 20.]}))
        command = ["plan-intraday", "--market", market.value, "--solver", "highs", "--as-of", as_of.isoformat()]
        for name, path in source.items():
            command.extend((f"--{name}", str(path)))
        return command, source, timeline, as_of

    def test_all_auction_gates_build_nonempty_safe_orders_and_review_ida3_suffix(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            for market in INTRADAY:
                folder = Path(work) / market.value
                folder.mkdir()
                command, files, timeline, snapshot = self.fixture(folder, market)
                self.assertEqual(main(command), 0)
                report = json.loads(files["output"].read_bytes())
                rows = read_preview(report)
                self.assertEqual(pd.DatetimeIndex(rows.delivery_utc).tolist(), timeline.tolist())
                self.assertEqual(len(rows), 48 if market == Market.IDA3 else 100)
                self.assertGreater(report["active_orders"], 0)
                self.assertGreater(report["forecast_cash"]["mean_increment_eur"], 0.)
                self.assertEqual(intraday_status(report, snapshot)["status"], "historical_snapshot")
                self.assertEqual(intraday_status(report, pd.Timestamp(report["expires_utc"]))["status"], "auction_closed")
                if market == Market.IDA2:
                    self.assertGreaterEqual(rows.offered_mw.iat[0], 0.)
                if market == Market.IDA3:
                    dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
                    app = AppTest.from_file(str(dashboard), default_timeout=20)
                    with patch.object(sys, "argv", [str(dashboard), str(files["plan"]), "--intraday", str(files["output"])]):
                        app.run()
                    self.assertFalse(app.exception)
                    self.assertFalse(app.error)
                    self.assertIn("Intraday review", [tab.label for tab in app.tabs])
                    self.assertEqual(len(app.dataframe[1].value), 48)

    def test_late_forecast_or_unconfirmed_positions_leave_existing_preview_intact(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            command, files, _, snapshot = self.fixture(Path(work), Market.IDA2)
            self.assertEqual(main(command), 0)
            saved = files["output"].read_bytes()
            forecast = json.loads(files["forecast"].read_bytes())
            valid = forecast["received_utc"]
            forecast["received_utc"] = snapshot.isoformat()
            files["forecast"].write_text(json.dumps(forecast))
            with self.assertRaises(SystemExit) as late:
                main(command)
            self.assertEqual(late.exception.code, 1)
            self.assertEqual(files["output"].read_bytes(), saved)
            forecast["received_utc"] = valid
            files["forecast"].write_text(json.dumps(forecast))
            rows = pd.read_csv(files["positions"])
            rows["received_utc"] = pd.Timestamp(Market.IDA1.auction_gate(self.day)).isoformat()
            rows.to_csv(files["positions"], index=False)
            with self.assertRaises(SystemExit) as unconfirmed:
                main(command)
            self.assertEqual(unconfirmed.exception.code, 1)
            self.assertEqual(files["output"].read_bytes(), saved)
            files["opening"].write_text("[]")
            with self.assertRaises(SystemExit) as malformed:
                main(["status", "--plan", str(files["opening"])])
            self.assertEqual(malformed.exception.code, 1)

    def test_independent_fill_check_rejects_an_edited_order(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            command, files, _, _ = self.fixture(Path(work), Market.IDA2)
            self.assertEqual(main(command), 0)
            report = json.loads(files["output"].read_bytes())
            report["orders"][0]["offered_mw"] = -3.
            report["orders"][0]["limit_eur_mwh"] = 0.
            with self.assertRaisesRegex(ValueError, "independent fill outcome"):
                read_preview(report)


if __name__ == "__main__":
    unittest.main()
