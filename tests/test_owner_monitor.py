import json
import unittest
from contextlib import redirect_stdout
from datetime import timedelta
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import test_owner_balancing
import test_owner_continuous
import test_owner_intraday
from bess_optimizer.market import Market, afrr_energy_gate
from bess_optimizer.pilot.__main__ import main
from test_order_handoff import REV, SITE, order, state


class OwnerMonitorTest(unittest.TestCase):
    def build_day(self, root):
        auction = test_owner_intraday.OwnerIntradayTest()
        _, pre_gate, _, _ = auction.fixture(root, Market.IDA1)
        at = pd.Timestamp(Market.DAY_AHEAD.auction_gate(auction.day)) - pd.Timedelta(hours=1)
        prices = root / "day-ahead-prices.csv"
        delivery = [stamp for day in (auction.day, auction.day + timedelta(days=1)) for stamp in Market.DAY_AHEAD.periods(day)]
        pd.DataFrame({"delivery_utc": delivery, "received_utc": at - pd.Timedelta(minutes=1),
                      "price_eur_mwh": 30.}).to_csv(prices, index=False)
        plan = pre_gate["plan"]
        self.assertEqual(main(["plan", "--asset-config", str(pre_gate["asset-config"]), "--forecast", str(prices),
                               "--delivery-date", auction.day.isoformat(), "--as-of", at.isoformat(),
                               "--opening-soc-mwh", "3", "--solver", "highs", "--output", str(plan)]), 0)
        artifacts = {"plan": plan}
        for market in (Market.IDA1, Market.IDA2, Market.IDA3):
            folder = root / market.value
            folder.mkdir()
            command, files, _, _ = auction.fixture(folder, market)
            command[command.index("--plan") + 1] = str(plan)
            self.assertEqual(main(command), 0)
            artifacts[market.value.lower()] = files["output"]

        reserve = test_owner_balancing.OwnerBalancingTest()
        folder = root / "reserve"
        folder.mkdir()
        fixture = reserve.fixture(folder, day_ahead=plan)
        files, _, _, _, timeline, tracked, award_time = fixture
        artifacts["capacity"] = files["capacity"]
        command, artifacts["balancing-backup"], _ = reserve.prepare(fixture, "backup", award_time + pd.Timedelta(minutes=3))
        self.assertEqual(main(command), 0)
        rolling_at = pd.Timestamp(afrr_energy_gate(timeline[tracked])) - pd.Timedelta(minutes=1)
        command, artifacts["balancing-rolling"], _ = reserve.prepare(fixture, "rolling", rolling_at, opening=3.3)
        self.assertEqual(main(command), 0)

        folder = root / "continuous"
        folder.mkdir()
        command, files, as_of, (_, sell_row, buy_row) = test_owner_continuous.OwnerContinuousTest().fixture(folder)
        baseline = pd.read_csv(files["positions"])
        timestamps = pd.to_datetime(baseline["delivery_utc"], utc=True, format="mixed")
        baseline["position_scope"], baseline["position_revision"], baseline["venue_sequence"] = SITE, REV, 100
        baseline["position_as_of_utc"] = as_of
        baseline.to_csv(files["positions"], index=False)
        reopened = pd.Timestamp(json.loads(files["book"].read_bytes())["reopened_utc"])
        seller = order("A", timestamps.iat[sell_row], "sell", .2, .4, "working")
        buyer = order("B", timestamps.iat[buy_row], "buy", 0., .4, "working")
        previous, current = folder / "orders-100.json", folder / "orders-101.json"
        previous.write_text(json.dumps(state(auction.day, as_of - pd.Timedelta(seconds=10), reopened, 100, [seller, buyer])))
        current.write_text(json.dumps(state(auction.day, as_of - pd.Timedelta(seconds=5), reopened, 101, [
            {**seller, "filled_mw": .4, "remaining_mw": .2, "status": "cancel_pending"}, buyer,
        ])))
        position_dir = folder / "reconciled-101"
        self.assertEqual(main(["reconcile-continuous", "--positions", str(files["positions"]), "--previous-orders",
                               str(previous), "--current-orders", str(current), "--output", str(position_dir),
                               "--as-of", as_of.isoformat()]), 0)
        command[command.index("--positions") + 1] = str(position_dir / "positions.csv")
        command[command.index("--plan") + 1] = str(plan)
        self.assertEqual(main(command), 0)
        artifacts["continuous"] = files["output"]
        artifacts["continuous-positions"] = position_dir
        return artifacts, as_of, fixture

    def monitor(self, artifacts, flags=()):
        args = ["monitor-delivery", *flags]
        for stage, path in artifacts.items():
            args.extend((f"--{stage}", str(path)))
        with redirect_stdout(StringIO()) as output:
            code = main(args)
        return code, json.loads(output.getvalue())

    def test_links_all_markets_and_monitors_current_review_without_requiring_old_gates(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            paths, now, fixture = self.build_day(Path(work))
            code, result = self.monitor(paths, ["--as-of", now.isoformat(), "--active", "continuous", "--require", "ida1",
                                                "--require", "continuous-positions"])
            self.assertEqual(code, 0)
            self.assertTrue(result["historical_review"])
            rows = result["stages"]
            self.assertEqual(rows["ida1"]["status"], "auction_closed")
            self.assertEqual(rows["balancing-rolling"]["status"], "balancing_preview_expired")
            self.assertEqual(rows["continuous"]["status"], "historical_snapshot")
            self.assertEqual(rows["continuous-positions"]["venue_sequence"], 101)
            self.assertEqual(rows["continuous"]["positions_sha256"], rows["continuous-positions"]["positions_sha256"])
            self.assertTrue(all(row["sha256"] for row in rows.values()))

            preceding = paths["continuous-positions"]
            state_path = preceding / "order-state.json"
            updated = json.loads(state_path.read_bytes())
            updated["received_utc"] = (now - pd.Timedelta(seconds=2)).isoformat()
            newer_state, newer_positions = preceding.parent / "refreshed-orders.json", preceding.parent / "refreshed-positions"
            newer_state.write_text(json.dumps(updated))
            self.assertEqual(main(["reconcile-continuous", "--positions", str(preceding / "positions.csv"),
                                   "--previous-orders", str(state_path), "--current-orders", str(newer_state),
                                   "--output", str(newer_positions), "--as-of", now.isoformat()]), 0)
            code, result = self.monitor({**paths, "continuous-positions": newer_positions}, ["--as-of", now.isoformat()])
            self.assertEqual(code, 1)
            self.assertEqual(result["invalid_stages"], ["continuous"])
            self.assertEqual(result["stages"]["continuous-positions"]["status"], "verified_evidence")

            expires = rows["continuous"]["expires_utc"]
            code, result = self.monitor(paths, ["--as-of", expires, "--active", "continuous"])
            self.assertEqual(code, 2)
            self.assertEqual(result["alert_stages"], ["continuous"])
            self.assertEqual(result["stages"]["continuous"]["status"], "snapshot_expired")

            reserve = test_owner_balancing.OwnerBalancingTest()
            files, _, _, _, _, _, award_time = fixture
            command, _, _ = reserve.prepare(fixture, "backup", award_time + pd.Timedelta(minutes=3))
            files["limits"].write_text(json.dumps({"min_eur_mwh": -1., "max_eur_mwh": 1.}))
            self.assertEqual(main(command), 2)
            code, result = self.monitor(paths, ["--as-of", now.isoformat()])
            self.assertEqual(code, 2)
            self.assertIn("balancing-backup", result["alert_stages"])
            self.assertGreater(result["stages"]["balancing-backup"]["quote_exceptions"], 0)

    def test_reports_missing_stage_and_wrong_artifact_dependency(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            paths, now, _ = self.build_day(root)
            alternate = root / "alternate-capacity.json"
            alternate.write_bytes(paths["capacity"].read_bytes() + b"\n")
            paths["capacity"] = alternate
            paths.pop("ida2")
            positions = paths["continuous-positions"] / "positions.csv"
            positions.write_bytes(positions.read_bytes() + b"\n")
            code, result = self.monitor(paths, ["--as-of", now.isoformat(), "--require", "ida2"])
            self.assertEqual(code, 1)
            self.assertEqual(result["alert_stages"], ["ida2"])
            self.assertEqual(result["invalid_stages"], ["balancing-backup", "balancing-rolling", "continuous-positions", "continuous"])
            self.assertEqual(result["stages"]["ida2"]["status"], "missing")

    def test_refuses_unmarked_or_historical_day_ahead_as_a_current_decision(self):
        with TemporaryDirectory() as work:
            _, paths, _, _ = test_owner_intraday.OwnerIntradayTest().fixture(Path(work), Market.IDA1)
            path = paths["plan"]
            plan = json.loads(path.read_bytes())
            at = pd.Timestamp(plan["as_of_utc"])
            clock = SimpleNamespace(Timestamp=SimpleNamespace(now=lambda tz: at))
            with patch("bess_optimizer.pilot.monitor.pd", clock):
                code, result = self.monitor({"plan": path}, ["--active", "day-ahead"])
                self.assertEqual(code, 2)
                self.assertEqual(result["stages"]["day-ahead"]["status"], "snapshot_origin_unrecorded")
                path.write_text(json.dumps({**plan, "historical_snapshot": True}))
                code, result = self.monitor({"plan": path}, ["--active", "day-ahead"])
                self.assertEqual(code, 2)
                self.assertEqual(result["stages"]["day-ahead"]["status"], "historical_snapshot")
                path.write_text(json.dumps({**plan, "historical_snapshot": False}))
                self.assertEqual(self.monitor({"plan": path}, ["--active", "day-ahead"])[0], 0)
            code, result = self.monitor({"plan": path}, ["--as-of", (at - pd.Timedelta(seconds=1)).isoformat()])
            self.assertEqual(code, 1)
            self.assertEqual(result["invalid_stages"], ["day-ahead"])


if __name__ == "__main__":
    unittest.main()
