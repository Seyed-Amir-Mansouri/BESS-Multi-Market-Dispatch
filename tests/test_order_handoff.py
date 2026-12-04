import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import test_owner_continuous
from bess_optimizer.market import Market, afrr_capacity_times
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot.continuous import read_continuous_preview
from bess_optimizer.pilot.order_handoff import reconciled_positions


SITE = "fixture-site-01"
REV = "position-revision-1"


def state(day, seen, reopened, cursor, orders, *, revision=REV):
    return {"schema_version": 1, "kind": "continuous_order_state", "delivery_date": str(day), "position_scope": SITE,
            "position_revision": revision, "venue_sequence": cursor, "received_utc": seen.isoformat(),
            "reopened_utc": reopened.isoformat(), "orders": orders}


def order(key, delivery, side, filled, remaining, status):
    return {"order_id": key, "delivery_utc": delivery.isoformat(), "side": side,
            "filled_mw": filled, "remaining_mw": remaining, "status": status}


class OrderHandoffTest(unittest.TestCase):
    def test_partial_fill_and_cancel_ack_flow_into_successive_order_previews(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            root = Path(work)
            command, files, now, (_, has_sell, has_buy) = test_owner_continuous.OwnerContinuousTest().fixture(root)
            positions = pd.read_csv(files["positions"])
            timestamps = pd.to_datetime(positions["delivery_utc"], utc=True, format="mixed")
            day = date(2026, 10, 25)
            market_open = pd.Timestamp(json.loads(files["book"].read_bytes())["reopened_utc"])
            positions["position_scope"], positions["position_revision"], positions["venue_sequence"] = SITE, REV, 100
            positions["position_as_of_utc"] = now.isoformat()
            positions.to_csv(files["positions"], index=False)
            first = order("A", timestamps.iat[has_sell], "sell", .2, .4, "working")
            second = order("B", timestamps.iat[has_buy], "buy", 0., .4, "working")
            submission = order("C", timestamps.iat[has_buy], "buy", 0., .2, "submission_pending")
            base = root / "orders-100.json"
            base.write_text(json.dumps(state(day, now - pd.Timedelta(seconds=10), market_open, 100, [first, second])))
            intermediate = root / "orders-101.json"
            intermediate.write_text(json.dumps(state(day, now - pd.Timedelta(seconds=5), market_open, 101, [
                {**first, "filled_mw": .4, "remaining_mw": .2, "status": "cancel_pending"}, second, submission,
            ])))
            first_result = root / "reconciled-101"
            self.assertEqual(main(["reconcile-continuous", "--positions", str(files["positions"]),
                                   "--previous-orders", str(base), "--current-orders", str(intermediate),
                                   "--as-of", now.isoformat(), "--output", str(first_result)]), 0)
            result = pd.read_csv(first_result / "positions.csv")
            self.assertAlmostEqual(result.committed_mwh.iat[has_sell], .05)
            self.assertAlmostEqual(result.pending_sell_mw.iat[has_sell], .2)
            self.assertAlmostEqual(result.pending_buy_mw.iat[has_buy], .6)
            report = json.loads((first_result / "evidence.json").read_bytes())
            self.assertEqual(report["pending_cancel_orders"], 1)
            self.assertEqual(report["output_sha256"]["positions.csv"],
                             sha256((first_result / "positions.csv").read_bytes()).hexdigest())
            command[command.index("--positions") + 1] = str(first_result / "positions.csv")
            self.assertEqual(main(command), 0)
            preview = read_continuous_preview(json.loads(files["output"].read_bytes()))
            self.assertEqual(preview.buy_cap_mw.iat[has_sell], 0.)

            last = root / "orders-102.json"
            last.write_text(json.dumps(state(day, now - pd.Timedelta(seconds=3), market_open, 102, [
                {**first, "filled_mw": .4, "remaining_mw": 0., "status": "cancelled"},
                {**second, "filled_mw": .4, "remaining_mw": 0., "status": "filled"},
                {**submission, "remaining_mw": 0., "status": "rejected"},
            ])))
            second_result = root / "reconciled-102"
            self.assertEqual(main(["reconcile-continuous", "--positions", str(first_result / "positions.csv"),
                                   "--previous-orders", str(first_result / "order-state.json"), "--current-orders", str(last),
                                   "--as-of", now.isoformat(), "--output", str(second_result)]), 0)
            positions_after = pd.read_csv(second_result / "positions.csv")
            self.assertAlmostEqual(positions_after.committed_mwh.iat[has_sell], .05)
            self.assertAlmostEqual(positions_after.committed_mwh.iat[has_buy], -.1)
            self.assertAlmostEqual(positions_after.pending_sell_mw.iat[has_sell], 0.)
            self.assertAlmostEqual(positions_after.pending_buy_mw.iat[has_buy], 0.)
            command[command.index("--positions") + 1] = str(second_result / "positions.csv")
            self.assertEqual(main(command), 0)
            preview = read_continuous_preview(json.loads(files["output"].read_bytes()))
            self.assertGreater(preview.buy_cap_mw.iat[has_sell], 0.)
            self.assertGreater(preview.sell_cap_mw.iat[has_buy], 0.)

    def test_rebase_at_award_boundary_and_external_position_revision(self):
        day = date(2026, 10, 25)
        award = pd.Timestamp(afrr_capacity_times(day)[1]).tz_convert("UTC")
        previous = award - pd.Timedelta(seconds=1)
        latest = award + pd.Timedelta(seconds=1)
        reopened = pd.Timestamp(Market.IDA1.auction_gate(day)).tz_convert("UTC") + pd.Timedelta(minutes=21)
        before = state(day, previous, reopened, 1, [])
        after = state(day, latest, reopened, 2, [])
        with self.assertRaisesRegex(ValueError, "Rebase confirmed positions"):
            reconciled_positions(b"", json.dumps(before), json.dumps(after), latest, 120)
        after["position_revision"] = "new-award"
        with self.assertRaisesRegex(ValueError, "fresh position baseline"):
            reconciled_positions(b"", json.dumps(before), json.dumps(after), latest, 120)

    def test_incomplete_or_reused_order_states_cannot_publish(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            root = Path(work)
            _, files, now, (_, has_sell, has_buy) = test_owner_continuous.OwnerContinuousTest().fixture(root)
            positions = pd.read_csv(files["positions"])
            timestamps = pd.to_datetime(positions["delivery_utc"], utc=True, format="mixed")
            positions["position_scope"], positions["position_revision"], positions["venue_sequence"] = SITE, REV, 5
            positions["position_as_of_utc"] = now.isoformat()
            positions.to_csv(files["positions"], index=False)
            reopened = pd.Timestamp(json.loads(files["book"].read_bytes())["reopened_utc"])
            day = date(2026, 10, 25)
            sell = order("A", timestamps.iat[has_sell], "sell", .3, .4, "working")
            buy = order("B", timestamps.iat[has_buy], "buy", 0., .4, "working")
            previous, latest = now - pd.Timedelta(seconds=10), now - pd.Timedelta(seconds=3)
            base, new, output = root / "base.json", root / "new.json", root / "result"
            base.write_text(json.dumps(state(day, previous, reopened, 5, [sell, buy])))
            harness = ["reconcile-continuous", "--positions", str(files["positions"]), "--previous-orders", str(base),
                       "--current-orders", str(new), "--as-of", now.isoformat(), "--output", str(output)]
            for cursor, orders in ((6, [buy]), (5, [{**sell, "filled_mw": .4}, buy]),
                                   (6, [{**sell, "filled_mw": .2}, buy]), (6, [{**sell, "status": "cancelled"}, buy])):
                new.write_text(json.dumps(state(day, latest, reopened, cursor, orders)))
                with self.assertRaises(SystemExit) as failed:
                    main(harness)
                self.assertEqual(failed.exception.code, 1)
                self.assertFalse(output.exists())
