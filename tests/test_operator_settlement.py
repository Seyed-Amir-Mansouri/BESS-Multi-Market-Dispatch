import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import date, timedelta
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

import test_imbalance_capture
import test_omie_capture
import test_owner_delivery_audit
from bess_optimizer.market import Market
from bess_optimizer.pilot.__main__ import main
from bess_optimizer.pilot import imbalance_capture, omie_capture
from bess_optimizer.pilot.delivery import MARKETS


class OperatorSettlementTest(unittest.TestCase):
    day = date(2026, 10, 25)

    def auction(self, root, market, price, *, cancelled=(), observed=None):
        issue = pd.Timestamp(market.auction_gate(self.day)).tz_convert("UTC") + pd.Timedelta(minutes=40)
        raw = test_omie_capture.fixture(self.day, market, issue, price=price, cancelled=cancelled)
        receipt = omie_capture.capture(self.day, market, root, test_omie_capture.VERSIONS, fetch=lambda source: raw.get(source.stem),
                                       clock=lambda: observed if observed is not None else issue + pd.Timedelta(seconds=5))
        return Path(receipt["archive"])

    def fixture(self, root):
        site = test_owner_delivery_audit.OwnerDeliveryAuditTest()
        site.setUp()
        da, ida1, ida2, ida3 = (self.auction(root / "omie", market, price, cancelled=(2,) if market == Market.IDA2 else ())
                               for market, price in zip(Market, (30., 25., 41., 50.), strict=True))
        site.fills.loc[0, "trade_eur"] = -7.5
        site.fills.loc[1, ["trade_eur", "qualifying_sale_eur"]] = [7.5, 7.5]
        site.fills.loc[100, ["trade_eur", "qualifying_sale_eur"]] = [2.5, 2.5]
        site.fills.loc[200, ["scheduled_mwh", "trade_eur"]] = [-.1, -4.1]
        after_noon = next(iter(Market.IDA3.eligible_periods(self.day).values()))
        afternoon = site.fills.market.eq("IDA3") & site.fills.delivery_utc.eq(after_noon)
        site.fills.loc[afternoon, ["scheduled_mwh", "trade_eur", "qualifying_sale_eur"]] = [.1, 5., 5.]
        for name, value in (("meter", site.meter), ("reserve", site.reserve), ("fills", site.fills)):
            (root / f"{name}.csv").write_bytes(test_owner_delivery_audit.csv_bytes(value))
        plan = root / "plan.json"
        plan.write_bytes(site.plan)
        end = imbalance_capture.midnight(self.day + timedelta(days=1))
        archive = root / "imbalance"
        initial = imbalance_capture.capture(
            self.day, archive, "fixture", clock=lambda: end + pd.Timedelta(minutes=1),
            fetch=lambda name, *_: test_imbalance_capture.fixture(name, self.day, {"imbalance_up": 70., "imbalance_down": 80.}[name]))
        revised = imbalance_capture.capture(
            self.day, archive, "fixture", clock=lambda: end + pd.Timedelta(minutes=5),
            fetch=lambda name, *_: test_imbalance_capture.fixture(name, self.day, 10. if name == "imbalance_up" else None, first_only=True))
        output = root / "audit.json"
        command = ["audit-delivery", "--markets", *MARKETS, "--plan", str(plan), "--imbalance-archive", str(archive),
                   "--receipt-cutoff", (end + pd.Timedelta(minutes=2)).isoformat(), "--output", str(output)]
        for market, receipt in zip(Market, (da, ida1, ida2, ida3), strict=True):
            command.extend(("--omie-receipt", market.value, str(receipt)))
        for option in ("fills", "meter", "reserve"):
            command.extend((f"--{option}", str(root / f"{option}.csv")))
        return command, output, site.fills, initial, revised

    def test_operator_receipts_prove_cash_at_each_auction_and_keep_later_revisions_out(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()):
            command, output, _, initial, revised = self.fixture(Path(work))
            self.assertEqual(main(command), 0)
            audit = json.loads(output.read_bytes())
            self.assertEqual(audit["status"], "interval_checks_passed")
            self.assertEqual(audit["interval_count"], 100)
            evidence = audit["operator_price_evidence"]
            self.assertEqual(evidence["imbalance_intervals"], 100)
            self.assertEqual(list(evidence["esios_receipt_sha256"].values()), [Path(initial["archive"]).stem])
            self.assertNotIn(Path(revised["archive"]).stem, evidence["esios_receipt_sha256"].values())
            self.assertEqual(evidence["omie_clearing"]["IDA2"]["cancelled_products"], 1)
            self.assertEqual(evidence["omie_clearing"]["IDA3"]["cleared_products"], 48)
            for market, cash in {"DA": -1.15, "IDA1": 2.15, "IDA2": -4.10, "IDA3": 4.50, "Continuous": -2.10}.items():
                self.assertAlmostEqual(audit["energy_market_net_eur"][market], cash)
            self.assertEqual(audit["input_sha256"]["plan"], sha256((Path(work) / "plan.json").read_bytes()).hexdigest())

    def test_invalid_or_unavailable_receipts_leave_the_previous_audit_intact(self):
        with TemporaryDirectory() as work, redirect_stdout(StringIO()), redirect_stderr(StringIO()) as errors:
            root = Path(work)
            command, output, fills, _, _ = self.fixture(root)
            self.assertEqual(main(command), 0)
            saved = output.read_bytes()

            def rejects(args, phrase):
                with self.assertRaises(SystemExit) as failure:
                    main(args)
                self.assertEqual(failure.exception.code, 1)
                self.assertIn(phrase, errors.getvalue())
                self.assertEqual(output.read_bytes(), saved)
                errors.truncate(0)
                errors.seek(0)

            fills.loc[200, "trade_eur"] = -4.2
            fills.to_csv(root / "fills.csv", index=False)
            rejects(command, "IDA2 trade cash differs from filled quantities")
            fills.loc[200, "trade_eur"] = -4.1
            fills.loc[201, ["scheduled_mwh", "trade_eur"]] = [-.1, -4.1]
            fills.to_csv(root / "fills.csv", index=False)
            rejects(command, "IDA2 fills or cash appear on products without a clearing price")
            fills.loc[201, ["scheduled_mwh", "trade_eur"]] = [0., 0.]
            fills.to_csv(root / "fills.csv", index=False)

            cutoff = pd.Timestamp(command[command.index("--receipt-cutoff") + 1])
            late = self.auction(root / "omie", Market.IDA2, 55., observed=cutoff + pd.Timedelta(minutes=1))
            late_command = command.copy()
            late_command[late_command.index("IDA2", late_command.index("--omie-receipt")) + 1] = str(late)
            rejects(late_command, "invalid OMIE capture chronology")

            same_stamp = command.copy()
            same_stamp[same_stamp.index("--receipt-cutoff") + 1] = (cutoff - pd.Timedelta(minutes=1)).isoformat()
            rejects(same_stamp, "100 incomplete")

            missing = command.copy()
            market = missing.index("IDA1", missing.index("--omie-receipt"))
            del missing[market - 1:market + 2]
            rejects(missing, "Select exactly one OMIE receipt for every declared auction market")


if __name__ == "__main__":
    unittest.main()
