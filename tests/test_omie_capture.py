import csv
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from bess_optimizer.market import MADRID, Market
from bess_optimizer.pilot.omie_capture import capture, export_vintages, verify_capture


VERSIONS = {"prices": 1, "volume": 1, "cancellation": 1}


def fixture(day, market, issue, *, price=16.5, cancelled=(), session=None):
    wall = issue.tz_convert(MADRID)
    periods = market.eligible_periods(day)
    price_label = "MARGINALPDBC" if market == Market.DAY_AHEAD else "MARGINALPIBC"
    products = [f"{day:%Y;%m;%d};{period};{price};{price};" for period in periods if period not in cancelled]
    count = len(market.periods(day))
    volume_title = "Potencias PDBC" if market == Market.DAY_AHEAD else f"Potencias PIBCI IDA - Sesión - Nº {session or int(market.session)}"
    header = f"OMIE - Mercado de electricidad;Fecha Emisión :{wall:%d/%m/%Y - %H:%M};;{day:%d/%m/%Y};{volume_title};;"
    volumes = ["15,0" if period in periods and period not in cancelled else "" for period in range(1, count + 1)]
    table = [header, ";".join(["Total", "Pais", *map(str, range(count))]),
             ";".join(["Total Compras", "ES", *volumes]), ";".join(["Total Ventas", "ES", *volumes])]
    files = {price_label.lower(): ("\n".join([price_label + ";", *products, "*"]) + "\n").encode(),
             ("pdbc_tot" if market == Market.DAY_AHEAD else "pibci_tot"): ("\n".join(table) + "\n").encode("latin-1")}
    if cancelled:
        announcement = [f"{day:%Y;%m;%d};{period};" for period in cancelled]
        fields = ["OMANULAINTRA;", f"{wall:%Y;%m;%d;%H;%M};{int(market.session)};1;", *announcement, "*"]
        files["omanulaintra"] = ("\n".join(fields) + "\n").encode()
    return files


class OmieCaptureTest(unittest.TestCase):
    def test_long_day_round_trip_deduplicates_repeated_observations(self):
        day = date(2026, 10, 25)
        market = Market.DAY_AHEAD
        issue = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") + pd.Timedelta(minutes=40)
        first = issue + pd.Timedelta(seconds=3)
        second = first + pd.Timedelta(minutes=5)
        raw = fixture(day, market, issue)
        fetch = lambda source: raw.get(source.stem)
        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "archive"
            accepted = capture(day, market, archive, VERSIONS, fetch=fetch, clock=lambda: first)
            capture(day, market, archive, VERSIONS, fetch=fetch, clock=lambda: second)
            rows, summary = verify_capture(Path(accepted["archive"]), day, market, second)
            self.assertEqual(len(rows), 100)
            self.assertEqual(summary["source_issue_utc"]["volume"], issue.isoformat())
            output = root / "vintages"
            proof = export_vintages(archive, day, day, (market, Market.IDA1), output, second)
            self.assertEqual(proof["vintages"], 1)
            self.assertEqual(len(proof["archive_sha256"]), 2)
            self.assertEqual(proof["uncovered"], [{"date": str(day), "market": "IDA1"}])
            self.assertEqual(json.loads((output / "evidence.json").read_bytes()), proof)
            with Path(proof["output"]).open(newline="") as stream:
                exported = list(csv.DictReader(stream))
            self.assertEqual({row["received_utc"] for row in exported}, {first.isoformat()})
            verified = Path(accepted["archive"])
            verified.write_bytes(verified.read_bytes() + b"changed")
            with self.assertRaisesRegex(ValueError, "capture checksum"):
                export_vintages(archive, day, day, (market,), root / "rejected", second)
            self.assertFalse((root / "rejected").exists())

    def test_ida3_flags_early_source_clock_and_keeps_cancellations(self):
        day = date(2027, 3, 28)
        market = Market.IDA3
        gate = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC")
        observed = gate + pd.Timedelta(minutes=30)
        raw = fixture(day, market, gate - pd.Timedelta(minutes=10), cancelled=(45,))
        with TemporaryDirectory() as work:
            receipt = capture(day, market, Path(work), VERSIONS, fetch=lambda source: raw.get(source.stem), clock=lambda: observed)
            rows, _ = verify_capture(Path(receipt["archive"]), day, market, observed)
            self.assertEqual(receipt["source_issue_before_gate"], ["cancellation", "volume"])
            self.assertEqual((receipt["cleared_products"], receipt["cancelled_products"]), (47, 1))
            self.assertEqual(rows[0]["period"], 45)
            self.assertEqual(rows[0]["status"], "cancelled")
            self.assertEqual(rows[0]["received_utc"], observed.isoformat())
            self.assertIsNone(rows[0]["price_eur_mwh"])

    def test_full_cancellation_is_valid_with_the_notice_only(self):
        day = date(2027, 3, 1)
        market = Market.IDA1
        observed = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") + pd.Timedelta(hours=1)
        notice = b"OMANULAINTRA;\n2027;02;28;15;30;1;\n*\n"
        with TemporaryDirectory() as work:
            receipt = capture(day, market, Path(work), VERSIONS,
                              fetch=lambda source: notice if source.stem == "omanulaintra" else None,
                              clock=lambda: observed)
            self.assertEqual((receipt["cleared_products"], receipt["cancelled_products"]), (0, 96))
            self.assertIsNone(receipt["files"]["prices"]["sha256"])
            self.assertEqual(receipt["source_issue_utc"]["cancellation"], "2027-02-28T14:30:00+00:00")

    def test_partial_notice_with_empty_prices_requires_the_original_price_file(self):
        day = date(2026, 10, 28)
        market = Market.IDA1
        observed = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC") + pd.Timedelta(hours=1)
        raw = {"omanulaintra": b"OMANULAINTRA;\n2026;10;27;14;41;1;\n2026;10;28;01;\n*\n",
               "marginalpibc": b"MARGINALPIBC;\n*\n"}
        with TemporaryDirectory() as work:
            root = Path(work)
            with self.assertRaisesRegex(ValueError, "no complete"):
                capture(day, market, root, VERSIONS,
                        fetch=lambda source: raw.get(source.stem) if source.stem != "marginalpibc" else None,
                        clock=lambda: observed)
            receipt = capture(day, market, root, VERSIONS, fetch=lambda source: raw.get(source.stem), clock=lambda: observed)
            self.assertEqual((receipt["cleared_products"], receipt["cancelled_products"]), (0, 96))
            self.assertEqual(receipt["source_issue_before_gate"], ["cancellation"])

    def test_pre_gate_and_wrong_session_cannot_publish(self):
        day = date(2027, 3, 1)
        market = Market.IDA2
        gate = pd.Timestamp(market.auction_gate(day)).tz_convert("UTC")
        observed = gate + pd.Timedelta(minutes=30)
        raw = fixture(day, market, observed - pd.Timedelta(minutes=1), session=1)
        with TemporaryDirectory() as work:
            root = Path(work)
            pre_gate = gate - pd.Timedelta(seconds=1)
            with self.assertRaisesRegex(ValueError, "gate has closed"):
                capture(day, market, root, VERSIONS, fetch=lambda _: self.fail("a pre-gate request was sent"),
                        clock=lambda: pre_gate)
            with self.assertRaisesRegex(ValueError, "different auction"):
                capture(day, market, root, VERSIONS, fetch=lambda source: raw.get(source.stem), clock=lambda: observed)
            self.assertFalse(list(root.rglob("*.zip")))
