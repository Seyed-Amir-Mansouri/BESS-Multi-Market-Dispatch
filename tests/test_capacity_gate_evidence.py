import json
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.fundamental_history import FUNDAMENTALS
from bess_optimizer.market import Market
from experiments.capacity_gate_evidence import INPUTS, capacity_gate, capture, export, sha256, verify_capture
from experiments.capacity_gate_model import QUOTE_FIELDS


class FixtureFit:
    def predict(self, rows, _):
        spread = rows.ida1_known_spread.fillna(0.).to_numpy()
        return (rows.demand_d1.to_numpy() + rows.reserve_price_3d.fillna(0.).to_numpy() + spread)[:, None] + np.arange(9)


class CapacityEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.day = date(2027, 3, 28)
        self.snapshot = capacity_gate(self.day) - pd.Timedelta(minutes=20)
        self.timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(self.day))
        lag = self.day - timedelta(days=3)
        sources = []
        for day in (lag, self.day):
            for market, price in ((Market.DAY_AHEAD, 40.), (Market.IDA1, 45.)):
                spaces = Market.DAY_AHEAD.periods(day)
                issued = pd.Timestamp(market.auction_gate(day)) + pd.Timedelta(minutes=10)
                if day == self.day and market == Market.IDA1:
                    issued = self.snapshot
                sources.extend({"delivery_utc": stamp, "market": market.value, "status": "cleared",
                                "duration_minutes": 15, "price_eur_mwh": price, "volume_report_issued_at": issued}
                               for stamp in spaces)
        self.auctions = pd.DataFrame(sources)
        self.fundamentals = pd.DataFrame([{"delivery_hour_utc": hour, "received_utc": stamp, "indicator": name, "value": value}
                                         for hour in self.timeline.floor("h").unique() for name in FUNDAMENTALS
                                         for stamp, value in ((self.snapshot - pd.Timedelta(minutes=10), 10.), (self.snapshot, 1000.))])
        self.market = pd.DataFrame([{"delivery_utc": quarter, "received_utc": stamp, **dict.fromkeys(CAPACITY_PRICES, value)}
                                    for quarter in Market.DAY_AHEAD.periods(lag)
                                    for stamp, value in ((self.snapshot - pd.Timedelta(minutes=15), 5.),
                                                         (self.snapshot + pd.Timedelta(minutes=1), 1000.))])
        self.market = pd.concat([self.market, pd.DataFrame({"delivery_utc": self.timeline,
                                "received_utc": self.snapshot - pd.Timedelta(minutes=1), **dict.fromkeys(CAPACITY_PRICES, 2000.)})],
                                ignore_index=True)
        self.fits = dict.fromkeys(CAPACITY_PRICES, FixtureFit())
        self.model_hash = "b" * 64

    def write_sources(self, folder):
        paths = {name: folder / f"{name}.csv" for name in INPUTS}
        for name, path in paths.items():
            getattr(self, name).to_csv(path, index=False)
        return paths

    def test_capture_discards_late_inputs_and_exports_reproducible_dst_quotes(self):
        self.assertEqual(len(self.timeline), 92)
        with TemporaryDirectory() as work:
            root = Path(work)
            paths = self.write_sources(root)
            archive = root / "archive"
            target = archive / f"{self.day}.zip"
            receipt = capture(self.fits, self.model_hash, paths, self.day, target, clock=lambda: self.snapshot)
            self.assertEqual(receipt["received_utc"], self.snapshot.isoformat())
            self.assertEqual(receipt["coverage"][CAPACITY_PRICES[0]]["ida1_known_spread"], 0)
            quotes, signature = verify_capture(self.fits, self.model_hash, target)
            self.assertEqual(signature, sha256(target.read_bytes()))
            self.assertTrue(quotes[QUOTE_FIELDS[0]].eq(15.).all())
            output = root / "extension/reserve/forecast"
            self.assertEqual(export(self.fits, self.model_hash, archive, output), (1, 92))
            self.assertEqual(export(self.fits, self.model_hash, archive, output), (1, 92))
            self.assertEqual(pd.read_csv(output / "intervals.csv").date.unique().tolist(), [self.day.isoformat()])
            self.assertEqual(json.loads((output / "screen.json").read_bytes())["test_end"], self.day.isoformat())
            with self.assertRaisesRegex(ValueError, "already contains"):
                capture(self.fits, self.model_hash, paths, self.day, target, clock=lambda: self.snapshot)

    def test_crossing_capacity_gate_before_archival_leaves_no_receipt(self):
        times = iter((self.snapshot, self.snapshot, capacity_gate(self.day)))
        with TemporaryDirectory() as work:
            root = Path(work)
            paths = self.write_sources(root)
            target = root / f"{self.day}.zip"
            with self.assertRaisesRegex(ValueError, "strictly before"):
                capture(self.fits, self.model_hash, paths, self.day, target, clock=lambda: next(times))
            self.assertFalse(target.exists())
            times = iter((self.snapshot, self.snapshot, self.snapshot, self.snapshot, capacity_gate(self.day)))
            with self.assertRaisesRegex(ValueError, "archival publication must occur before the gate"):
                capture(self.fits, self.model_hash, paths, self.day, target, clock=lambda: next(times))
            self.assertFalse(target.exists())

    def test_changed_quotes_fail_even_when_their_checksum_was_rewritten(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            paths = self.write_sources(root)
            target = root / f"{self.day}.zip"
            capture(self.fits, self.model_hash, paths, self.day, target, clock=lambda: self.snapshot)
            with ZipFile(target) as original:
                files = {name: original.read(name) for name in original.namelist()}
            columns = files["quotes.csv"].splitlines()
            first = columns[1].split(b",")
            first[3] = b"10000"
            columns[1] = b",".join(first)
            files["quotes.csv"] = b"\n".join(columns) + b"\n"
            receipt = json.loads(files["receipt.json"])
            receipt["quotes_sha256"] = sha256(files["quotes.csv"])
            files["receipt.json"] = json.dumps(receipt).encode()
            with ZipFile(target, "w", compression=ZIP_DEFLATED) as changed:
                for name, contents in files.items():
                    changed.writestr(name, contents)
            with self.assertRaisesRegex(ValueError, "cannot be reproduced"):
                verify_capture(self.fits, self.model_hash, target)
