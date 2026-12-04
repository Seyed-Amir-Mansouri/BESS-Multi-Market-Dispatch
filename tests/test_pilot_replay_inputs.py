import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd

from bess_optimizer.fundamental_history import FUNDAMENTALS
from bess_optimizer.market import Market
from experiments.pilot_replay_inputs import (
    DAY, MANIFEST, assemble, complete_clearing, continuous_evidence, main, reserve_evidence, verify,
)


def write_fixture(directory, dates):
    def auctions(days):
        return pd.DataFrame([{"delivery_date": day.date().isoformat(), "market": market.value, "period": period,
                              "delivery_utc": stamp, "duration_minutes": 15, "status": "cleared",
                              "price_eur_mwh": 11., "cleared_buy_mw": 20., "cleared_sell_mw": 20.}
                             for day in days for market in Market
                             for period, stamp in market.eligible_periods(day.date()).items()])

    def imbalance(days):
        return pd.DataFrame([{"delivery_utc": stamp, "imbalance_up": 9., "imbalance_down": 13.}
                             for day in days for stamp in Market.DAY_AHEAD.periods(day.date())])

    history, source = directory / "history", directory / "source"
    for folder, days in ((history, pd.DatetimeIndex([dates[0] - DAY])),
                         (source, dates.append(pd.DatetimeIndex([dates[-1] + DAY])))):
        folder.mkdir()
        auctions(days).to_csv(folder / "omie.csv", index=False)
        imbalance(days).to_csv(folder / "esios.csv", index=False)
        pd.DataFrame({"gas_delivery_date": days.strftime("%Y-%m-%d"), "gas": 31.}).to_csv(folder / "mibgas.csv", index=False)
    receipts = pd.DataFrame([{"delivery_hour_utc": hour, "received_utc": Market.DAY_AHEAD.auction_gate(day.date()) - DAY,
                              "indicator": name, "value": 21.}
                             for day in dates
                             for hour in pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())).floor("h").unique()
                             for name in FUNDAMENTALS])
    receipts.to_csv(source / "fundamental_vintages.csv", index=False)
    return history, source, receipts


class PilotReplayInputsTests(unittest.TestCase):
    def test_spring_package_uses_real_loader_and_rejects_tampering(self):
        dates = pd.date_range("2027-03-27", "2027-03-28")
        with TemporaryDirectory() as work:
            root = Path(work)
            history, source, _ = write_fixture(root, dates)
            output = root / "package"
            with patch("experiments.forward_prospective_inputs.INPUTS", history):
                manifest = assemble(source, output, dates, "protocol")
                with self.assertRaisesRegex(ValueError, "fresh package"):
                    assemble(source, output, dates, "protocol")
            self.assertEqual(verify(output, dates, "protocol"), manifest)
            self.assertEqual(manifest["eligible_dates"], {"continuous": 0, "afrr": 0})
            reasons = pd.read_csv(output / "market_availability.csv")
            self.assertTrue(reasons.continuous_reason.str.contains("Missing").all())
            self.assertTrue(reasons.afrr_reason.str.contains("Missing").all())
            with self.assertRaisesRegex(ValueError, "protocol"):
                verify(output, dates, "different")
            (output / "mibgas.csv").write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "fingerprints"):
                verify(output, dates, "protocol")

    def test_late_fundamentals_block_publication(self):
        dates = pd.date_range("2027-03-28", periods=1)
        with TemporaryDirectory() as work:
            root = Path(work)
            history, source, receipts = write_fixture(root, dates)
            receipts.loc[0, "received_utc"] = Market.DAY_AHEAD.auction_gate(dates[0].date())
            receipts.to_csv(source / "fundamental_vintages.csv", index=False)
            with patch("experiments.forward_prospective_inputs.INPUTS", history):
                with self.assertRaisesRegex(ValueError, "missing a pre-gate fundamental receipt"):
                    assemble(source, root / "package", dates, "protocol")
            self.assertFalse((root / "package").exists())

    def test_overlapping_settlements_block_publication(self):
        dates = pd.date_range("2027-03-28", periods=1)
        with TemporaryDirectory() as work:
            root = Path(work)
            history, source, _ = write_fixture(root, dates)
            (source / "mibgas.csv").write_bytes((history / "mibgas.csv").read_bytes())
            with patch("experiments.forward_prospective_inputs.INPUTS", history):
                with self.assertRaisesRegex(ValueError, "gas extension overlaps"):
                    assemble(source, root / "package", dates, "protocol")
            self.assertFalse((root / "package").exists())

    def test_tape_uses_highest_session_versions_and_requires_previous_session(self):
        dates = pd.date_range("2027-03-27", periods=2)
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "continuous").mkdir()
            output = root / "output"
            output.mkdir()
            with ZipFile(root / "continuous.zip", "w") as archive:
                archive.writestr("trades_20270327.1", b"earlier")
                archive.writestr("202703/trades_20270328.1", b"next")
            with ZipFile(root / "continuous/revisions.zip", "w") as archive:
                archive.writestr("trades_20270327.2", b"latest")
            with patch("experiments.pilot_replay_inputs.read_tape") as read:
                reasons, provenance = continuous_evidence(root, output, dates)
            self.assertIn("2027-03-26", reasons[dates[0]])
            self.assertNotIn(dates[1], reasons)
            self.assertEqual(read.call_args.kwargs["prior_session"], "trades_20270327.2")
            self.assertEqual(provenance["2027-03-27"]["sources"], ["continuous/revisions.zip!trades_20270327.2"])
            with ZipFile(output / "continuous.zip") as archive:
                self.assertEqual(archive.read("trades_20270327.2"), b"latest")
            with ZipFile(root / "continuous/conflict.zip", "w") as archive:
                archive.writestr("trades_20270327.2", b"conflict")
            with self.assertRaisesRegex(ValueError, "conflicting continuous tape at version 2"):
                continuous_evidence(root, output, dates)

    def test_capacity_capture_manifest_must_match_exact_quotes(self):
        dates = pd.date_range("2027-03-28", periods=1)
        with TemporaryDirectory() as work:
            root = Path(work)
            forecast = root / "forecast"
            forecast.mkdir()
            (forecast / "screen.json").write_text("{}", encoding="utf-8")
            (forecast / "intervals.csv").write_text("delivery_utc\n", encoding="utf-8")
            (forecast / "capture-manifest.json").write_text(json.dumps({"exports_sha256": {}}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "differs from its capture manifest"):
                reserve_evidence(root, root / "staged", dates)

    def test_capacity_clearing_must_match_every_quarter_and_direction_of_this_day(self):
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(pd.Timestamp("2027-03-28").date()))
        results = pd.MultiIndex.from_product([timeline, ("up", "down")],
                                             names=["delivery_utc", "direction"]).to_frame(index=False).assign(matched=True)
        self.assertTrue(complete_clearing(results, timeline))
        self.assertFalse(complete_clearing(results.assign(delivery_utc=results.delivery_utc + DAY), timeline))
        self.assertFalse(complete_clearing(results.assign(direction="up"), timeline))
        self.assertFalse(complete_clearing(results.assign(matched=False), timeline))

    def test_guard_runs_before_reading_sources_or_verifying_the_protocol(self):
        with patch("experiments.pilot_replay_inputs.pd.Timestamp.now", return_value=pd.Timestamp("2027-05-31T21:59:59Z")), \
                patch("experiments.pilot_replay_inputs.protocol") as check, \
                patch("experiments.pilot_replay_inputs.assemble") as collect, \
                patch("experiments.pilot_replay_inputs.verify") as validate, \
                patch("experiments.pilot_replay_inputs.require_local_execution"):
            for args in (["--source", "missing"], ["--verify"]):
                with self.assertRaisesRegex(SystemExit, "2"):
                    main([*args, "--output", MANIFEST])
            check.assert_not_called()
            collect.assert_not_called()
            validate.assert_not_called()
