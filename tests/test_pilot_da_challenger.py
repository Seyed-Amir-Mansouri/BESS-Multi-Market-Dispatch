import json
import unittest
from datetime import date, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from bess_optimizer.pilot.schedule import read_schedule
from experiments.forward_prospective import SELECTION
from experiments.pilot_da_challenger import compare
from experiments.pilot_da_prices import CASH_SCREEN_INPUTS


class PilotDayAheadChallengerTest(unittest.TestCase):
    day = date(2026, 10, 25)
    gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day)).tz_convert("UTC")

    def fixture(self, root, scenario_price):
        forecasts = root / "forecasts"
        forecasts.mkdir()
        issued = self.gate - pd.Timedelta(minutes=2)
        first = pd.DatetimeIndex(Market.DAY_AHEAD.periods(self.day))
        following = pd.DatetimeIndex(Market.DAY_AHEAD.periods(self.day + timedelta(days=1)))
        prices = forecasts / "forecasts.csv"
        pd.DataFrame({"delivery_utc": first.append(following), "received_utc": issued,
                      "price_eur_mwh": np.r_[np.full(len(first), 20), np.full(len(following), 80)]}).to_csv(prices, index=False)
        cash = forecasts / CASH_SCREEN_INPUTS
        cash.write_text(json.dumps({"schema": 1, "kind": "frozen_day_ahead_cash_inputs", "delivery_date": str(self.day),
                                   "delivery_utc": first.map(pd.Timestamp.isoformat).tolist(),
                                   "first_day_forward_prices_eur_mwh": [100.] * len(first),
                                   "scenario_prices_eur_mwh": [[scenario_price] * len(first)] * 32}))
        evidence = {"schema": 1, "kind": "frozen_day_ahead_control_prices", "delivery_date": str(self.day),
                    "input_snapshot_utc": (issued - pd.Timedelta(seconds=1)).isoformat(), "received_utc": issued.isoformat(),
                    "gate_utc": self.gate.isoformat(), "lookahead_days": 2, "historical_rehearsal": True,
                    "first_day_intervals": len(first), "forecast_intervals": len(first) + len(following),
                    "forecasts_sha256": sha256(prices.read_bytes()).hexdigest(),
                    "cash_screen_inputs_sha256": sha256(cash.read_bytes()).hexdigest(),
                    "inputs": {"selection_sha256": sha256(SELECTION.read_bytes()).hexdigest()}}
        (forecasts / "evidence.json").write_text(json.dumps(evidence))
        asset = root / "asset.json"
        asset.write_text(json.dumps({"battery": {"import_mw": 2., "export_mw": 2., "usable_mwh": 4., "terminal_soc_mwh": 2.,
                                                  "charge_efficiency": 1., "discharge_efficiency": 1.},
                                     "costs": {"wear_eur_mwh_discharged": 0.}}))
        return SimpleNamespace(forecast_package=forecasts, asset_config=asset, opening_soc_mwh=2., output=root / "comparison",
                               as_of=issued.isoformat(), max_forecast_age_hours=24., solver="highs")

    def test_paired_schedule_uses_the_frozen_tail_with_shared_site_constraints(self):
        for scenario_price, selected in ((100., "aligned-plan.json"), (-100., "control-plan.json")):
            with self.subTest(scenario_price=scenario_price), TemporaryDirectory() as work:
                args = self.fixture(Path(work), scenario_price)
                result = compare(args)
                self.assertEqual(result["challenger_plan"], selected)
                self.assertEqual(result["scenario_budget_eur"], 50.)
                self.assertEqual(result["cash_scenario_count"], 32)
                self.assertEqual(result["forward_shift_eur_mwh"], -80.)
                self.assertAlmostEqual(result["aligned_relative_cash_tail_eur"], 4. * scenario_price)
                self.assertEqual(result["opening_soc_mwh"], 2.)
                self.assertEqual(result["second_day_terminal_soc_mwh"], 2.)
                self.assertEqual([body["first_day_closing_soc_mwh"] for body in result["plans"].values()], [4., 0.])
                for plan in result["plans"].values():
                    payload = (args.output / plan["file"]).read_bytes()
                    self.assertEqual(sha256(payload).hexdigest(), plan["sha256"])
                    self.assertEqual(len(read_schedule(json.loads(payload))), 100)

    def test_late_or_altered_scenarios_cannot_publish(self):
        with TemporaryDirectory() as work:
            args = self.fixture(Path(work), 100.)
            args.as_of = self.gate.isoformat()
            with self.assertRaisesRegex(ValueError, "available before the day-ahead gate"):
                compare(args)
            args.as_of = (self.gate - pd.Timedelta(minutes=2)).isoformat()
            path = args.forecast_package / CASH_SCREEN_INPUTS
            path.write_bytes(path.read_bytes() + b"\n")
            with self.assertRaisesRegex(ValueError, "differ from their issuance hashes"):
                compare(args)
            self.assertFalse(args.output.exists())

    def test_publication_retries_once_only_while_the_live_gate_is_open(self):
        rename = Path.rename
        for closes_during_retry in (False, True):
            with self.subTest(closes_during_retry=closes_during_retry), TemporaryDirectory() as work:
                args = self.fixture(Path(work), 100.)
                snapshot = pd.Timestamp(args.as_of)
                args.as_of = None
                evidence = args.forecast_package / "evidence.json"
                report = json.loads(evidence.read_bytes())
                evidence.write_text(json.dumps({**report, "historical_rehearsal": False}))
                readings = iter((snapshot, snapshot, self.gate if closes_during_retry else snapshot))
                attempts = []

                def transient_error(source, target):
                    attempts.append(target)
                    if len(attempts) == 1:
                        raise PermissionError("fixture lock on new directory")
                    return rename(source, target)

                with patch.object(Path, "rename", transient_error), patch("experiments.pilot_da_challenger.sleep"):
                    if closes_during_retry:
                        with self.assertRaisesRegex(ValueError, "missed the gate"):
                            compare(args, clock=lambda: next(readings))
                    else:
                        self.assertEqual(compare(args, clock=lambda: next(readings))["challenger_plan"], "aligned-plan.json")
                self.assertEqual(len(attempts), 1 if closes_during_retry else 2)
                self.assertEqual(args.output.exists(), not closes_during_retry)


if __name__ == "__main__":
    unittest.main()
