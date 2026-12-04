import json
import unittest
from datetime import date, timedelta
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.balancing import CAPACITY_PRICES
from bess_optimizer.fundamental_history import FUNDAMENTALS
from bess_optimizer.market import Market
from experiments.capacity_gate_evidence import capacity_gate
from experiments.pilot_capacity_forecast import PROVENANCE, issue, source_inputs, verify


class FixtureFit:
    def predict(self, rows, _):
        baseline = (rows["demand_d1"] + rows["reserve_price_3d"].fillna(0.)
                    + rows["ida1_known_spread"].fillna(0.))
        return baseline.to_numpy()[:, None] + np.arange(9)


class OperatorCapacityForecastTest(unittest.TestCase):
    day = date(2027, 3, 28)
    gate = capacity_gate(day)
    before = gate - pd.Timedelta(minutes=2)
    lag = day - timedelta(days=3)

    def source_fixture(self):
        da = Market.DAY_AHEAD
        prices = pd.DataFrame([{"delivery_utc": q, "market": da.value, "status": "cleared", "duration_minutes": 15,
                                "price_eur_mwh": 20., "volume_report_issued_at": da.auction_gate(day) + timedelta(minutes=10)}
                               for day in (self.lag, self.day) for q in da.periods(day)])
        hours = pd.DatetimeIndex(da.periods(self.day)).floor("h").unique()
        funds = pd.DataFrame([{"delivery_hour_utc": q, "received_utc": self.before - pd.Timedelta(minutes=3),
                               "indicator": name, "value": 10.} for q in hours for name in FUNDAMENTALS])
        seen = self.before - pd.Timedelta(minutes=2)
        capacity = pd.DataFrame([{"delivery_utc": q, "received_utc": seen, "indicator": name, "value": 7.}
                                 for q in da.periods(self.lag) for name in CAPACITY_PRICES])
        return prices, funds, capacity

    def args(self, root):
        return SimpleNamespace(date=self.day, archive=root / "issued", model=root / "fit.json",
                               omie_receipts=root / "omie", fundamental_receipts=root / "forecasts",
                               afrr_receipts=root / "afrr")

    def test_selects_only_relevant_source_dates_and_stores_observation_evidence(self):
        prices, funds, capacity = self.source_fixture()
        checked = self.before + pd.Timedelta(seconds=1)
        args = self.args(Path("fixture"))
        with patch("experiments.pilot_capacity_forecast.observed_auctions", return_value=(prices, {"earlier": "x"})) as auction, \
                patch("experiments.pilot_capacity_forecast.fundamental_rows", return_value=(funds, {"day\\one": "y"})) as f, \
                patch("experiments.pilot_capacity_forecast.afrr_rows", side_effect=lambda *a, **_: (
                    (capacity, {"capacity/three": "z", "activation/three": "not-used"}) if a[1] == self.lag
                    else (capacity.iloc[:0], {}))) as reserve:
            inputs = source_inputs(self.day, args, self.before, checked)
        requested = auction.call_args.args[1]
        self.assertEqual(len(requested), 16)
        self.assertEqual(requested[-2:], [(self.day, Market.DAY_AHEAD), (self.day, Market.IDA1)])
        self.assertEqual(f.call_args.kwargs["before"], self.before)
        self.assertEqual([call.args[1:3] for call in reserve.call_args_list],
                         [(self.day - timedelta(days=7),) * 2, (self.lag,) * 2])
        self.assertTrue(all(call.args[-1] == self.before for call in reserve.call_args_list))
        self.assertTrue(all(call.kwargs["kinds"] == ("capacity",) for call in reserve.call_args_list))
        evidence = pd.read_csv(BytesIO(inputs["auctions"]))[PROVENANCE].dropna()
        evidence = json.loads(evidence.iat[0])
        self.assertEqual(evidence["fundamental_receipts"], {"day/one": "y"})
        self.assertEqual(evidence["afrr_capacity_receipts"], {"capacity/three": "z"})

    def test_raw_receipt_reconstruction_checks_the_locked_capture(self):
        prices, funds, capacity = self.source_fixture()
        fits = dict.fromkeys(CAPACITY_PRICES, FixtureFit())
        with TemporaryDirectory() as work:
            args = self.args(Path(work))
            with patch("experiments.pilot_capacity_forecast.verify_model", return_value=({}, "b" * 64)), \
                    patch("experiments.pilot_capacity_forecast.restore_fits", return_value=fits), \
                    patch("experiments.pilot_capacity_forecast.observed_auctions", side_effect=lambda *a: (prices.copy(), {"auction": "x"})), \
                    patch("experiments.pilot_capacity_forecast.fundamental_rows", return_value=(funds, {"fundamental": "y"})), \
                    patch("experiments.pilot_capacity_forecast.afrr_rows", side_effect=lambda *a, **_: (
                        capacity if a[1] == self.lag else capacity.iloc[:0], {})):
                receipt, target = issue(args, clock=lambda: self.before)
                self.assertEqual(receipt["received_utc"], self.before.isoformat())
                with ZipFile(target) as payload:
                    quote = pd.read_csv(BytesIO(payload.read("quotes.csv")))
                self.assertTrue(quote["afrr_reserve_up_price_q01"].eq(17.).all())
                self.assertEqual(verify(args, clock=lambda: self.gate)["verified_quarters"], 92)
                prices.loc[0, "price_eur_mwh"] += 1.
                with self.assertRaisesRegex(ValueError, "cannot reproduce"):
                    verify(args, clock=lambda: self.gate)

    def test_expired_gate_reads_no_model_or_receipts(self):
        with patch("experiments.pilot_capacity_forecast.verify_model") as model, \
                patch("experiments.pilot_capacity_forecast.source_inputs") as sources:
            with self.assertRaisesRegex(ValueError, "strictly before"):
                issue(self.args(Path("unused")), clock=lambda: self.gate)
            model.assert_not_called()
            sources.assert_not_called()
