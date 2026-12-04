import subprocess
import sys
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.forecast import Forecast, QUANTILES
from bess_optimizer.market import Market
from experiments.forecast_calibration_prepare import simulate_da, verify_control
from experiments.forecast_calibration_study import select_stages
from experiments.forecast_calibration_report import collect, summary


class ZeroPredictor:
    def predict(self, frame, *, num_threads):
        return np.zeros(len(frame))


class ForecastCalibrationStudyTest(unittest.TestCase):
    def test_recent_offsets_do_not_use_the_decision_days_own_prices(self):
        history = []
        for day in pd.date_range("2026-06-01", "2026-06-20"):
            history.append(pd.DataFrame({"date": day, "price_eur_mwh": 20.,
                "known_at": pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date())) + pd.Timedelta(minutes=30)}, index=range(96)))
        calibration = pd.concat(history, ignore_index=True)
        test = pd.DataFrame({"date": pd.Timestamp("2026-06-21"), "price_eur_mwh": 1000.,
                             "known_at": pd.Timestamp("2026-06-20T13:00Z")}, index=range(96))
        forecast = Forecast([ZeroPredictor()] * len(QUANTILES), [], np.zeros(len(QUANTILES)), np.empty((0, 96)), False)
        first = forecast.predict(test, calibration, update_offsets=True)
        changed = forecast.predict(test.assign(price_eur_mwh=-1000.), calibration, update_offsets=True)
        np.testing.assert_array_equal(first, changed)
        np.testing.assert_allclose(first[:, 4], 17.)

    def test_a_result_published_at_the_gate_is_excluded(self):
        day = pd.Timestamp("2026-06-21")
        gate = pd.Timestamp(Market.DAY_AHEAD.auction_gate(day.date()))
        history = pd.DataFrame({"date": np.repeat(pd.date_range("2026-06-01", periods=20), 96),
            "price_eur_mwh": 20., "known_at": gate - pd.Timedelta(days=1)})
        late = history.date.eq(pd.Timestamp("2026-06-20"))
        history.loc[late, "known_at"] = gate
        history.loc[late, "price_eur_mwh"] = 10000.
        test = pd.DataFrame({"date": day, "price_eur_mwh": 1000., "known_at": gate}, index=range(96))
        forecast = Forecast([ZeroPredictor()] * len(QUANTILES), [], np.zeros(len(QUANTILES)), np.empty((0, 96)), False)
        first = forecast.predict(test, history, update_offsets=True)
        changed = forecast.predict(test, history.loc[~late], update_offsets=True)
        np.testing.assert_array_equal(first, changed)

    def test_single_market_calibration_leaves_other_stages_fixed(self):
        fixed = {market: object() for market in (Market.IDA1, Market.IDA2, Market.IDA3)}
        recent = {market: object() for market in fixed}
        selected = select_stages({"current": fixed, "recent": recent}, ["IDA2"])
        self.assertIs(selected[Market.IDA1], fixed[Market.IDA1])
        self.assertIs(selected[Market.IDA2], recent[Market.IDA2])
        self.assertIs(selected[Market.IDA3], fixed[Market.IDA3])

    def test_two_day_dispatch_preserves_matched_handoff_and_numeric_charges(self):
        day = pd.Timestamp("2026-07-01")
        timeline = pd.DatetimeIndex([*Market.DAY_AHEAD.periods(day.date()),
                                     *Market.DAY_AHEAD.periods((day + pd.Timedelta(days=1)).date())])
        planning = pd.DataFrame({"date": [day] * 96 + [day + pd.Timedelta(days=1)] * 96,
                                 "delivery_utc": timeline, "duration_minutes": 15, "price_eur_mwh": 50.})
        template = planning.iloc[:96].copy()
        battery = Battery(import_mw=4., export_mw=4., usable_mwh=2., initial_soc_mwh=1., charge_efficiency=1., discharge_efficiency=1.)
        result = simulate_da(planning, np.full((192, 9), 50.), np.full(192, 60.), template,
                             battery, TradingCosts(import_eur_mwh=1.), .05, make_solver("highs"),
                             day, day, opening=1., closing=.5)
        self.assertAlmostEqual(result.soc_mwh.iat[-1], .5)
        self.assertTrue(pd.api.types.is_numeric_dtype(result.grid_charge_eur))
        self.assertTrue(pd.api.types.is_numeric_dtype(result.energy_tax_eur))
        verify_control(result, result.copy())
        with self.assertRaisesRegex(ValueError, "soc_mwh"):
            verify_control(result.assign(soc_mwh=result.soc_mwh + .1), result)

    def test_local_execution_guard_rejects_network_events_without_sending_packets(self):
        code = ("import sys; from experiments.forecast_calibration_prepare import require_local_execution; "
                "require_local_execution(); sys.audit('socket.connect', None, ('example.invalid', 443))")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Network I/O is disabled", result.stderr)

    def report_rows(self):
        rows = []
        for variant, profits in (("current", [100., -20.]), ("da_recent", [102., -19.])):
            for date, net in zip(("2026-07-01", "2026-07-02"), profits):
                rows.append({"date": date, "variant": variant, "export_first": False, "mode": "auctions",
                    "net_eur": net, "cash_DA": net, "verified": True, "opening_soc_mwh": 20., "closing_soc_mwh": 20.,
                    "published_control_eur": 1., "corrective_mwh": 0., "seconds": 1.,
                    "auction_turnover_mwh": 0., "discharged_mwh": 0.})
        return pd.DataFrame(rows)

    def test_profit_comparison_uses_the_paired_local_control(self):
        result = summary(self.report_rows())
        candidate = result.loc[result.variant.eq("da_recent")].iloc[0]
        self.assertAlmostEqual(candidate.gain_eur, 3.)
        self.assertAlmostEqual(candidate.gain_percent, 3.75)
        self.assertAlmostEqual(candidate.published_control_eur, 2.)

    def test_combined_window_cannot_hide_a_difference_in_boundary_inventory(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            block = root / "auctions" / "july"
            block.mkdir(parents=True)
            data = self.report_rows()
            data.loc[data.variant.eq("da_recent") & data.date.eq("2026-07-02"), "closing_soc_mwh"] = 21.
            data.to_csv(block / "daily.csv", index=False)
            (block / "manifest.json").write_text(json.dumps({"start": "2026-07-01", "end": "2026-07-02", "code": {}}))
            with patch("experiments.forecast_calibration_report.ROOT", root), patch(
                    "experiments.forecast_calibration_report.VARIANTS", {"current": [], "da_recent": ["DA"]}):
                with self.assertRaisesRegex(ValueError, "boundary inventory"):
                    collect("auctions", "2026-07-01", "2026-07-02")


if __name__ == "__main__":
    unittest.main()
