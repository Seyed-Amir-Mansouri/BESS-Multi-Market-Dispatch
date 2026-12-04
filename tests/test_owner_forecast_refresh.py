import json
import socket
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.forecast import Forecast
from bess_optimizer.pilot.backtest_dashboard import saved_report_label
from bess_optimizer.pilot.backtest_errors import BacktestError
from bess_optimizer.pilot.backtest_inputs import BacktestRequest
from bess_optimizer.pilot.forecast_models import BUNDLE_SCHEMA, MANIFEST, ModelBundle
from bess_optimizer.pilot.forecast_refresh import RefreshRequest, SIGNAL_NAMES, missing_ranges, signal_archive, signal_periods
from bess_optimizer.pilot.launcher import available_port, open_when_ready


class OwnerForecastRefreshTest(unittest.TestCase):
    def test_only_missing_indicator_dates_are_requested(self):
        first, last = date(2026, 7, 30), date(2026, 7, 31)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "esios.csv"
            frames = [pd.Series(10., index=signal_periods(first, name), name=name) for name in SIGNAL_NAMES["esios"]]
            pd.concat(frames, axis=1, sort=True).rename_axis("delivery_utc").to_csv(path)
            request = RefreshRequest(first, last, 28, False, True, {"esios": path})

            def provider(token, name, indicator, start, end, cache, refresh):
                return [{"delivery_utc": stamp, "indicator": name, "value": 20.} for stamp in signal_periods(start, name)]

            with patch.dict("os.environ", {"ESIOS_API_KEY": "test-key"}), patch(
                    "bess_optimizer.pilot.forecast_refresh.esios_series", side_effect=provider) as fetch:
                updated, ready = signal_archive(request, None, [first, last], root, [], "esios")
                self.assertEqual(fetch.call_count, len(SIGNAL_NAMES["esios"]))
                self.assertTrue(all(call.args[3:5] == (last, last) for call in fetch.call_args_list))
                self.assertTrue(all(days == {first, last} for days in ready.values()))
                saved = root / "saved"
                saved.mkdir()
                updated.rename_axis("delivery_utc").to_csv(saved / "esios.csv")
                fetch.reset_mock()
                signal_archive(request, saved, [first, last], root, [], "esios")
                fetch.assert_not_called()
        self.assertEqual(missing_ranges([last, date(2026, 8, 1)], monthly=True),
                         [[last, last], [date(2026, 8, 1), date(2026, 8, 1)]])

    def test_saved_booster_round_trips_and_rejects_changed_fit_inputs(self):
        train = pd.DataFrame({"date": pd.to_datetime(["2026-07-14"] * 4), "feature": [0., 1., 2., 3.]})
        calibration = train.assign(date=pd.Timestamp("2026-07-15"))
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            learner = lgb.train({"verbosity": -1, "num_threads": 1, "min_data_in_leaf": 1},
                                lgb.Dataset(train[["feature"]], label=[0., 1., 3., 5.]), num_boost_round=3)
            fitted = Forecast([learner], ["feature"], np.array([.5]), np.empty((0, 96)), False)
            writer = ModelBundle(root, create=True)
            writer.obtain("DA", train, calibration, list(train.columns), lambda: fitted)
            manifest = {
                "schema": BUNDLE_SCHEMA, "models": writer.files, "history_start": "2026-02-01",
                "train_end": "2026-06-30", "calibration_end": "2026-07-16", "first_delivery_date": "2026-07-17",
            }
            (root / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")
            model = ModelBundle(root)
            with patch.object(self, "fail", side_effect=AssertionError("Saved forecast unexpectedly refitted")) as no_refit:
                loaded = model.obtain("DA", train, calibration, list(train.columns), no_refit)
            np.testing.assert_array_equal(fitted.predict(train, calibration), loaded.predict(train, calibration))
            with self.assertRaisesRegex(BacktestError, "training inputs differ"):
                model.obtain("DA", train.assign(feature=100.), calibration, list(train.columns), lambda: fitted)
            request = {"version": 1, "asset_name": "Example", "scope": "day_ahead", "start": "2026-07-16",
                       "end": "2026-07-18", "forecast_version": str(root), "inputs": None,
                       "battery": {}, "costs": {}, "auction": {}}
            with self.assertRaisesRegex(BacktestError, "uses data from this backtest"):
                BacktestRequest.parse(request, root)
            parsed = BacktestRequest.parse({**request, "start": "2026-07-18"}, root)
            self.assertEqual(parsed.calibration_end, date(2026, 7, 16))

    def test_examples_have_market_names_and_readable_dates(self):
        request = {"asset_name": "Verification battery", "scope": "all_markets",
                   "start": "2026-07-23", "end": "2026-07-24"}
        self.assertEqual(saved_report_label(request, example=True), "All markets · 23–24 July 2026")

    def test_launcher_opens_browser_only_after_health_check(self):
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            taken = listener.getsockname()[1]
            self.assertNotEqual(available_port(taken), taken)
        with patch("bess_optimizer.pilot.launcher.subprocess.Popen") as spawn, patch(
                "bess_optimizer.pilot.launcher.build_opener") as opener, patch(
                "bess_optimizer.pilot.launcher.webbrowser.open", return_value=True) as browser:
            server = spawn.return_value.__enter__.return_value
            server.poll.return_value = None
            server.wait.return_value = 0
            health = opener.return_value.open.return_value.__enter__.return_value
            health.status = 200
            health.read.return_value = b"ok"
            self.assertEqual(open_when_ready(["streamlit"], 8502), 0)
            opener.return_value.open.assert_called_once_with("http://127.0.0.1:8502/_stcore/health", timeout=1)
            browser.assert_called_once_with("http://127.0.0.1:8502/")


if __name__ == "__main__":
    unittest.main()
