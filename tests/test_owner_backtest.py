import json
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.five_market_benchmark import BenchmarkSolution
from bess_optimizer.market import Market
from bess_optimizer.pilot.backtest_dashboard import metric_interval, money
from bess_optimizer.pilot.backtest_errors import BacktestError, describe_error
from bess_optimizer.pilot.backtest_inputs import BacktestRequest, calendar_window, downloaded_inputs, eligible_windows
from bess_optimizer.pilot.backtest_markets import TradeSessions
from bess_optimizer.pilot.backtest_run import cash_screened_dispatch, hindsight_cash, portfolio_metrics


class OwnerBacktestTest(unittest.TestCase):
    def test_continuous_archive_requires_both_sessions_and_rejects_conflicting_copies(self):
        day = pd.Timestamp("2026-07-18")
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with ZipFile(root / "trades_202607.zip", "w") as archive:
                archive.writestr("trades_20260717.1", "previous")
                archive.writestr("trades_20260718.1", "current")
            sessions = TradeSessions(root)
            self.assertTrue(sessions.available(day))
            self.assertFalse(sessions.available(day + timedelta(days=1)))
            with sessions.open(day) as contents:
                self.assertEqual(contents.read(), b"current")
            with ZipFile(root / "trades_other.zip", "w") as archive:
                archive.writestr("trades_20260718.1", "conflict")
            with self.assertRaises(BacktestError) as error:
                TradeSessions(root)
            self.assertIn("one official copy", describe_error(error.exception)[1])

    def test_summary_displays_complete_euro_range_and_collapses_identical_percentages(self):
        self.assertEqual(metric_interval(3274.13, 3275.62, money), "€3,274.13 to €3,275.62")
        self.assertEqual(metric_interval(68.1905, 68.2217, lambda n: f"{n:.1f}%"), "68.2%")

    def test_delivery_calendar_uses_clock_change_and_last_auction_products(self):
        first = date(2026, 10, 25)
        next_day = first + timedelta(days=1)
        auctions = []
        for day in (first, next_day):
            for market in Market:
                for period in market.eligible_periods(day).values():
                    auctions.append({"market": market.value, "delivery_utc": period, "duration_minutes": 15,
                                     "price_eur_mwh": 50., "status": "cleared", "cleared_buy_mw": 200.,
                                     "cleared_sell_mw": 190., "volume_report_issued_at": market.auction_gate(day).isoformat()})
        observed = pd.DataFrame(auctions)
        stamps = [stamp for day in (first, next_day) for stamp in Market.DAY_AHEAD.periods(day)]
        signal = pd.DataFrame(dict.fromkeys(("demand_d1", "wind_d1", "solar_d1", "imbalance_up", "imbalance_down"), 25.),
                              index=pd.DatetimeIndex(stamps, name="delivery_utc")).reset_index()
        self.assertEqual(len(Market.DAY_AHEAD.periods(first)), 100)
        data = calendar_window(observed, signal, "four_auctions")
        self.assertEqual(eligible_windows(data).to_dict("records"), [{"From": first, "Through": first, "Days": 1}])
        ida = observed.index[observed.market.eq("IDA3")][0]
        observed.loc[ida, ["status", "price_eur_mwh"]] = ["cancelled", float("nan")]
        self.assertTrue(calendar_window(observed, signal, "four_auctions").IDA3.iloc[0])
        self.assertTrue(eligible_windows(calendar_window(observed.drop(ida), signal, "four_auctions")).empty)
        missing_buffer = signal.loc[signal.delivery_utc.ne(Market.DAY_AHEAD.periods(next_day)[0])]
        self.assertTrue(eligible_windows(calendar_window(observed, missing_buffer, "four_auctions")).empty)

    def test_dashboard_exports_assisted_request_without_a_saved_schedule(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), "--workspace", str(root)]):
                app.run()
                fields = {widget.label: widget for widget in app.number_input}
                fields["Usable energy (MWh)"].set_value(8.)
                fields["Maximum charging power (MW)"].set_value(4.)
                fields["Maximum discharging power (MW)"].set_value(3.)
                next(button for button in app.button if button.label == "Prepare request for review").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(any("New backtest" in title.value for title in app.header))
            payload = app.session_state["owner_request_payload"]
            request = BacktestRequest.parse(json.loads(json.dumps(payload)), root)
            self.assertEqual((request.battery.usable_mwh, request.battery.import_mw, request.battery.export_mw), (8., 4., 3.))
            self.assertEqual(request.planning_end, request.end + timedelta(days=1))
            self.assertTrue(request.inputs["auctions"].is_absolute())

    def test_market_picker_explains_the_missing_optional_archive(self):
        with TemporaryDirectory() as temporary:
            dashboard = Path(__file__).resolve().parents[1] / "bess_optimizer/pilot/dashboard.py"
            app = AppTest.from_file(str(dashboard), default_timeout=20)
            with patch.object(sys, "argv", [str(dashboard), "--workspace", temporary]):
                app.run()
                scope = next(field for field in app.selectbox if field.label == "Markets to replay")
                self.assertEqual(len(scope.options), 5)
                scope.set_value("all_markets").run()
                self.assertTrue(any("ESIOS offer curves" in field.label for field in app.text_input))
                next(field for field in app.text_input if field.label.startswith("OMIE trade ZIP")).set_value("")
                next(button for button in app.button if button.label == "Run backtest").click().run()
            self.assertFalse(app.exception)
            self.assertIn("Continuous intraday needs a trade archive", app.error[0].value)
            self.assertTrue(any("OMIE trades ZIP" in info.value for info in app.info))

    def test_downloads_start_at_training_and_include_following_day(self):
        settings = {"version": 1, "asset_name": "Example", "scope": "day_ahead", "history_start": "2026-02-01",
                    "train_end": "2026-05-31", "start": "2026-07-18", "end": "2026-07-19",
                    "battery": {}, "costs": {}, "auction": {}, "inputs": None}
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            request = BacktestRequest.parse(settings, root)
            with patch.dict("os.environ", {"ESIOS_API_KEY": "test-key"}), patch(
                    "bess_optimizer.pilot.backtest_inputs.subprocess.run") as download:
                download.return_value.returncode = 0
                paths = downloaded_inputs(request, root)
                commands = [call.args[0] for call in download.call_args_list]
                self.assertEqual([command[2] for command in commands], ["bess_optimizer.omie", "bess_optimizer.fundamentals"])
                self.assertTrue(all(command[3:7] == ["--start", "2026-02-01", "--end", "2026-07-20"] for command in commands))
                self.assertEqual(paths["gas"].name, "mibgas_2026-02-01_2026-07-20.csv")
                for path in paths.values():
                    path.touch()
                download.reset_mock()
                self.assertEqual(downloaded_inputs(request, root), paths)
                download.assert_not_called()
                downloaded_inputs(request, root, refresh=True)
                self.assertTrue(all("--refresh" in call.args[0] for call in download.call_args_list))

    def test_capture_is_bounded_against_a_timed_hindsight_solve(self):
        rows = pd.DataFrame({"strategy_eur": [100., -50.], "reference_eur": [120., 5.], "reference_upper_eur": [160., 5.]})
        metrics = portfolio_metrics(rows)
        self.assertAlmostEqual(metrics["capture_pct"], 100 * 50 / 165)
        self.assertEqual(metrics["capture_upper_pct"], 40.)
        self.assertEqual(metrics["gap_eur"], 75.)
        self.assertEqual(metrics["worst_10pct_daily_mean_eur"], -50.)
        self.assertEqual(metrics["loss_days"], 1)

    def test_reference_floor_preserves_verified_cash_and_full_bound(self):
        day = pd.Timestamp("2026-07-23")
        primary = BenchmarkSolution(30., 100., market_cash={"DA": 30.})
        strategy = {"DA": 60., "Continuous": -5.}
        self.assertEqual(hindsight_cash(primary, strategy, day), (strategy, 100., "Audited strategy schedule"))
        restricted = BenchmarkSolution(75., 80., market_cash={"DA": 65., "IDA1": 10.})
        self.assertEqual(hindsight_cash(primary, strategy, day, restricted),
                         (restricted.market_cash, 100., "Hindsight with continuous orders switched off"))
        with self.assertRaisesRegex(RuntimeError, "excludes a verified schedule"):
            hindsight_cash(primary, {"DA": 110.}, day)

    def test_settlement_prices_cannot_change_cash_screen_dispatch(self):
        day = pd.Timestamp("2026-07-18")
        dates = [day, day + timedelta(days=1)]
        timeline = [stamp for date in dates for stamp in Market.DAY_AHEAD.periods(date.date())]
        # A profitable forecast spread makes the same decision settle to different cash.
        predicted = np.tile(np.r_[np.full(48, 10.), np.full(48, 100.)], 2)
        planning = pd.DataFrame({"date": np.repeat(dates, 96), "delivery_utc": timeline, "duration_minutes": 15,
                                 "quarter": np.tile(np.arange(96), 2), "price_eur_mwh": predicted})
        class ScenarioModel:
            def scenarios(self, quantiles, quarters, count, seed):
                return np.tile(quantiles[:, 4], (count, 1))

        fitted = ScenarioModel()
        asset = Battery(4., 3., 8., 3., terminal_soc_mwh=4.)
        solver = make_solver("highs")
        quantiles = np.tile(predicted[:, None], (1, 9))

        def replay(data):
            return next(cash_screened_dispatch(data, quantiles, predicted, fitted, asset, TradingCosts(), 0., solver, day))[1]

        before = replay(planning)
        after = replay(planning.assign(price_eur_mwh=-planning.price_eur_mwh))
        np.testing.assert_array_equal(before.scheduled_mwh, after.scheduled_mwh)
        self.assertAlmostEqual(after.soc_mwh.iat[-1], 4.)
        self.assertNotAlmostEqual(before.net_eur.sum(), after.net_eur.sum())


if __name__ == "__main__":
    unittest.main()
