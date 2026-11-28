import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bess_optimizer import dashboard_cli


class DashboardCliTest(unittest.TestCase):
    def test_launches_packaged_app_in_the_selected_workspace(self):
        with tempfile.TemporaryDirectory(prefix="Battery Results ") as folder:
            workspace = Path(folder).resolve()
            with patch.object(dashboard_cli, "find_spec", return_value=object()), patch.object(
                dashboard_cli.subprocess, "call", return_value=17,
            ) as launch:
                code = dashboard_cli.main(["--workspace", folder, "--port", "8507"])
        self.assertEqual(code, 17)
        command, = launch.call_args.args
        self.assertEqual(command[:4], [sys.executable, "-m", "streamlit", "run"])
        self.assertEqual(Path(command[4]), Path(dashboard_cli.__file__).resolve().with_name("dashboard.py"))
        self.assertIn("--server.address=127.0.0.1", command)
        self.assertIn("--server.port=8507", command)
        self.assertEqual(launch.call_args.kwargs["cwd"], workspace)
        self.assertEqual(launch.call_args.kwargs["env"]["BESS_WORKSPACE"], str(workspace))

    def test_validation_errors_do_not_start_the_dashboard(self):
        cases = ((["--port", "65536"], "port must be between"), ([], "analysis extra"))
        with patch.object(dashboard_cli, "find_spec", return_value=None), patch.object(dashboard_cli.subprocess, "call") as launch:
            for args, message in cases:
                stderr = io.StringIO()
                with self.subTest(args=args), contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                    dashboard_cli.main(args)
                self.assertEqual(error.exception.code, 2)
                self.assertIn(message, stderr.getvalue())
        launch.assert_not_called()


class DashboardViewTest(unittest.TestCase):
    def test_reserve_results_are_available_without_a_balancing_forecast(self):
        from bess_optimizer import dashboard

        with tempfile.TemporaryDirectory(prefix="Battery Results ") as folder, patch.object(
            dashboard, "ROOT", Path(folder),
        ), patch.object(dashboard.st, "info"), patch.object(dashboard, "reserve_planning_study") as show_results:
            dashboard.balancing_screen()
        show_results.assert_called_once_with()
