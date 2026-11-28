"""Launch the installed dashboard with a local workspace for backtests."""

import argparse
import os
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd(), help="Folder containing the data and runs directories")
    parser.add_argument("--port", type=int, default=8501, help="Local dashboard port")
    args = parser.parse_args(argv)
    workspace = args.workspace.expanduser().resolve()
    if not workspace.is_dir():
        parser.error(f"Workspace directory does not exist: {workspace}")
    if not 1 <= args.port <= 65535:
        parser.error("The port must be between 1 and 65535")
    if find_spec("streamlit") is None:
        parser.error("Install bess-optimizer with the analysis extra to open the dashboard")
    app = Path(__file__).resolve().with_name("dashboard.py")
    environment = {**os.environ, "BESS_WORKSPACE": str(workspace)}
    command = [sys.executable, "-m", "streamlit", "run", str(app),
               "--server.address=127.0.0.1", f"--server.port={args.port}", "--browser.gatherUsageStats=false",
               "--theme.base=light", "--theme.primaryColor=#167d70", "--theme.backgroundColor=#f6f8fb",
               "--theme.secondaryBackgroundColor=#ffffff", "--theme.textColor=#18263a", "--theme.font=sans serif"]
    try:
        return subprocess.call(command, cwd=workspace, env=environment)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
