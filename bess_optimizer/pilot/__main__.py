"""Build and review local owner shadow schedules."""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

from bess_optimizer.omie import atomic_write

from .schedule import build_plan, plan_status, settled_plan, utc_timestamp


def distinct_output(path, sources):
    if path.resolve() in {source.resolve() for source in sources}:
        raise ValueError("Choose an output path separate from the input files")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Build a two-day plan and export the first delivery day's schedule")
    plan.add_argument("--asset-config", type=Path, required=True)
    plan.add_argument("--forecast", type=Path, required=True, help="CSV of timestamped day-ahead price vintages")
    plan.add_argument("--delivery-date", type=date.fromisoformat, required=True)
    opening = plan.add_mutually_exclusive_group(required=True)
    opening.add_argument("--opening-soc-mwh", type=float, help="Projected charge at delivery start")
    opening.add_argument("--prior-plan", type=Path, help="Carry projected closing charge from the previous shadow plan")
    plan.add_argument("--as-of", help="Historical snapshot time with UTC offset. Defaults to the current time.")
    plan.add_argument("--max-forecast-age-hours", type=float, default=24.)
    plan.add_argument("--adverse-price-eur-mwh", type=float, help="Stress each scheduled purchase and sale by this amount")
    plan.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    plan.add_argument("--output", type=Path, required=True)
    settle = commands.add_parser("settle", help="Value the shadow plan at historical clearing prices")
    settle.add_argument("--plan", type=Path, required=True)
    settle.add_argument("--clearing", type=Path, required=True)
    settle.add_argument("--output", type=Path, required=True)
    status = commands.add_parser("status", help="Check the saved schedule, input freshness and auction gate")
    status.add_argument("--plan", type=Path, required=True)
    status.add_argument("--as-of", help="Check against a historical time with UTC offset")
    dashboard = commands.add_parser("dashboard", help="Open a local schedule and cash dashboard")
    dashboard.add_argument("--plan", type=Path, required=True)
    dashboard.add_argument("--portfolio", type=Path, help="Verified historical portfolio daily ledger CSV")
    dashboard.add_argument("--port", type=int, default=8502)
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        if not args.plan.is_file():
            parser.error("The schedule file is unavailable")
        if args.portfolio is not None and not args.portfolio.is_file():
            parser.error("The portfolio ledger is unavailable")
        if not 1 <= args.port <= 65535:
            parser.error("The port must be between 1 and 65535")
        app = Path(__file__).with_name("dashboard.py")
        files = [str(args.plan.resolve())]
        if args.portfolio is not None:
            files.append(str(args.portfolio.resolve()))
        return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app),
                                "--server.address=127.0.0.1", f"--server.port={args.port}",
                                "--browser.gatherUsageStats=false", "--", *files])
    try:
        if args.command == "plan":
            sources = [args.asset_config, args.forecast]
            if args.prior_plan is not None:
                sources.append(args.prior_plan)
            distinct_output(args.output, sources)
            result = build_plan(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"Saved {result['schedule_intervals']} verified shadow schedule intervals to {args.output}")
        elif args.command == "settle":
            distinct_output(args.output, (args.plan, args.clearing))
            result = settled_plan(json.loads(args.plan.read_text(encoding="utf-8")), args.clearing.read_bytes())
            atomic_write(args.output, result.to_csv(index=False).encode("utf-8"))
            print(f"Modeled day-ahead net profit EUR {result.shadow_net_eur.sum():,.2f}")
        else:
            now = utc_timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
            health = plan_status(json.loads(args.plan.read_text(encoding="utf-8")), now)
            print(json.dumps(health, allow_nan=False))
            return 0 if health["status"] == "ready_for_shadow_review" else 2
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
