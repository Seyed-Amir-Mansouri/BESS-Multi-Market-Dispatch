"""Build and review local owner shadow schedules."""

import argparse
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from zipfile import BadZipFile

import pandas as pd

from bess_optimizer.omie import atomic_write

from .balancing import balancing_status, build_balancing
from .capacity import build_capacity, capacity_status
from .continuous import build_continuous, continuous_status
from .delivery import MARKETS, SOC_TOLERANCE_MWH, delivery_audit
from .intraday import INTRADAY, build_intraday, intraday_status
from .monitor import ARTIFACTS, READERS, monitor_delivery
from .operator_settlement import operator_settlement_prices
from .order_handoff import reconcile_for_review
from .schedule import build_plan, plan_status, settled_plan, utc_timestamp


def distinct_output(path, sources):
    if path.resolve() in {source.resolve() for source in sources}:
        raise ValueError("Choose an output path separate from the input files")


def read_audit_prices(args, plan_payload):
    if args.prices is not None:
        if args.imbalance_archive is not None or args.receipt_cutoff is not None:
            raise ValueError("An imbalance archive and receipt cutoff apply only to operator receipt inputs")
        distinct_output(args.output, (args.prices,))
        return args.prices.read_bytes(), None
    if args.imbalance_archive is None:
        raise ValueError("Supply the ESIOS imbalance archive with OMIE clearing receipts")
    auctions = {market: Path(path) for market, path in args.omie_receipt}
    if len(auctions) != len(args.omie_receipt):
        raise ValueError("Supply only one selected OMIE receipt for each auction")
    day = date.fromisoformat(json.loads(plan_payload)["delivery_date"])
    imbalance_paths = (args.imbalance_archive / day.isoformat()).glob("*.zip")
    distinct_output(args.output, (*auctions.values(), *imbalance_paths))
    now = pd.Timestamp.now(tz="UTC")
    cutoff = utc_timestamp(args.receipt_cutoff) if args.receipt_cutoff is not None else now
    return operator_settlement_prices(day, args.markets, auctions, args.imbalance_archive, cutoff, now)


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
    intraday = commands.add_parser("plan-intraday", help="Review shadow orders against confirmed energy and reserve positions")
    for source in ("plan", "asset-config", "forecast", "positions", "opening", "output"):
        intraday.add_argument(f"--{source}", type=Path, required=True)
    intraday.add_argument("--market", choices=INTRADAY, required=True)
    intraday.add_argument("--as-of", help="Historical snapshot time with UTC offset")
    intraday.add_argument("--max-forecast-age-hours", type=float, default=24.)
    intraday.add_argument("--terminal-tolerance-mwh", type=float, default=2.)
    intraday.add_argument("--reserve-duration-quarters", type=int, default=1)
    intraday.add_argument("--risk-weight", type=float, default=.10)
    intraday.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    continuous = commands.add_parser("plan-continuous", help="Review shadow orders against displayed liquidity and working orders")
    for source in ("plan", "asset-config", "book", "positions", "opening", "output"):
        continuous.add_argument(f"--{source}", type=Path, required=True)
    continuous.add_argument("--as-of", help="Historical snapshot time with UTC offset")
    continuous.add_argument("--max-book-age-seconds", type=float, default=30.)
    continuous.add_argument("--max-position-age-seconds", type=float, default=120.)
    continuous.add_argument("--terminal-tolerance-mwh", type=float, default=2.)
    continuous.add_argument("--reserve-duration-quarters", type=int, default=1)
    continuous.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    reconcile = commands.add_parser("reconcile-continuous", help="Apply venue-confirmed fills and working order changes")
    for source in ("positions", "previous-orders", "current-orders", "output"):
        reconcile.add_argument(f"--{source}", type=Path, required=True)
    reconcile.add_argument("--as-of", help="Historical review time with UTC offset")
    reconcile.add_argument("--max-position-age-seconds", type=float, default=120.)
    capacity = commands.add_parser("plan-capacity", help="Review deliverable aFRR capacity offers from a locked forecast")
    capacity_sources = ("plan", "asset-config", "forecast-archive", "model-lock", "positions", "opening",
                        "qualification", "activation-history")
    for source in (*capacity_sources, "output"):
        capacity.add_argument(f"--{source}", type=Path, required=True)
    capacity.add_argument("--as-of", help="Historical snapshot time with UTC offset")
    capacity.add_argument("--max-input-age-minutes", type=float, default=30.)
    capacity.add_argument("--solve-seconds", type=float, default=30.)
    capacity.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    balancing = commands.add_parser("plan-balancing", help="Review backup or rolling balancing-energy quotes for confirmed awards")
    balancing_sources = ("plan", "asset-config", "capacity", "awards", "positions", "opening", "recovery", "limits")
    for source in (*balancing_sources, "output"):
        balancing.add_argument(f"--{source}", type=Path, required=True)
    balancing.add_argument("--mode", choices=("backup", "rolling"), required=True)
    balancing.add_argument("--delivery-utc", help="Eligible delivery quarter for a rolling quote")
    balancing.add_argument("--as-of", help="Historical snapshot time with UTC offset")
    balancing.add_argument("--max-input-age-minutes", type=float)
    settle = commands.add_parser("settle", help="Value the shadow plan at historical clearing prices")
    settle.add_argument("--plan", type=Path, required=True)
    settle.add_argument("--clearing", type=Path, required=True)
    settle.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("audit-delivery", help="Reconcile a completed day using actual market and meter records")
    audit.add_argument("--plan", type=Path, required=True)
    audit_prices = audit.add_mutually_exclusive_group(required=True)
    audit_prices.add_argument("--prices", type=Path, help="Daily prices from the applicable settlement statement")
    audit_prices.add_argument("--omie-receipt", action="append", nargs=2, metavar=("MARKET", "ZIP"),
                              help="Select one verified OMIE clearing receipt for each declared auction; repeat as needed")
    audit.add_argument("--imbalance-archive", type=Path, help="Raw ESIOS imbalance archive used with the selected OMIE receipts")
    audit.add_argument("--receipt-cutoff", help="Use operator price observations strictly before this offset-aware time")
    audit.add_argument("--fills", type=Path, required=True)
    audit.add_argument("--meter", type=Path, required=True)
    audit.add_argument("--markets", nargs="+", choices=MARKETS, default=["DA"])
    audit.add_argument("--reserve", type=Path, help="Auditable aFRR capacity, activation and penalty receipts")
    audit.add_argument("--soc-tolerance-mwh", type=float, default=SOC_TOLERANCE_MWH)
    audit.add_argument("--output", type=Path, required=True)
    status = commands.add_parser("status", help="Check the saved schedule, input freshness and auction gate")
    status.add_argument("--plan", type=Path, required=True)
    status.add_argument("--as-of", help="Check against a historical time with UTC offset")
    monitor = commands.add_parser("monitor-delivery", help="Check the linked evidence for one delivery day")
    monitor.add_argument("--plan", type=Path, required=True, help="Original day-ahead shadow plan")
    for stage in ARTIFACTS[1:]:
        monitor.add_argument(f"--{stage}", type=Path, help=f"Saved evidence for {stage}")
    monitor.add_argument("--require", action="append", default=[], choices=ARTIFACTS, help="Require this stage's evidence; repeat as needed")
    monitor.add_argument("--active", action="append", default=[], choices=tuple(READERS), help="Require current review readiness for this stage; repeat as needed")
    monitor.add_argument("--as-of", help="Rehearse the monitor at a historical time with UTC offset")
    dashboard = commands.add_parser("dashboard", help="Open a local schedule and cash dashboard")
    dashboard.add_argument("--plan", type=Path, help="Optional saved day-ahead dispatch plan")
    dashboard.add_argument("--portfolio", type=Path, help="Verified historical portfolio daily ledger CSV")
    dashboard.add_argument("--intraday", type=Path, help="Shadow order preview linked to the saved DA plan")
    dashboard.add_argument("--continuous", type=Path, help="Continuous shadow order preview linked to the saved DA plan")
    dashboard.add_argument("--capacity", type=Path, help="aFRR capacity offer preview linked to the saved DA plan")
    dashboard.add_argument("--balancing", type=Path, help="aFRR balancing-energy quote preview linked to the saved DA plan")
    dashboard.add_argument("--port", type=int, default=8502)
    dashboard.add_argument("--open-browser", action="store_true", help="Open the dashboard in the default browser once ready")
    dashboard.add_argument("--workspace", type=Path, default=Path.cwd(), help="Local archive and backtest workspace")
    backtest = commands.add_parser("backtest", help="Run a battery-owner historical backtest")
    backtest.add_argument("--request", type=Path, required=True, help="JSON request exported by the dashboard")
    backtest.add_argument("--output", type=Path, required=True, help="New run directory")
    backtest.add_argument("--cache", type=Path, help="Operator download cache")
    backtest.add_argument("--prepare-only", action="store_true", help="Prepare and check data without fitting and replaying")
    backtest.add_argument("--refresh-data", action="store_true", help="Fetch fresh downloads instead of using the source cache")
    forecast = commands.add_parser("update-forecasts", help="Refresh forecast archives and train an owner forecast version")
    forecast.add_argument("--request", type=Path, required=True, help="Forecast refresh request JSON")
    forecast.add_argument("--output", type=Path, required=True, help="New forecast version folder")
    forecast.add_argument("--cache", type=Path, required=True, help="Source download cache")
    forecast.add_argument("--previous", type=Path, help="Prior forecast archive to reuse")
    args = parser.parse_args(argv)
    if args.command == "dashboard":
        if args.plan is not None and not args.plan.is_file():
            parser.error("The schedule file is unavailable")
        if args.plan is None and any((args.intraday, args.continuous, args.capacity, args.balancing)):
            parser.error("Order and offer previews require --plan")
        if not args.workspace.is_dir():
            parser.error("The backtest workspace is unavailable")
        if args.portfolio is not None and not args.portfolio.is_file():
            parser.error("The portfolio ledger is unavailable")
        if args.intraday is not None and not args.intraday.is_file():
            parser.error("The intraday order preview is unavailable")
        if args.continuous is not None and not args.continuous.is_file():
            parser.error("The continuous order preview is unavailable")
        if args.capacity is not None and not args.capacity.is_file():
            parser.error("The capacity offer preview is unavailable")
        if args.balancing is not None and not args.balancing.is_file():
            parser.error("The balancing-energy quote preview is unavailable")
        if not 1 <= args.port <= 65535:
            parser.error("The port must be between 1 and 65535")
        app = Path(__file__).with_name("dashboard.py")
        files = ["--workspace", str(args.workspace.resolve())]
        if args.plan is not None:
            files.extend(("--plan", str(args.plan.resolve())))
        if args.portfolio is not None:
            files.extend(("--portfolio", str(args.portfolio.resolve())))
        if args.intraday is not None:
            files.extend(("--intraday", str(args.intraday.resolve())))
        if args.continuous is not None:
            files.extend(("--continuous", str(args.continuous.resolve())))
        if args.capacity is not None:
            files.extend(("--capacity", str(args.capacity.resolve())))
        if args.balancing is not None:
            files.extend(("--balancing", str(args.balancing.resolve())))
        options = [sys.executable, "-m", "streamlit", "run", str(app), "--server.address=127.0.0.1",
                   "--browser.gatherUsageStats=false"]
        if args.open_browser:
            from .launcher import available_port, open_when_ready

            port = available_port(args.port)
            return open_when_ready([*options, f"--server.port={port}", "--server.headless=true", "--", *files], port)
        return subprocess.call([*options, f"--server.port={args.port}", "--", *files])
    try:
        if args.command == "update-forecasts":
            from .forecast_refresh import refresh

            result = refresh(args.request.resolve(), args.output.resolve(), args.cache.resolve(),
                             previous=args.previous.resolve() if args.previous else None)
            print(f"Saved forecast version {result['version']}. Calibration through {result['calibration_end']}.")
            return 0
        if args.command == "backtest":
            from .backtest_run import run

            result = run(args.request.resolve(), args.output.resolve(), args.cache,
                         prepare_only=args.prepare_only, refresh_data=args.refresh_data)
            if result is not None:
                print(f"Backtest net profit EUR {result['strategy_eur']:,.2f}. Report saved to {args.output}.")
            return 0
        if args.command == "plan":
            sources = [args.asset_config, args.forecast]
            if args.prior_plan is not None:
                sources.append(args.prior_plan)
            distinct_output(args.output, sources)
            result = build_plan(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"Saved {result['schedule_intervals']} verified shadow schedule intervals to {args.output}")
        elif args.command == "plan-intraday":
            distinct_output(args.output, (args.plan, args.asset_config, args.forecast, args.positions, args.opening))
            result = build_intraday(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"{result['market']} shadow review has {result['active_orders']} verified order intervals")
        elif args.command == "plan-continuous":
            distinct_output(args.output, (args.plan, args.asset_config, args.book, args.positions, args.opening))
            result = build_continuous(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"Continuous shadow review has {result['active_orders']} verified order intervals")
        elif args.command == "reconcile-continuous":
            result = reconcile_for_review(args)
            print(f"Reconciled {len(result['fill_deltas'])} fill changes and {result['open_orders']} working orders")
        elif args.command == "plan-capacity":
            distinct_output(args.output, [getattr(args, field.replace("-", "_")) for field in capacity_sources])
            result = build_capacity(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"Capacity shadow review has {result['active_intervals']} verified offer intervals")
        elif args.command == "plan-balancing":
            distinct_output(args.output, [getattr(args, field.replace("-", "_")) for field in balancing_sources])
            result = build_balancing(args)
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            if result["delivery_blocker"]:
                print(result["delivery_blocker"])
                return 2
            print(f"Balancing-energy review covers {len(result['quotes'])} awarded directions, "
                  f"{result['quote_exceptions']} price exceptions")
            return 2 if result["quote_exceptions"] else 0
        elif args.command == "settle":
            distinct_output(args.output, (args.plan, args.clearing))
            result = settled_plan(json.loads(args.plan.read_text(encoding="utf-8")), args.clearing.read_bytes())
            atomic_write(args.output, result.to_csv(index=False).encode("utf-8"))
            print(f"Modeled day-ahead net profit EUR {result.shadow_net_eur.sum():,.2f}")
        elif args.command == "audit-delivery":
            sources = (args.plan, args.fills, args.meter)
            distinct_output(args.output, sources if args.reserve is None else (*sources, args.reserve))
            plan_payload, fills, meter = (path.read_bytes() for path in sources)
            prices, evidence = read_audit_prices(args, plan_payload)
            reserve = args.reserve.read_bytes() if args.reserve else None
            result = delivery_audit(plan_payload, prices, fills, meter, markets=args.markets, reserve_payload=reserve,
                                    soc_tolerance_mwh=args.soc_tolerance_mwh, check_intraday_clearing=evidence is not None)
            if evidence is not None:
                result["operator_price_evidence"] = evidence
            atomic_write(args.output, json.dumps(result, indent=2, allow_nan=False).encode("utf-8"))
            print(f"{result['status']} — EUR {result['metered_net_eur']:,.2f} after configured costs, "
                  f"{result['flagged_intervals']} flagged intervals")
            return 2 if result["flagged_intervals"] else 0
        elif args.command == "monitor-delivery":
            result, code = monitor_delivery(args)
            print(json.dumps(result, allow_nan=False))
            return code
        else:
            now = utc_timestamp(args.as_of) if args.as_of else pd.Timestamp.now(tz="UTC")
            plan = json.loads(args.plan.read_text(encoding="utf-8"))
            statuses = {"intraday_shadow_orders": intraday_status, "continuous_shadow_orders": continuous_status,
                        "capacity_shadow_offers": capacity_status, "balancing_shadow_quotes": balancing_status}
            status_reader = statuses.get(plan.get("kind"), plan_status) if isinstance(plan, dict) else plan_status
            health = status_reader(plan, now)
            print(json.dumps(health, allow_nan=False))
            return 0 if health["status"] == "ready_for_shadow_review" else 2
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, BadZipFile) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
