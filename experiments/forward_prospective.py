"""Verify, lock, and run the offline prospective forward-forecast evaluation."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import MADRID, Market
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forecast_calibration_report import collect
from experiments.forecast_calibration_study import load_prepared
from experiments.forward_horizon_selection import WINDOW, verify
from experiments.forward_prospective_inputs import load_inputs
from experiments.forward_prospective_planning import day_ahead, intraday
from experiments.forward_prospective_replay import RECOVERY_MWH, replay, solve_references
from experiments.forward_prospective_report import publish
from experiments.recovery_budget_study import BudgetStudy


SELECTION = Path("docs/forward-horizon-selection.json")
PROTOCOL = Path("docs/forward-prospective-protocol.json")
REHEARSAL = ("2026-07-17", "2026-07-19")
DEPENDENCIES = ("numpy", "pandas", "lightgbm", "pyomo", "gurobipy", "xlrd", "tzdata")


def source_hashes():
    files = sorted(Path("experiments").glob("forward_prospective*.py"))
    files.extend(Path("experiments") / name for name in (
        "annual_market_availability.py", "forecast_calibration_one_day.py", "forecast_calibration_report.py",
        "forecast_calibration_study.py", "recovery_budget_report.py", "two_day_results.py"))
    return {path.as_posix(): fingerprint(path) for path in files}


def environment():
    return {"python": platform.python_version(), **{package: version(package) for package in DEPENDENCIES}}


def contract():
    return {"window": list(WINDOW), "selection_sha256": fingerprint(SELECTION), "sources": source_hashes(),
            "environment": environment()}


def protocol(lock=False):
    selected = verify(SELECTION)
    if selected["variant"] != "forward_cash_screen":
        raise ValueError("The prospective runner implements the frozen cash-screened challenger")
    cutoff = pd.Timestamp(Market.DAY_AHEAD.auction_gate(pd.Timestamp(WINDOW[0]).date()))
    signature = {**contract(), "kind": "forward_prospective_replay", "first_gate_utc": cutoff.isoformat()}
    if PROTOCOL.exists():
        existing = json.loads(PROTOCOL.read_text(encoding="utf-8"))
        signed = pd.Timestamp(existing.pop("locked_at_utc"))
        if signed.tzinfo is None or signed >= cutoff or existing != signature:
            raise ValueError("The replay needs its original pre-gate protocol, code and environment")
        return {**existing, "locked_at_utc": signed.isoformat()}
    if not lock:
        raise ValueError("The replay protocol has not been locked")
    now = pd.Timestamp.now(tz="UTC")
    if now >= cutoff:
        raise ValueError("The first gate has passed. Reserve a fresh untouched window before opening its outcomes")
    signature["locked_at_utc"] = now.isoformat()
    write_json(PROTOCOL, signature)
    return signature


def require_closed_window(now):
    if now.tz_convert(MADRID).date() <= pd.Timestamp(WINDOW[1]).date():
        raise ValueError(f"Reserved outcomes stay unopened until the {WINDOW[-1]} delivery day has ended in Spain")


def verify_historical_cash(daily):
    control = daily.loc[daily.variant.eq("current")]
    for mode, window in (("auctions", ("2025-11-01", "2026-10-31")), ("all_markets", ("2026-07-01", "2026-08-31"))):
        keys = ["date", "export_first"]
        replayed = control.loc[control["mode"].eq(mode)].set_index(keys).sort_index()
        signed = collect(mode, *window).query("variant == 'current'").set_index(keys).reindex(replayed.index)
        if not np.allclose(replayed.net_eur, signed.net_eur, atol=.02, rtol=0):
            raise ValueError(f"{mode}: the historical rehearsal did not reproduce the signed two-day control")


def run(output, extension=None):
    rehearsal = extension is None
    if not rehearsal:
        require_closed_window(pd.Timestamp.now(tz="UTC"))
        protocol()
    dates = pd.date_range(*(REHEARSAL if rehearsal else WINDOW))
    settings, saved_stages, frozen = load_prepared()
    inputs = load_inputs(dates, extension)
    artifacts = dict(inputs.fingerprints)
    signature = {"kind": "historical_rehearsal" if rehearsal else "reserved_prospective",
                 "dates": dates.strftime("%Y-%m-%d").tolist(), "contract": contract(),
                 "protocol_sha256": None if rehearsal else fingerprint(PROTOCOL), "inputs": artifacts}
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text(encoding="utf-8")) != signature:
            raise ValueError("Use a fresh output folder when input, protocol or environment fingerprints differ")
    else:
        if any(output.iterdir()):
            raise ValueError("Start a verified replay in an empty output folder")
        write_json(manifest, signature)
    print(f"Verified sources for {signature['kind']}, {len(dates)} delivery dates", flush=True)
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    auction, solver = AuctionAssumptions(**settings["auction_assumptions"]), make_solver("gurobi")
    fee = auction.final_import_fee_eur_mwh
    plans, decisions, scores, runtime = day_ahead(inputs, dates, settings, frozen, battery, costs, fee, solver)
    started = perf_counter()
    stages, auction_scores = intraday(inputs, dates, settings, saved_stages["current"])
    runtime["shared_ida_fit"] = perf_counter() - started
    study = BudgetStudy(stages, costs, auction, solver, settings, RECOVERY_MWH)
    print("Fixed DA and IDA forecasts prepared", flush=True)
    daily, references = replay(dates, inputs, plans, battery, study, output)
    if rehearsal:
        verify_historical_cash(daily)
        print("Reproduced all signed historical two-day cash cases", flush=True)
    hindsight = solve_references(daily, references, battery, costs, fee, output)
    if contract() != signature["contract"] or any(fingerprint(Path(path)) != digest for path, digest in artifacts.items()):
        raise ValueError("A replay source or execution environment changed during execution")
    publish(output, daily, hindsight, inputs.availability, [*scores, *auction_scores], decisions, runtime, rehearsal)
    print(f"Published {signature['kind']} results to {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--lock-protocol", action="store_true")
    mode.add_argument("--verify-protocol", action="store_true")
    mode.add_argument("--rehearsal", action="store_true")
    mode.add_argument("--extension", type=Path, help="Local archive for the full closed reserved window")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if bool(args.output) != (args.rehearsal or args.extension is not None):
        parser.error("--output is required for a replay and applies only to a replay")
    require_local_execution()
    try:
        if args.lock_protocol or args.verify_protocol:
            signature = protocol(lock=args.lock_protocol)
            print(f"Verified {PROTOCOL} with first gate {signature['first_gate_utc']}")
        else:
            run(args.output, args.extension)
    except ValueError as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
