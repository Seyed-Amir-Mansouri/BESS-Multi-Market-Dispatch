"""Replay the forward forecast candidates through the existing protected market stages."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import replay_market_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.rolling_continuous import archive_days, read_tape
from experiments.annual_market_availability import ROOT as HISTORICAL
from experiments.forecast_calibration_report import collect
from experiments.forecast_calibration_study import load_prepared
from experiments.forecast_coordination_study import combined_day, reserve_context
from experiments.forward_horizon_prepare import CALIBRATION, PLAN, ROOT, require_local_execution
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay
from experiments.two_day_results import BLOCKS, ROOT as HISTORICAL_CONTROL


def load_dispatch(variants, period):
    folder = ROOT / "prepared"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if any(fingerprint(Path(path)) != digest for path, digest in manifest["sources"].items()):
        raise ValueError("The prepared second-day forecast sources changed")
    prepared = {}
    for candidate in variants:
        name = f"da_{candidate}_{period}.csv"
        path = folder / name
        if fingerprint(path) != manifest["files"][name]:
            raise ValueError(f"Prepared dispatch changed for {candidate}")
        rows = pd.read_csv(path, parse_dates=["date"])
        rows["delivery_utc"] = pd.to_datetime(rows.delivery_utc, utc=True, format="mixed")
        prepared[candidate] = dict(tuple(rows.groupby("date", sort=True)))
    return prepared


def replay(args, plan, dates):
    settings, stages, _ = load_prepared()
    joint = args.mode == "all_markets"
    variants = tuple(plan["variants"])
    source = load_dispatch(variants, "summer" if joint else "annual")
    controls = collect(args.mode, *dates).query("variant == 'current'").set_index(["date", "export_first"])
    known = pd.concat([pd.read_csv(HISTORICAL_CONTROL / block / "daily.csv") for block in BLOCKS], ignore_index=True)
    eligible = known.loc[known["mode"].eq("all_markets") & ~known.export_first].set_index("date").afrr_available
    days = pd.date_range(args.start, args.end)
    output = ROOT / args.mode / f"{args.start}_to_{args.end}"
    output.mkdir(parents=True, exist_ok=True)
    replay_sources = [Path(__file__), Path("experiments/forecast_coordination_study.py"), Path("experiments/linked_afrr_pilot.py"),
                      Path("experiments/recovery_budget_study.py"), ROOT / "prepared/manifest.json", PLAN]
    signature = {"mode": args.mode, "dates": [args.start, args.end],
                 "sources": {str(path): fingerprint(path) for path in replay_sources},
                 "controls": {str(path): fingerprint(path) for path in sorted((CALIBRATION / args.mode).glob("*/daily.csv"))}}
    path = output / "daily.csv"
    if path.exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != signature:
            raise ValueError("The forward replay checkpoint uses a different study contract")
        saved = pd.read_csv(path)
        if (saved.duplicated(["date", "variant", "export_first"]).any() or not saved.verified.eq(True).all()
                or not saved.groupby("date").size().eq(len(variants) * (2 if joint else 1)).all()):
            raise ValueError("The forward checkpoint has incomplete delivery-date cases")
        records = saved.to_dict("records")
    else:
        records = []
    completed = {row["date"] for row in records}
    write_json(output / "manifest.json", signature)
    battery = Battery(**settings["battery"])
    costs = TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = AuctionAssumptions(**{**settings["auction_assumptions"], "quote_buffer_eur_mwh": 3.})
    study = BudgetStudy(stages["current"], costs, auction, make_solver("gurobi"), settings, 2.)
    history, pilot = reserve_context(days) if joint else (None, None)
    print(f"Prepared {args.mode} {args.start} to {args.end}, {len(completed)} dates complete", flush=True)
    with ZipFile(HISTORICAL / "continuous.zip") if joint else nullcontext() as book:
        sessions = archive_days(book) if joint else {}
        for day in days:
            date = day.date().isoformat()
            if date in completed:
                continue
            timeline = pd.DatetimeIndex(source[variants[0]][day].delivery_utc)
            afrr = bool(eligible[date])
            recovery = (len(timeline) - RECOVERY_QUARTERS if afrr else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
            tape = None
            if joint:
                control = controls.loc[(date, False)]
                if not control.continuous_available or bool(control.afrr_available) != afrr:
                    raise ValueError("The forward replay needs the same verified market coverage")
                tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
            for candidate in variants:
                start = perf_counter()
                schedule = source[candidate][day].reset_index(drop=True)
                if not timeline.equals(pd.DatetimeIndex(schedule.delivery_utc)):
                    raise ValueError("The candidates require the same delivery timeline")
                asset = battery_for_delivery(battery, schedule)
                actual = study.replay(day, schedule, asset, recovery_start=recovery)
                verify_auction_replay(study, day, schedule, actual, asset, recovery)
                extras = {"variant": candidate, "day_ahead_only_eur": float(schedule.net_eur.sum())}
                if not joint:
                    records.append(metrics(day, 2., args.mode, actual, asset, perf_counter() - start, export_first=False,
                                           published_control_eur=float(controls.loc[(date, False)].net_eur), **extras))
                    continue
                energy, cases = combined_day(day, schedule, asset, study, actual, continuous, pilot, history, tape, recovery, afrr)
                for order in (False, True):
                    case = cases.get(order, {})
                    if not case.get("fully_delivered", True) or case.get("status") == "unverified clearing":
                        raise RuntimeError(f"{date} failed reserve verification")
                    cash = case.get("settled_market_cash") or replay_market_cash(energy)
                    physical = {name: case[name] for name in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh")
                                if name in case}
                    records.append(metrics(day, 2., args.mode, energy, asset, perf_counter() - start, export_first=order,
                                           net_eur=case.get("net_eur", float(energy.net_eur.sum())),
                                           published_control_eur=float(controls.loc[(date, order)].net_eur),
                                           capacity_eur=case.get("capacity_eur", 0.), activation_eur=case.get("activation_eur", 0.),
                                           fully_delivered=True, continuous_available=True, afrr_available=afrr,
                                           reserve_status=case.get("status", "aFRR unavailable"),
                                           **{f"cash_{market}": value for market, value in cash.items()}, **physical, **extras))
            completed.add(date)
            atomic_write(path, pd.DataFrame(records).to_csv(index=False).encode())
            if len(completed) == 1 or len(completed) % 20 == 0 or len(completed) == len(days):
                print(f"Verified {len(completed)}/{len(days)} {args.mode} dates through {date}", flush=True)
    write_json(output / "report.json", {"dates": [args.start, args.end], "variants": variants, "days": len(days)})


def main():
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    dates = plan["annual_dates"] if args.mode == "auctions" else plan["joint_validation_dates"]
    if not dates[0] <= args.start <= args.end <= dates[1]:
        parser.error("Choose ordered dates inside a registered window")
    require_local_execution()
    replay(args, plan, dates)


if __name__ == "__main__":
    main()
