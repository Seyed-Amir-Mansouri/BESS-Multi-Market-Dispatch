"""Settle the screened plan and reuse audited results for identical market inputs."""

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
from experiments.forward_cash_screen_prepare import PLAN, ROOT, require_local_execution, verify_prepared
from experiments.forward_horizon_prepare import CALIBRATION, ROOT as FORWARD
from experiments.forward_horizon_replay import load_dispatch
from experiments.forward_horizon_report import collect_forward
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS
from experiments.recovery_budget_study import BudgetStudy, metrics, verify_auction_replay
from experiments.two_day_results import BLOCKS, ROOT as HISTORICAL_CONTROL


def matching_donor(schedule, day, donors):
    for candidate, plans in donors.items():
        if schedule.equals(plans[day].reset_index(drop=True)):
            return candidate
    return None


def replay(args, plan, dates):
    settings, stages, _ = load_prepared()
    folder = verify_prepared()
    variant = plan["variant"]
    joint = args.mode == "all_markets"
    orders = (False, True) if joint else (False,)
    period = "summer" if joint else "annual"
    rows = pd.read_csv(folder / f"dispatch_{period}.csv", parse_dates=["date"])
    rows["delivery_utc"] = pd.to_datetime(rows.delivery_utc, utc=True, format="mixed")
    plans = dict(tuple(rows.groupby("date", sort=True)))
    donors = load_dispatch(("forward_aligned", "current"), period)
    baseline = collect(args.mode, *dates)
    forward = collect_forward(args.mode, baseline)
    original = baseline.loc[baseline.variant.eq("current")].set_index(["date", "export_first"])
    aligned = forward.loc[forward.variant.eq("forward_aligned")].set_index(["date", "export_first"])
    signed_cash = {"current": original, "forward_aligned": aligned}
    known = pd.concat([pd.read_csv(HISTORICAL_CONTROL / block / "daily.csv") for block in BLOCKS], ignore_index=True)
    eligible = known.loc[known["mode"].eq("all_markets") & ~known.export_first].set_index("date").afrr_available
    paths = [PLAN, Path(__file__), Path("experiments/forecast_coordination_study.py"), Path("experiments/linked_afrr_pilot.py"),
             Path("experiments/recovery_budget_study.py"), folder / "manifest.json", FORWARD / "prepared/manifest.json"]
    paths += [path for donor in (CALIBRATION, FORWARD) for path in sorted((donor / args.mode).glob("*/daily.csv"))]
    signature = {"mode": args.mode, "dates": [args.start, args.end], "sources": {str(path): fingerprint(path) for path in paths}}
    output = ROOT / args.mode / f"{args.start}_to_{args.end}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "daily.csv"
    records = []
    if checkpoint.exists():
        if json.loads((output / "manifest.json").read_text(encoding="utf-8")) != signature:
            raise ValueError("The cash-screen checkpoint requires the identical verified sources")
        saved = pd.read_csv(checkpoint)
        if saved.duplicated(["date", "export_first"]).any() or not saved.groupby("date").size().eq(len(orders)).all():
            raise ValueError("The cash-screen checkpoint has an incomplete delivery date")
        records = saved.to_dict("records")
    complete = {row["date"] for row in records}
    write_json(output / "manifest.json", signature)
    days = pd.date_range(args.start, args.end)
    battery = Battery(**settings["battery"])
    costs = TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    continuous = AuctionAssumptions(**{**settings["auction_assumptions"], "quote_buffer_eur_mwh": 3.})
    study = BudgetStudy(stages["current"], costs, auction, make_solver("gurobi"), settings, 2.)
    history, pilot = reserve_context(days) if joint else (None, None)
    print(f"Prepared cash-screen {args.mode} {args.start} to {args.end}, {len(complete)} dates complete", flush=True)
    with ZipFile(HISTORICAL / "continuous.zip") if joint else nullcontext() as book:
        sessions = archive_days(book) if joint else {}
        for day in days:
            date = day.date().isoformat()
            if date in complete:
                continue
            start = perf_counter()
            schedule = plans[day].reset_index(drop=True)
            chosen = matching_donor(schedule, day, donors)
            if chosen:
                for order in orders:
                    donor = signed_cash[chosen].loc[(date, order)].to_dict()
                    records.append({**donor, "date": date, "export_first": order, "variant": variant, "reused_dispatch": chosen})
            else:
                asset = battery_for_delivery(battery, schedule)
                timeline = pd.DatetimeIndex(schedule.delivery_utc)
                afrr = bool(eligible[date])
                recovery = (len(timeline) - RECOVERY_QUARTERS if afrr else timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1]))))
                actual = study.replay(day, schedule, asset, recovery_start=recovery)
                verify_auction_replay(study, day, schedule, actual, asset, recovery)
                extra = {"variant": variant, "day_ahead_only_eur": float(schedule.net_eur.sum()), "reused_dispatch": ""}
                if not joint:
                    records.append(metrics(day, 2., args.mode, actual, asset, perf_counter() - start, export_first=False,
                        published_control_eur=float(original.loc[(date, False)].net_eur), **extra))
                else:
                    if not original.loc[(date, False)].continuous_available or bool(original.loc[(date, False)].afrr_available) != afrr:
                        raise ValueError("The cash screen requires the same verified market coverage")
                    tape, _ = read_tape(book, sessions[day], timeline, prior_session=sessions[day - pd.Timedelta(days=1)])
                    energy, cases = combined_day(day, schedule, asset, study, actual, continuous, pilot, history, tape, recovery, afrr)
                    for order in orders:
                        case = cases.get(order, {})
                        if not case.get("fully_delivered", True) or case.get("status") == "unverified clearing":
                            raise RuntimeError(f"{date} failed reserve verification")
                        cash = case.get("settled_market_cash") or replay_market_cash(energy)
                        physical = {name: case[name] for name in ("corrective_mwh", "discharged_mwh", "auction_turnover_mwh")
                                    if name in case}
                        records.append(metrics(day, 2., args.mode, energy, asset, perf_counter() - start, export_first=order,
                            net_eur=case.get("net_eur", float(energy.net_eur.sum())), published_control_eur=float(original.loc[(date, order)].net_eur),
                            fully_delivered=True, continuous_available=True, afrr_available=afrr,
                            capacity_eur=case.get("capacity_eur", 0.), activation_eur=case.get("activation_eur", 0.),
                            reserve_status=case.get("status", "aFRR unavailable"),
                            **{f"cash_{market}": value for market, value in cash.items()}, **physical, **extra))
            complete.add(date)
            atomic_write(checkpoint, pd.DataFrame(records).to_csv(index=False).encode())
            if len(complete) == 1 or len(complete) % 20 == 0 or len(complete) == len(days):
                print(f"Verified {len(complete)}/{len(days)} {args.mode} dates through {date}", flush=True)
    write_json(output / "report.json", {"dates": [args.start, args.end], "variant": variant, "days": len(days)})


def main():
    specification = json.loads(PLAN.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("auctions", "all_markets"), required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()
    dates = specification["annual_dates" if args.mode == "auctions" else "joint_validation_dates"]
    if not dates[0] <= args.start <= args.end <= dates[1]:
        parser.error("Choose ordered dates inside a registered window")
    require_local_execution()
    replay(args, specification, dates)


if __name__ == "__main__":
    main()
