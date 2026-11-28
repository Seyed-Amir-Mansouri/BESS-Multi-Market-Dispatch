"""Compare existing and guarded schedules under an uneven day-ahead fill stress."""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from .ida1 import BASELINE, AuctionAssumptions
from .market import Market, continuous_gate
from .market_inputs import read_market_inputs
from .omie import atomic_write
from .reserve_activation import ActivationObserver
from .reserve_commitment import ReserveCommitment
from .rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day


def cleared_position(rows, battery, fraction, side, recovery_start, tolerance):
    buys, sells = rows["imported_mwh"].to_numpy(), rows["exported_mwh"].to_numpy()
    buys = buys * fraction if side == "buy" else buys
    sells = sells * fraction if side == "sell" else sells
    charge = battery.initial_soc_mwh + np.cumsum(buys * battery.charge_efficiency - sells / battery.discharge_efficiency)
    target = battery.target_soc_mwh
    closing = charge[-1]
    if charge.min() < -1e-6 or charge.max() > battery.usable_mwh + 1e-6:
        status = "Charge outside limits"
    elif abs(closing - target) > tolerance + 1e-6:
        status = "Closing schedule outside intraday tolerance"
    else:
        remaining = rows["duration_minutes"].iloc[recovery_start:].sum() / 60
        charge_at_close = charge[recovery_start - 1] if recovery_start else battery.initial_soc_mwh
        lower = target - remaining * battery.import_mw * battery.charge_efficiency
        upper = target + remaining * battery.export_mw / battery.discharge_efficiency
        status = "Replay" if lower - 1e-6 <= charge_at_close <= upper + 1e-6 else "Closing charge unreachable"
    return rows.assign(imported_mwh=buys, exported_mwh=sells), {
        "status": status, "cleared_min_charge_mwh": float(charge.min()),
        "cleared_max_charge_mwh": float(charge.max()), "cleared_closing_charge_mwh": float(closing),
    }


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    market, settings = metadata["rolling_continuous"], metadata["auction_stack"]
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != market["archive_sha256"]:
            raise ValueError("Use the original replay's trade archive")
    if metadata.get("day_ahead_fill_guard") or RECENT not in settings["strategies"]:
        raise ValueError("Use an unguarded rolling replay with the recent-price strategy")
    first, last = args.start, args.end
    if not metadata["calibration_end"] < first <= last or not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Select held-out dates in the replay")
    rows = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"], low_memory=False)
    rows = rows.loc[rows["date"].between(first, last) & rows["strategy"].eq(BASELINE)].copy()
    rows["delivery_utc"] = pd.to_datetime(rows["delivery_utc"], utc=True, format="mixed")
    if not pd.DatetimeIndex(sorted(rows["date"].unique())).equals(pd.date_range(first, last)):
        raise ValueError("The replay must contain the same day-ahead plan dates as the study")

    (inputs, esios, gas), _ = read_market_inputs(args.auctions, args.esios, args.gas, expected=market.get("market_inputs_sha256"))
    for data in (inputs, esios):
        data["delivery_utc"] = pd.to_datetime(data["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    dates = {**metadata, "test_start": first, "test_end": last}
    stages = {product: fit_auction(inputs, esios, gas, product, imbalance, dates)[0] for product in AUCTIONS}
    history = recovery_history(imbalance, inputs)
    asset, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**settings["assumptions"])
    continuous = replace(auction, fee_eur_mwh=market["fee_eur_mwh"], opposing_volume_share=market["volume_share"],
                         quote_buffer_eur_mwh=market["quote_buffer_eur_mwh"])
    solver = make_solver(args.solver)
    tolerance = settings["max_terminal_error_mwh"]
    if tolerance is None:
        raise ValueError("The original replay must specify its terminal charge tolerance")
    records, decisions = [], []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        for day, baseline in rows.sort_values("delivery_utc").groupby("date"):
            timeline = pd.DatetimeIndex(baseline["delivery_utc"])
            if (not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
                    or not baseline["duration_minutes"].eq(15).all() or day not in names):
                raise ValueError(f"{day:%Y-%m-%d}: missing a full delivery day or historical trade file")
            battery = battery_for_delivery(asset, baseline)
            baseline = baseline.drop(columns=imbalance.columns, errors="ignore").join(imbalance, on="delivery_utc", validate="one_to_one")
            recovery_start = timeline.searchsorted(continuous_gate(timeline[-1]))
            hours = baseline["duration_minutes"].to_numpy() / 60
            guarded = solve_dispatch(baseline["q50"].to_numpy(), hours, battery, costs, solver,
                                     minimum_day_ahead_fill=args.minimum_fill,
                                     day_ahead_recovery_periods=len(timeline) - recovery_start)
            candidate = baseline.assign(imported_mwh=guarded.imported_mwh, exported_mwh=guarded.exported_mwh)
            prior = names.get(day - pd.Timedelta(days=1)) if market.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=prior)
            premiums = recovery_premiums(history, day)
            for label, plan in (("Original", baseline), ("Guarded", candidate)):
                cleared, result = cleared_position(plan, battery, args.fill, args.side, recovery_start, tolerance)
                issue = result["status"]
                result["fully_delivered"] = False
                observer = None
                if args.corrective_trades and issue != "Replay":
                    empty = np.zeros(len(timeline))
                    commitment = ReserveCommitment(empty, empty, 1, tolerance)
                    fractions = np.zeros((len(timeline), 2))
                    observer = ActivationObserver(commitment, fractions, fractions, True, corrective_trades=True,
                                                  corrective_price_offset_eur_mwh=args.corrective_price_offset)
                if issue == "Replay" or observer is not None:
                    delivered, _ = replay_day(cleared, day, stages, tape, premiums, battery, costs, auction, continuous,
                                              solver, settings["risk_weight"], tolerance, RECENT, market["slippage_eur_mwh"],
                                              quote_quantiles=tuple(settings.get("quote_quantiles", ())),
                                              quote_seconds=settings.get("quote_seconds", 5.), activation_observer=observer)
                    early_deviation = float(delivered["deviation_mwh"].iloc[:recovery_start].abs().sum())
                    closing_charge = float(delivered["soc_mwh"].iat[-1])
                    result.update(status="Replayed", net_eur=float(delivered["net_eur"].sum()),
                                  absolute_deviation_mwh=float(delivered["deviation_mwh"].abs().sum()),
                                  pre_recovery_deviation_mwh=early_deviation, delivered_closing_charge_mwh=closing_charge,
                                  fully_delivered=early_deviation < 1e-7 and abs(closing_charge - battery.target_soc_mwh) < 1e-7)
                    if observer is not None:
                        decisions.extend({"date": day.date().isoformat(), "plan": label, **record} for record in observer.records)
                records.append({"date": day.date().isoformat(), "plan": label, "initial_charge_check": issue, **result})
                print(f"{day:%Y-%m-%d} {label}: {result['status']}", flush=True)

    daily = pd.DataFrame(records)
    completed = daily.loc[daily["status"].eq("Replayed")]
    paired = completed.groupby("date").filter(lambda group: len(group) == 2)
    report = {"first": first, "last": last, "side": args.side, "simulated_fill_fraction": args.fill,
              "guard_minimum_fill": args.minimum_fill, "replayed_days": completed["plan"].value_counts().to_dict(),
              "paired_days": paired["date"].nunique(), "paired_results": None,
              "status_counts": daily.groupby("plan")["status"].value_counts().unstack(fill_value=0).to_dict("index"),
              "replay": args.replay.name, "archive_sha256": market["archive_sha256"], "solver": solver[0],
              "train_end": metadata["train_end"], "calibration_end": metadata["calibration_end"],
              "corrective_trades": args.corrective_trades,
              "corrective_price_offset_eur_mwh": args.corrective_price_offset,
              "fully_delivered_days": completed.loc[completed["fully_delivered"], "plan"].value_counts().to_dict()}
    if not paired.empty:
        report["paired_results"] = paired.groupby("plan")["net_eur"].agg(total_eur="sum", worst_day_eur="min").to_dict("index")
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    if args.corrective_trades:
        fields = ["date", "plan", "decision_utc", "stage", "completed_periods", "soc_observed_at", "observed_soc_mwh",
                  "scheduled_soc_mwh", "delivery_at_risk", "corrective_offered_mwh", "corrective_filled_mwh",
                  "corrective_restored_margin"]
        atomic_write(args.output / "corrections.csv", pd.DataFrame(decisions, columns=fields).to_csv(index=False).encode())
    atomic_write(args.output / "report.json", json.dumps(report, indent=2, allow_nan=False).encode())
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("replay", "archive", "auctions", "esios", "gas", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--side", choices=("buy", "sell"), required=True)
    parser.add_argument("--fill", type=float, default=.975)
    parser.add_argument("--minimum-fill", type=float, default=.95)
    parser.add_argument("--corrective-trades", action="store_true", help="Try to repair an unsafe cleared position at later gates")
    parser.add_argument("--corrective-price-offset", type=float, default=0.,
                        help="Raise corrective buy limits and lower corrective sell limits by this EUR/MWh amount")
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    args = parser.parse_args()
    if not 0 <= args.minimum_fill <= args.fill <= 1 or args.output.resolve() == args.replay.resolve():
        parser.error("Use a separate output directory and a simulated fill between the guard minimum and one")
    if not np.isfinite(args.corrective_price_offset) or args.corrective_price_offset < 0 or (args.corrective_price_offset and not args.corrective_trades):
        parser.error("A nonzero corrective price offset requires corrective trading and must be positive and finite")
    run(args)


if __name__ == "__main__":
    main()
