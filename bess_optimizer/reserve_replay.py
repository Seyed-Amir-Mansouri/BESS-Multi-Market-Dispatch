"""Replay later energy trades with reserve protected and price the final charge recovery."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction, replay_auction_day
from .dispatch import Battery, TradingCosts, make_solver
from .ida1 import BASELINE, AuctionAssumptions, dispatch_after_fills
from .omie import atomic_write
from .reserve import QUARTER_HOURS, stress_margins
from .reserve_activation import provider_profiles, replay_profile, system_profiles
from .reserve_commitment import ReserveCommitment
from .settlement import energy_settlement


@dataclass(frozen=True)
class RecoveryStress:
    worst_recovery_eur: float
    max_recovery_mwh: float
    activation_cases: int
    worst_additional_cost_eur: float


def burst_recovery_cost(rows, commitment, battery, costs, solver, recovery_start):
    """Price each burst's recovery and compare metered expenses with nominal dispatch."""
    schedule = rows["scheduled_mwh"].to_numpy()
    prices = [rows[name].to_numpy() for name in ("imbalance_up", "imbalance_down")]
    hours = np.full(len(schedule), QUARTER_HOURS)

    def cash(physical, reference):
        return energy_settlement(physical.imported_mwh, physical.exported_mwh, reference, *prices, costs, 0)

    def metered_cost(imports, exports):
        return costs.marginal_import_eur_mwh * imports.sum() + costs.marginal_export_eur_mwh * exports.sum()

    nominal = dispatch_after_fills(schedule, hours, battery, solver, recovery_start)
    nominal_net = cash(nominal, schedule)["imbalance_eur"].sum() - metered_cost(nominal.imported_mwh, nominal.exported_mwh)
    worst, largest_recovery, scenarios, worst_additional = 0., 0., 0, 0.
    for direction, reserve in ((1, commitment.up_mw), (-1, commitment.down_mw)):
        for first in range(recovery_start):
            stop = min(first + commitment.duration_periods, recovery_start)
            if not reserve[first:stop].any():
                continue
            activated = schedule.copy()
            activated[first:stop] += direction * QUARTER_HOURS * reserve[first:stop]
            physical = dispatch_after_fills(activated, hours, battery, solver, recovery_start)
            # Activated energy changes the reference position and is kept out of imbalance cash.
            recovery = cash(physical, activated)
            volume = np.abs(recovery["deviation_mwh"]).sum()
            physical_expenses = metered_cost(physical.imported_mwh, physical.exported_mwh)
            incremental_costs = physical_expenses - metered_cost(np.maximum(-activated, 0), np.maximum(activated, 0))
            recovery_cost = float(-recovery["imbalance_eur"].sum() + incremental_costs)
            worst = max(worst, recovery_cost)
            largest_recovery = max(largest_recovery, float(volume))
            stressed_net = recovery["imbalance_eur"].sum() - physical_expenses
            worst_additional = max(worst_additional, float(nominal_net - stressed_net))
            scenarios += 1
    return RecoveryStress(worst, largest_recovery, scenarios, worst_additional)


def capacity_comparison(offers, daily, prices):
    fields = ["afrr_reserve_up_price", "afrr_reserve_down_price"]
    public = pd.read_csv(prices, usecols=["delivery_utc", *fields])
    public["delivery_utc"] = pd.to_datetime(public["delivery_utc"], utc=True, format="mixed")
    data = offers.merge(public, on="delivery_utc", how="left", validate="one_to_one")
    receipts = {}
    for day, rows in data.groupby("date", sort=True):
        if np.isfinite(rows[fields].to_numpy()).all():
            receipts[day.date().isoformat()] = float(np.sum(rows[fields].to_numpy() * rows[["reserve_up_mw", "reserve_down_mw"]].to_numpy()))
    matched = daily.loc[daily["date"].isin(receipts)]
    threshold = matched["control_energy_eur"] - matched["energy_eur"] + matched["worst_additional_cost_eur"]
    paid = sum(receipts.values())
    return {"matched_days": len(matched), "excluded_days": daily.loc[~daily["date"].isin(receipts), "date"].tolist(),
            "all_awards_capacity_eur": paid if receipts else None,
            "required_capacity_eur_under_stress": float(threshold.sum()) if receipts else None,
            "modeled_margin_eur_under_stress": paid - float(threshold.sum()) if receipts else None}


def replayed_awards(auction, booked):
    fields = ["matched", "offer_mw", "simulated_award_mw", "simulated_capacity_eur"]
    rows = auction.loc[auction["delivery_utc"].isin(booked["delivery_utc"])]
    aligned = rows.pivot(index="delivery_utc", columns="direction", values=fields).reindex(booked["delivery_utc"])
    columns = pd.MultiIndex.from_product([fields, ["up", "down"]])
    aligned = aligned.reindex(columns=columns)
    volumes = booked[["reserve_up_mw", "reserve_down_mw"]].to_numpy()
    seen_offers = aligned["offer_mw"].to_numpy(dtype=float)
    known = np.isfinite(seen_offers)
    if not np.allclose(seen_offers[known], volumes[known], atol=1e-7, rtol=0):
        raise ValueError("The replayed capacity bids must match the prepared reserve offers")
    filled = aligned["simulated_award_mw"].to_numpy(dtype=float)
    cash = aligned["simulated_capacity_eur"].to_numpy(dtype=float)
    verified = aligned["matched"].eq(True).to_numpy() & known & np.isfinite(filled) & np.isfinite(cash)
    if ((volumes > 0) & ~verified).any():
        return None
    filled = np.where(verified, filled, 0.)
    if (filled < 0).any() or (filled > volumes + 1e-7).any():
        raise ValueError("A simulated capacity award must be within the offered bounds")
    return filled, float(np.where(verified & (volumes > 0), cash, 0.).sum())


def activation_comparison(cases, days):
    matched = cases.loc[cases["date"].eq(cases["profile_date"])]
    complete = cases.loc[cases["fully_delivered"]]
    matched_coverage = sorted(matched["date"].unique())
    matched_complete = bool(matched_coverage) and bool(matched["fully_delivered"].all())
    return {"cases": len(cases), "profile_days": cases["profile_date"].nunique(),
            "delivery_days": cases["date"].nunique(), "failed_cases": len(cases) - len(complete),
            "days_with_failed_paths": cases.loc[~cases["fully_delivered"], "date"].nunique(),
            "worst_missed_mwh": float(cases["missed_mwh"].max()),
            "worst_terminal_error_mwh": float(cases["terminal_error_mwh"].abs().max()),
            "matched_profile_days": matched_coverage,
            "matched_profile_failed_days": matched.loc[~matched["fully_delivered"], "date"].nunique(),
            "matched_profile_margin_eur": float(matched.groupby("date")["margin_eur"].min().sum()) if matched_complete else None,
            "worst_case_by_delivery_day_margin_eur": float(cases.groupby("date")["margin_eur"].min().sum())
            if len(complete) == len(cases) and cases["date"].nunique() == days else None}


def run(args):
    settings = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    screen = json.loads((args.reserve / "reserve_screen.json").read_text(encoding="utf-8"))
    recovery_quarters = screen.get("recovery_quarters", 0)
    if not recovery_quarters:
        raise ValueError("Prepare reserve offers with --recovery-quarters before testing same-day charge recovery")
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    params = settings["auction_stack"]
    assumptions = AuctionAssumptions(**params["assumptions"])
    tolerance, risk = params["max_terminal_error_mwh"], params["risk_weight"]
    solver = make_solver(args.solver)
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(auctions, esios, gas, market, archive, settings)[0] for market in AUCTIONS}
    dispatch, offers = (pd.read_csv(path, parse_dates=["date"]) for path in (
        args.baseline / "dispatch.csv", args.reserve / "reserve_intervals.csv",
    ))
    for frame in (dispatch, offers):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    offers = offers.loc[offers["duration_minutes"].eq(args.minutes)].sort_values("delivery_utc")
    simulated = None
    if args.capacity_awards is not None:
        simulated = pd.read_csv(args.capacity_awards)
        simulated["delivery_utc"] = pd.to_datetime(simulated["delivery_utc"], utc=True, format="mixed")
    profiles = {}
    if (args.provider_activations is not None or args.system_activations is not None) and simulated is None:
        raise ValueError("Historical activation scenarios require --capacity-awards for modeled awards")
    if args.provider_activations is not None:
        profiles, excluded_profiles, compressed = provider_profiles(args.provider_activations, simulated)
        profile_source = "provider settlements"
    if args.system_activations is not None:
        profiles, excluded_profiles, compressed = system_profiles(args.system_activations, offers["date"].min().date(),
                                                                  offers["date"].max().date())
        profile_source = "public system indicators"
    names = ["delivery_utc", "duration_minutes", "price_eur_mwh", "imbalance_up", "imbalance_down", "imported_mwh", "exported_mwh"]
    baseline = dispatch.loc[dispatch["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    ida1 = dispatch.loc[dispatch["strategy"].eq(STACK_LABELS[0])].sort_values("delivery_utc")
    daily, control_intervals, unmatched_awards = [], [], []
    activation_cases, activation_intervals = [], []
    for day, booked in offers.groupby("date", sort=True):
        delivery_date = day.date().isoformat()
        rows = baseline.loc[baseline["date"].eq(day), names].reset_index(drop=True)
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(pd.DatetimeIndex(booked["delivery_utc"])):
            raise ValueError(f"{day:%Y-%m-%d}: energy schedule and reserve intervals do not align")
        sizes = booked[["reserve_up_mw", "reserve_down_mw"]].to_numpy()
        awarded, receipts = sizes, None
        if simulated is not None:
            priced = replayed_awards(simulated, booked)
            if priced is None:
                unmatched_awards.append(delivery_date)
                continue
            awarded, receipts = priced
        award = ReserveCommitment(awarded[:, 0], awarded[:, 1], args.minutes // 15,
                                  screen["terminal_margin_mwh"], screen["allow_mode_switch"])
        recovery = len(rows) - recovery_quarters
        if award.recovery_start > recovery:
            raise ValueError("Reserve remains active during the planned charge recovery window")
        snapshot = ida1.loc[ida1["date"].eq(day)]
        if not np.allclose(snapshot["scheduled_mwh"], booked["scheduled_mwh"], atol=1e-6, rtol=0):
            raise ValueError(f"{day:%Y-%m-%d}: reserve was prepared from a different IDA1 position")
        common = (rows, stages, day, battery, costs, assumptions, solver, risk, tolerance)
        control = list(replay_auction_day(*common, recovery_start=recovery, ida1_snapshot=snapshot))
        protected = list(replay_auction_day(*common, recovery_start=recovery, reserve=award, ida1_snapshot=snapshot))
        def safe_schedule(replayed):
            position = replayed["scheduled_mwh"].to_numpy()
            if not award.allow_mode_switch and (
                ((position > 1e-8) & (position < award.down_mw * QUARTER_HOURS - 1e-8)).any()
                or ((position < -1e-8) & (-position < award.up_mw * QUARTER_HOURS - 1e-8)).any()
            ):
                return False
            try:
                state = stress_margins(position, award.up_mw, award.down_mw,
                                       battery, award.duration_periods, award.terminal_margin_mwh)
                return min(state) >= -1e-6
            except ValueError:
                return False

        control_safe = safe_schedule(control[-1])
        if not all(safe_schedule(replay) for replay in protected[1:]):
            raise RuntimeError(f"{day:%Y-%m-%d}: a filled order reduced protected reserve feasibility")
        stress = burst_recovery_cost(protected[-1], award, battery, costs, solver, recovery)
        daily.append({"date": delivery_date, "energy_eur": float(protected[-1]["net_eur"].sum()),
                      "control_energy_eur": float(control[-1]["net_eur"].sum()), "control_can_deliver": control_safe,
                      **vars(stress)})
        if receipts is not None:
            daily[-1].update(simulated_capacity_eur=receipts, offered_mw_intervals=float(sizes.sum()),
                             awarded_mw_intervals=float(awarded.sum()))
        for profile_date, profile in profiles.items():
            if len(profile[0]) != len(rows):
                continue
            for export_first in (True, False):
                summary, ledger = replay_profile(protected[-1], awarded, profile, battery, costs, recovery,
                                                 export_first=export_first)
                keys = {"date": delivery_date, "profile_date": profile_date, "export_first": export_first}
                margin = receipts + daily[-1]["energy_eur"] - daily[-1]["control_energy_eur"] + summary["energy_delta_eur"]
                activation_cases.append({**keys, **summary, "margin_eur": margin if summary["fully_delivered"] else None})
                if delivery_date == profile_date:
                    activation_intervals.append(ledger.assign(**keys))
        control_intervals.append(control[-1][["delivery_utc", "net_eur"]])
        print(f"Replayed {day:%Y-%m-%d} with reserve protection and {stress.activation_cases} activation starts", flush=True)
    if not daily:
        raise ValueError("No matching reserve schedules")
    data = pd.DataFrame(daily)
    report = {"first": data["date"].min(), "last": data["date"].max(), "days": len(data), "solver": solver[0],
              "activation_minutes": args.minutes, "recovery_quarters": recovery_quarters,
              "energy_eur": data["energy_eur"].sum(), "control_energy_eur": data["control_energy_eur"].sum(),
              "unprotected_days_at_risk": int((~data["control_can_deliver"]).sum()),
              "worst_recovery_eur": data["worst_recovery_eur"].max(), "largest_recovery_mwh": data["max_recovery_mwh"].max(),
              "activation_cases": int(data["activation_cases"].sum())}
    if args.market_prices is not None:
        report["capacity_scenario"] = capacity_comparison(offers, data, args.market_prices)
    if simulated is not None:
        totals = {key: float(data[key].sum()) for key in ("simulated_capacity_eur", "offered_mw_intervals", "awarded_mw_intervals")}
        report["curve_award_replay"] = {**totals, "excluded_days": unmatched_awards,
                                      "modeled_margin_eur_under_stress": totals["simulated_capacity_eur"]
                                      + report["energy_eur"] - report["control_energy_eur"] - data["worst_additional_cost_eur"].sum()}
    if profiles:
        if not activation_cases:
            raise ValueError("No complete activation profile shares a delivery day length with the replay")
        cases = pd.DataFrame(activation_cases)
        report["activation_replay"] = {**activation_comparison(cases, len(data)), "profile_source": profile_source,
                                                "excluded_profile_dates": excluded_profiles,
                                                "compressed_profile_intervals": compressed}
        atomic_write(args.output / "activation_replay_cases.csv", cases.to_csv(index=False).encode("utf-8"))
        if activation_intervals:
            ledger = pd.concat(activation_intervals)
            atomic_write(args.output / "activation_replay_intervals.csv", ledger.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "reserve_replay_daily.csv", data.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "energy_only_control.csv", pd.concat(control_intervals).to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "reserve_replay.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in {"baseline": "runs/auction_stack_november_inventory_cap", "reserve": "runs/reserve_recovery_november",
                      "output": "runs/reserve_replay_november", "auctions": "data/fresh/omie_combined.csv",
                      "esios": "data/fresh/esios_combined.csv", "gas": "data/fresh/mibgas_combined.csv"}.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    parser.add_argument("--minutes", type=int, choices=(15, 30, 60), default=60)
    awards = parser.add_mutually_exclusive_group()
    awards.add_argument("--market-prices", type=Path, help="Historical public capacity prices for a full-award sensitivity")
    awards.add_argument("--capacity-awards", type=Path, help="Modeled capacity awards from the public offer curve replay")
    activations = parser.add_mutually_exclusive_group()
    activations.add_argument("--provider-activations", type=Path, help="Replay historical activation paths from provider closing records")
    activations.add_argument("--system-activations", type=Path, help="Replay system activation paths from balancing indicators")
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
