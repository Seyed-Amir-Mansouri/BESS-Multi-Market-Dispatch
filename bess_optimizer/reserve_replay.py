"""Replay later energy trades with reserve protected and price the final charge recovery."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .activation_risk import REPEAT_FIELDS
from .afrr_capacity_hindsight import JointReserve, capacity_menus
from .afrr_energy import EnergyPriceLimits, backup_offers, effective_price_profile, offer_updates, rolling_offer_profile
from .afrr_public import QUOTE_FIELDS, read_curves, whole_capacity_award
from .afrr_energy_hindsight import AFRR_CASH_TERMS, price_hindsight
from .auction_history import report_times
from .auction_stack import AUCTIONS, STACK_LABELS, fit_auction, replay_auction_day
from .balancing import CAPACITY_GATE, CAPACITY_QUANTILE_FIELDS
from .continuous_forecast_study import CALIBRATION_ARCHIVE, TRAIN_ARCHIVE, digest, reproduce_model
from .dispatch import DELIVERY_SOC_COLUMNS, Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import FixedReserve, available_batches, check_continuous_fills, replay_market_cash, solve_benchmark
from .fundamental_history import ARCHIVE_KEY
from .ida1 import BASELINE, AuctionAssumptions, dispatch_after_fills
from .market import afrr_backup_deadline, afrr_capacity_times, continuous_gate
from .omie import atomic_write
from .reserve import PRICE_FIELDS, QUARTER_HOURS, stress_margins
from .reserve_acceptance import bid_quote_choices
from .reserve_activation import ActivationObserver, provider_profiles, replay_profile, system_profiles
from .reserve_commitment import ReserveCommitment
from .rolling_continuous import (CALIBRATED, ORDER_COLUMNS, RECENT, archive_days, forecast_recovery_prices, read_tape, recovery_history,
                                 recovery_premiums, replay_day, reserve_award_time)
from .settlement import energy_settlement, high_power_export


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
        return (costs.marginal_import_eur_mwh * imports.sum() + costs.marginal_export_eur_mwh * exports.sum()
                + costs.high_power_wear_eur_mwh * high_power_export(exports, hours, costs).sum())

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
    verify_quotes = all(field in booked for field in QUOTE_FIELDS)
    if verify_quotes:
        fields.append("quote_eur_mw")
    rounded = "unrounded_award_mw" in auction
    if rounded:
        fields.extend(("unrounded_award_mw", "simulated_price_eur_mw"))
    rows = auction.loc[auction["delivery_utc"].isin(booked["delivery_utc"])]
    aligned = rows.pivot(index="delivery_utc", columns="direction", values=fields).reindex(booked["delivery_utc"])
    columns = pd.MultiIndex.from_product([fields, ["up", "down"]])
    aligned = aligned.reindex(columns=columns)
    volumes = booked[["reserve_up_mw", "reserve_down_mw"]].to_numpy()
    seen_offers = aligned["offer_mw"].to_numpy(dtype=float)
    known = np.isfinite(seen_offers)
    if not np.allclose(seen_offers[known], volumes[known], atol=1e-7, rtol=0):
        raise ValueError("The replayed capacity bids must match the prepared reserve offers")
    if verify_quotes:
        recorded = aligned["quote_eur_mw"].to_numpy(dtype=float)
        expected = booked[list(QUOTE_FIELDS)].map(lambda price: round(price, 2)).to_numpy(dtype=float)
        if not np.allclose(recorded[known], expected[known], atol=1e-7, rtol=0):
            raise ValueError("The replayed capacity prices must match the prepared reserve quotes")
    filled = aligned["simulated_award_mw"].to_numpy(dtype=float)
    cash = aligned["simulated_capacity_eur"].to_numpy(dtype=float)
    verified = aligned["matched"].eq(True).to_numpy() & known & np.isfinite(filled) & np.isfinite(cash)
    if ((volumes > 0) & ~verified).any():
        return None
    if rounded:
        raw = aligned["unrounded_award_mw"].to_numpy(dtype=float)[verified]
        prices = aligned["simulated_price_eur_mw"].to_numpy(dtype=float)[verified]
        if (not np.isfinite([raw, prices]).all() or (raw < 0).any() or (raw > volumes[verified] + 1e-7).any()
                or not np.array_equal(whole_capacity_award(raw), filled[verified])
                or not np.allclose(prices * filled[verified], cash[verified], atol=1e-7, rtol=0)):
            raise ValueError("Rounded reserve awards and payments must agree with the clearing estimates")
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


def compare_offer_cases(cases):
    same_day = cases.loc[cases["date"].eq(cases["profile_date"])]
    passed = same_day.loc[same_day["fully_delivered"] & same_day["original_fully_delivered"]]
    both_orders = passed.groupby("date")["export_first"].nunique()
    paired = passed.loc[passed["date"].isin(both_orders.index[both_orders.eq(2)])]
    totals = paired.groupby("export_first")["price_policy_change_eur"].sum()
    result = {"cases": len(cases), "fully_delivered_cases": int(cases["fully_delivered"].sum()),
              "matched_days": int(paired["date"].nunique()),
              "paired_cash_change_eur": [float(totals.min()), float(totals.max())] if len(totals) else None}
    if len(paired) and "rolling_profit_eur" in paired:
        worst = paired.groupby("date")[["backup_profit_eur", "rolling_profit_eur"]].min().min()
        result["worst_day_profit_eur"] = {"backup": float(worst["backup_profit_eur"]), "rolling": float(worst["rolling_profit_eur"])}
    return result


def energy_hindsight_report(cases):
    matched = cases.groupby("date")["export_first"].nunique()
    paired = cases.loc[cases["date"].isin(matched.index[matched.eq(2)])]
    fields = ["backup_profit_eur", "rolling_profit_eur", "hindsight_profit_eur", "hindsight_upper_eur"]
    totals = paired.groupby("export_first")[fields].sum()
    gaps = totals["hindsight_profit_eur"] - totals["rolling_profit_eur"]
    ranges = {key: [float(totals[key].min()), float(totals[key].max())] for key in fields} if len(totals) else {}
    if len(totals):
        ranges["opportunity_eur"] = [float(gaps.min()), float((totals["hindsight_upper_eur"] - totals["rolling_profit_eur"]).max())]
    return {"matched_days": sorted(paired["date"].unique()), "profit_eur_ranges": ranges,
            "worst_day_profit_eur": paired[fields].min().to_dict() if len(paired) else {}}


def common_capacity_quotes(forecasts, settings, offer_ledgers=()):
    choices = {}
    for folder in forecasts:
        metadata = json.loads((folder / "screen.json").read_text(encoding="utf-8"))
        if (any(metadata[key] != settings[key] for key in ("train_end", "calibration_end"))
                or not metadata["calibration_end"] < metadata["test_start"]
                or metadata["price_feature_cutoff"] not in ("DA", CAPACITY_GATE)):
            raise ValueError("Common quote menus need matching training and calibration cutoffs before evaluation")
        refreshed = metadata["price_feature_cutoff"] == CAPACITY_GATE
        columns = CAPACITY_QUANTILE_FIELDS if refreshed else tuple((field,) for field in PRICE_FIELDS)
        rows = pd.read_csv(folder / "intervals.csv", usecols=["delivery_utc", *(field for side in columns for field in side)])
        stamps = report_times(rows["delivery_utc"])
        if not stamps.is_unique or stamps.isna().any():
            raise ValueError("Common quote menus need complete, unique delivery timestamps")
        for direction, fields in zip(("up", "down"), columns, strict=True):
            for stamp, values in zip(stamps, rows[list(fields)].to_numpy(), strict=True):
                if not np.isfinite(values).all() or (np.diff(values) < 0).any():
                    raise ValueError("Common capacity quotes must come from finite, ordered forecasts")
                levels = bid_quote_choices(values) if refreshed else [round(values[0], 2)]
                choices.setdefault((stamp, direction), set()).update(levels)
    for path in offer_ledgers:
        sizes = ("reserve_up_mw", "reserve_down_mw")
        rows = pd.read_csv(path, usecols=["delivery_utc", "duration_minutes", *sizes, *QUOTE_FIELDS])
        rows = rows.loc[rows["duration_minutes"].eq(15)]
        stamps = report_times(rows["delivery_utc"])
        volumes = rows[list(sizes)].to_numpy()
        if rows.empty or not stamps.is_unique or stamps.isna().any() or not np.isfinite(volumes).all() or (volumes < 0).any():
            raise ValueError("Common capacity offers need unique, valid 15-minute bids")
        for direction, size, field in zip(("up", "down"), sizes, QUOTE_FIELDS, strict=True):
            submitted = rows[size].gt(0)
            for stamp, price in zip(stamps.loc[submitted], rows.loc[submitted, field], strict=True):
                key = stamp, direction
                if key not in choices or not np.isfinite(price) or abs(price - round(price, 2)) > 1e-8:
                    raise ValueError("Each added capacity quote needs a forecast interval and a valid cent price")
                choices[key].add(round(price, 2))
    return {key: tuple(sorted(levels)) for key, levels in choices.items()}


def run(args):
    if bool(args.continuous_archive) != bool(args.continuous_policy):
        raise ValueError("Supply both the continuous trade archive and the recorded continuous policy")
    if args.hindsight_seconds is not None and (args.hindsight_seconds <= 0 or not args.continuous_archive
            or not (args.system_activations or args.provider_activations)):
        raise ValueError("Hindsight comparison needs a positive time limit, continuous trades and activation history")
    if args.soc_feedback and not (args.system_activations or args.provider_activations):
        raise ValueError("Charge feedback comparison needs activation history")
    if (args.corrective_trades or args.cost_aware_correction) and not args.soc_feedback:
        raise ValueError("Correction comparisons require --soc-feedback")
    if args.energy_price_limits and not (args.capacity_awards and (args.provider_activations or args.system_activations)):
        raise ValueError("aFRR energy offer sensitivity needs modeled awards and observed activation profiles")
    if args.roll_energy_offers and not args.energy_price_limits:
        raise ValueError("Rolling aFRR energy offers require --energy-price-limits")
    if args.energy_price_hindsight and not args.roll_energy_offers:
        raise ValueError("The aFRR energy price benchmark requires --roll-energy-offers")
    if bool(args.joint_curves) != (args.joint_hindsight_seconds is not None):
        raise ValueError("Joint hindsight requires capacity curves and a solve time per delivery case")
    if args.joint_curves and (not args.roll_energy_offers or args.joint_hindsight_seconds <= 0 or args.minutes != 15):
        raise ValueError("Joint hindsight requires 15-minute reserve, rolling energy offers and a positive solve time")
    if args.joint_capacity_forecasts and not args.joint_curves:
        raise ValueError("Common capacity quotes require a joint hindsight comparison")
    if args.joint_capacity_offers and not args.joint_capacity_forecasts:
        raise ValueError("Add the shared forecast menu when including recorded capacity offers in joint hindsight")
    with (ZipFile(args.continuous_archive) if args.continuous_archive else nullcontext()) as tape:
        run_replay(args, tape)


def run_replay(args, book):
    compare_correction = args.corrective_trades or args.cost_aware_correction
    energy_limits = (EnergyPriceLimits(**json.loads(args.energy_price_limits.read_text(encoding="utf-8-sig")))
                     if args.energy_price_limits else None)
    settings = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    screen = json.loads((args.reserve / "reserve_screen.json").read_text(encoding="utf-8"))
    benchmark_quotes = None
    if args.joint_capacity_forecasts:
        if "repeat_call_guard" not in screen:
            raise ValueError("Use repeated-call protection in both the common quote benchmark and the reserve policy")
        benchmark_quotes = common_capacity_quotes(args.joint_capacity_forecasts, settings, args.joint_capacity_offers or ())
    recovery_quarters = screen.get("recovery_quarters", 0)
    if not recovery_quarters:
        raise ValueError("Prepare reserve offers with --recovery-quarters before testing same-day charge recovery")
    asset, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    params = settings["auction_stack"]
    quote_quantiles = tuple(params.get("quote_quantiles", ()))
    quote_seconds = params.get("quote_seconds", 5.)
    assumptions = AuctionAssumptions(**params["assumptions"])
    tolerance, risk = params["max_terminal_error_mwh"], params["risk_weight"]
    solver = make_solver(args.solver)
    hindsight = None
    if args.hindsight_seconds is not None:
        hindsight = make_solver(args.solver)
        option = "TimeLimit" if hindsight[0] == "gurobi" else "time_limit"
        hindsight[1].options[option] = args.hindsight_seconds
    if args.joint_curves:
        joint_solver = make_solver(args.solver)
        option = "TimeLimit" if joint_solver[0] == "gurobi" else "time_limit"
        joint_solver[1].options[option] = args.joint_hindsight_seconds
        curves = pd.concat([read_curves(path) for path in args.joint_curves], ignore_index=True)
        if curves["date"].nunique() != len(args.joint_curves):
            raise ValueError("Select one aFRR capacity curve revision per day")
        capacity_books = dict(tuple(curves.groupby(["delivery_utc", "direction"])))
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    model, continuous_study = None, None
    if book is not None:
        policy = json.loads((args.continuous_policy / "run.json").read_text(encoding="utf-8"))
        config = policy["rolling_continuous"]
        if digest(args.continuous_archive) != config["archive_sha256"]:
            raise ValueError("Continuous replay needs the same trade archive as the recorded policy")
        keys = ("train_end", "calibration_end")
        if (asset != Battery(**policy["battery"]) or costs != TradingCosts(**policy["costs"])
                or any(settings[key] != policy[key] for key in keys)
                or settings.get(ARCHIVE_KEY, {}).get("sha256") != policy.get(ARCHIVE_KEY, {}).get("sha256")
                or any(params[key] != policy["auction_stack"][key] for key in ("assumptions", "risk_weight", "max_terminal_error_mwh"))
                or quote_quantiles != tuple(policy["auction_stack"].get("quote_quantiles", ()))
                or (quote_quantiles and quote_seconds != policy["auction_stack"].get("quote_seconds", 5.))):
            raise ValueError("The reserve and continuous replays must use the same battery, training dates and trading assumptions")
        continuous = replace(assumptions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=config["volume_share"],
                             quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"])
        if CALIBRATED in policy["auction_stack"].get("strategies", ()):
            continuous_study = json.loads((args.continuous_policy / "continuous_forecast_study.json").read_text(encoding="utf-8"))
            if (not continuous_study["first"] <= settings["test_start"] <= settings["test_end"] <= continuous_study["last"]
                    or settings["forecast_mode"] != policy["forecast_mode"]):
                raise ValueError("Use the same evaluation dates and auction forecasting method as the continuous study")
            hashes = {name: digest(getattr(args, name)) for name in ("auctions", "esios", "gas")}
            model = reproduce_model(continuous_study, args.train_archive, args.calibration_archive, hashes, auctions, config,
                                    pd.Timestamp(continuous_study["first"]))
        tape_names, history = archive_days(book), recovery_history(archive, auctions)
    elif args.cost_aware_correction or energy_limits is not None:
        history = recovery_history(archive, auctions)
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
    if args.joint_curves:
        capacity_replay = simulated.set_index(["delivery_utc", "direction"])
        if not capacity_replay.index.is_unique:
            raise ValueError("Joint hindsight needs one verified reserve clearing per interval and direction")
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
    names += [c for c in DELIVERY_SOC_COLUMNS if c in dispatch]
    baseline = dispatch.loc[dispatch["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    ida1 = dispatch.loc[dispatch["strategy"].eq(STACK_LABELS[0])].sort_values("delivery_utc")
    daily, control_intervals, unmatched_awards = [], [], []
    fractional_awards = []
    activation_cases, activation_intervals, rolling_intervals = [], [], []
    missing_tape, missing_prior, orders, combined, bounds = [], [], [], [], []
    feedback_cases, feedback_decisions, feedback_intervals = [], [], []
    corrective_cases, corrective_decisions = [], []
    energy_quotes, energy_cases, updated_quotes, rolling_cases = [], [], [], []
    price_hindsight_cases, hindsight_quotes = [], []
    joint_cases = []
    if energy_limits is not None:
        proof = pd.read_csv(args.reserve / "reserve_daily.csv")
        issue_times = proof.loc[proof["duration_minutes"].eq(args.minutes)].set_index("date")["last_position_issue_utc"]
        if not issue_times.index.is_unique:
            raise ValueError("aFRR offer pricing needs one confirmed energy position time per day")
    for day, booked in offers.groupby("date", sort=True):
        delivery_date = day.date().isoformat()
        if book is not None and day not in tape_names:
            missing_tape.append(delivery_date)
            continue
        rows = baseline.loc[baseline["date"].eq(day), names].reset_index(drop=True)
        if not pd.DatetimeIndex(rows["delivery_utc"]).equals(pd.DatetimeIndex(booked["delivery_utc"])):
            raise ValueError(f"{day:%Y-%m-%d}: energy schedule and reserve intervals do not align")
        battery = battery_for_delivery(asset, rows)
        if battery != battery_for_delivery(asset, booked):
            raise ValueError(f"{day:%Y-%m-%d}: reserve offers use different battery charge endpoints")
        sizes = booked[["reserve_up_mw", "reserve_down_mw"]].to_numpy()
        awarded, receipts = sizes, None
        if simulated is not None:
            priced = replayed_awards(simulated, booked)
            if priced is None:
                unmatched_awards.append(delivery_date)
                continue
            awarded, receipts = priced
            if energy_limits is not None and not np.allclose(awarded, np.rint(awarded), rtol=0, atol=1e-7):
                # The clearing proxy can split a MW. The backup energy quote
                # replay takes whole-MW awards.
                fractional_awards.append(delivery_date)
                continue
        repeat = screen.get("repeat_call_guard", {})
        duty = booked[list(REPEAT_FIELDS)].to_numpy() if repeat else None
        award = ReserveCommitment(awarded[:, 0], awarded[:, 1], args.minutes // 15,
                                  screen["terminal_margin_mwh"], screen["allow_mode_switch"], duty,
                                  combine_full_call=repeat.get("combine_full_call", False),
                                  mode_specific_efficiency=repeat.get("mode_specific_efficiency", False))
        recovery = len(rows) - recovery_quarters
        if award.recovery_start > recovery:
            raise ValueError("Reserve remains active during the planned charge recovery window")
        snapshot = ida1.loc[ida1["date"].eq(day)]
        if not np.allclose(snapshot["scheduled_mwh"], booked["scheduled_mwh"], atol=1e-6, rtol=0):
            raise ValueError(f"{day:%Y-%m-%d}: reserve was prepared from a different IDA1 position")
        common = (rows, stages, day, battery, costs, assumptions, solver, risk, tolerance)
        common_options = {"recovery_start": recovery, "ida1_snapshot": snapshot, "quote_quantiles": quote_quantiles,
                          "quote_seconds": quote_seconds}
        control = list(replay_auction_day(*common, **common_options))
        protected = list(replay_auction_day(*common, reserve=award, **common_options))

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
                return min(state) >= -1e-6 and (duty is None or award.baseline_is_feasible(
                    position, np.full(len(rows), QUARTER_HOURS), battery, recovery, tolerance))
            except ValueError:
                return False

        if not all(safe_schedule(replay) for replay in protected[1:]):
            raise RuntimeError(f"{day:%Y-%m-%d}: a filled order reduced protected reserve feasibility")
        direct_control, direct_protected = control[-1], protected[-1]
        tape = {}
        protected_orders = []
        continuous_changes = {}
        if book is not None:
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            # Keep the same terminal recovery window across the paired strategies.
            first_recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            if first_recovery > recovery:
                raise ValueError("Prepare reserve offers whose recovery window starts after the last continuous close")
            use_prior_session = config.get("prior_session_tape", True)
            preceding = tape_names.get(day - pd.Timedelta(days=1)) if use_prior_session else None
            if use_prior_session and preceding is None:
                missing_prior.append(delivery_date)
            tape, untimed = read_tape(book, tape_names[day], timeline, prior_session=preceding)
            premiums = recovery_premiums(history, day)
            mode = CALIBRATED if model is not None else RECENT
            common_options["price_model"] = model
            replay_args = (rows, day, stages, tape, premiums, battery, costs, assumptions, continuous, solver,
                           risk, tolerance, mode, config["slippage_eur_mwh"])
            no_reserve, control_orders = replay_day(*replay_args, **common_options)
            with_reserve, protected_orders = replay_day(*replay_args, reserve=award, **common_options)
            if not safe_schedule(with_reserve):
                raise RuntimeError(f"{day:%Y-%m-%d}: continuous trading reduced protected reserve feasibility")
            continuous_changes = {"auctions_control_eur": float(direct_control["net_eur"].sum()),
                                  "auctions_protected_eur": float(direct_protected["net_eur"].sum()),
                                  "untimed_trades_excluded": untimed}
            for label, field, result, ledger in (("Energy only", "energy_only", no_reserve, control_orders),
                                                  ("Energy and reserve", "energy_and_reserve", with_reserve, protected_orders)):
                combined.append(result.assign(date=delivery_date, strategy=label, reserve_up_mw=award.up_mw,
                                              reserve_down_mw=award.down_mw, ida1_schedule_mwh=booked["scheduled_mwh"].to_numpy(),
                                              recovery_period=np.arange(len(timeline)) >= recovery,
                                              modeled_award_known_at=reserve_award_time(day)))
                continuous_changes[f"{field}_continuous_mwh"] = sum(abs(row["filled_mwh"]) for row in ledger)
                orders.extend({**row, "strategy": label, "date": delivery_date} for row in ledger)
            direct_control, direct_protected = no_reserve, with_reserve
        elif args.soc_feedback:
            replay_args = (rows, day, stages, {}, np.zeros(2), battery, costs, assumptions, assumptions, solver,
                           risk, tolerance, None, 0.)
        late_prices = None
        if args.cost_aware_correction:
            late_prices = forecast_recovery_prices(history, day, pd.DatetimeIndex(rows["delivery_utc"]),
                                                   rows["price_eur_mwh"].to_numpy(), recovery)
        stress = burst_recovery_cost(direct_protected, award, battery, costs, solver, recovery)
        daily.append({"date": delivery_date, "energy_eur": float(direct_protected["net_eur"].sum()),
                      "control_energy_eur": float(direct_control["net_eur"].sum()), "control_can_deliver": safe_schedule(direct_control),
                      **continuous_changes,
                      **vars(stress)})
        if receipts is not None:
            daily[-1].update(simulated_capacity_eur=receipts, offered_mw_intervals=float(sizes.sum()),
                             awarded_mw_intervals=float(awarded.sum()))
        if energy_limits is not None:
            periods = pd.DatetimeIndex(rows["delivery_utc"])
            prices = forecast_recovery_prices(history, day, periods, rows["price_eur_mwh"].to_numpy(), recovery)
            decision = pd.Timestamp(afrr_backup_deadline(day.date())).tz_convert("UTC") - pd.Timedelta(minutes=5)
            position_time = pd.Timestamp(issue_times.at[delivery_date])
            if not awarded.any() and pd.isna(position_time):
                quotes, ledger = np.full(awarded.shape, np.nan), []
            else:
                quotes, ledger = backup_offers(
                    day.date(), periods, booked["scheduled_mwh"].to_numpy(), awarded, battery, costs, prices[recovery:],
                    energy_limits, award_received_at=reserve_award_time(day), position_known_at=position_time, decision_at=decision,
                )
            energy_quotes.extend(ledger)
            if args.roll_energy_offers:
                updates = offer_updates(day.date(), periods, booked["scheduled_mwh"].to_numpy(), direct_protected,
                                        protected_orders, awarded, position_time)
            if args.joint_curves and delivery_date in profiles:
                qualified = (screen["max_up_mw"], screen["max_down_mw"])
                menus = capacity_menus(periods, capacity_books, capacity_replay, sizes, qualified, recovery, benchmark_quotes)
                joint_batches = tuple(available_batches(day, periods, stages, tape, rows["price_eur_mwh"].to_numpy(),
                                                        battery, assumptions, continuous if book is not None else assumptions,
                                                        config["slippage_eur_mwh"] if book is not None else 0.,
                                                        reserve_known_at=reserve_award_time(day), quote_quantiles=quote_quantiles,
                                                        continuous_model=model, include_ida1=True))
                if book is not None:
                    submitted = pd.DataFrame(protected_orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                    check_continuous_fills(day, periods, rows, direct_protected, joint_batches, submitted, continuous.fee_eur_mwh)
        for profile_date, profile in profiles.items():
            if len(profile[0]) != len(rows):
                continue
            for export_first in (True, False):
                summary, ledger = replay_profile(direct_protected, awarded, profile, battery, costs, recovery,
                                                 export_first=export_first)
                keys = {"date": delivery_date, "profile_date": profile_date, "export_first": export_first}
                margin = receipts + daily[-1]["energy_eur"] - daily[-1]["control_energy_eur"] + summary["energy_delta_eur"]
                activation_cases.append({**keys, **summary, "margin_eur": margin if summary["fully_delivered"] else None})
                if energy_limits is not None:
                    filtered = effective_price_profile(profile, quotes)
                    priced, backup_ledger = replay_profile(direct_protected, awarded, filtered, battery, costs, recovery,
                                               export_first=export_first)
                    energy_cases.append({**keys, **priced, "original_fully_delivered": summary["fully_delivered"],
                                         "original_requested_mwh": summary["requested_mwh"],
                                         "original_energy_delta_eur": summary["energy_delta_eur"],
                                         "price_policy_change_eur": priced["energy_delta_eur"] - summary["energy_delta_eur"]})
                    if args.roll_energy_offers:
                        updated, bid_ledger = rolling_offer_profile(updates, periods, profile, quotes, awarded, battery,
                                                                   costs, prices[recovery:], energy_limits, export_first=export_first)
                        rolled, rolling_ledger = replay_profile(direct_protected, awarded, updated, battery, costs, recovery,
                                                               export_first=export_first)
                        base_profit = receipts + daily[-1]["energy_eur"]
                        rolling_cases.append({**keys, **rolled, "original_fully_delivered": priced["fully_delivered"],
                                              "backup_profit_eur": base_profit + priced["energy_delta_eur"],
                                              "rolling_profit_eur": base_profit + rolled["energy_delta_eur"],
                                              "price_policy_change_eur": rolled["energy_delta_eur"] - priced["energy_delta_eur"]})
                        if delivery_date == profile_date:
                            updated_quotes.extend({**keys, **entry} for entry in bid_ledger)
                            rolling_intervals.append(rolling_ledger.assign(**keys))
                            if args.joint_curves and rolled["fully_delivered"] and priced["fully_delivered"]:
                                capacity_gate, _ = afrr_capacity_times(day.date())
                                reserve = JointReserve(pd.Timestamp(capacity_gate), menus, *profile, energy_limits, export_first,
                                                       screen["allow_mode_switch"], screen["terminal_margin_mwh"],
                                                       duty if benchmark_quotes is not None else None,
                                                       award.combine_full_call if benchmark_quotes is not None else False,
                                                       award.mode_specific_efficiency if benchmark_quotes is not None else False)
                                up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
                                ceiling = solve_benchmark(rows["price_eur_mwh"].to_numpy(), up, down, joint_batches, recovery,
                                                          tolerance, battery, costs, assumptions.final_import_fee_eur_mwh, joint_solver,
                                                          joint_reserve=reserve, fractional_lots=args.joint_fractional_lots)
                                policy = rolling_cases[-1]
                                floor = max(policy["rolling_profit_eur"], policy["backup_profit_eur"])
                                solution = ceiling
                                if joint_batches and (solution.feasible_eur is None or solution.feasible_eur < floor):
                                    # Day-ahead and aFRR alone form a feasible subset of the wider benchmark.
                                    subset = solve_benchmark(rows["price_eur_mwh"].to_numpy(), up, down, (), recovery, tolerance,
                                                             battery, costs, assumptions.final_import_fee_eur_mwh, joint_solver,
                                                             joint_reserve=reserve)
                                    if subset.feasible_eur is not None and subset.feasible_eur > floor:
                                        solution = subset
                                best = max(floor, solution.feasible_eur) if solution.feasible_eur is not None else floor
                                if ceiling.upper_eur < best - .02:
                                    raise RuntimeError(f"{delivery_date}: joint hindsight excludes the paired strategy")
                                joint_cases.append({**keys, "backup_profit_eur": policy["backup_profit_eur"],
                                                    "rolling_profit_eur": policy["rolling_profit_eur"],
                                                    "hindsight_profit_eur": best, "hindsight_upper_eur": max(best, ceiling.upper_eur),
                                                    "solver_feasible_eur": solution.feasible_eur, "capacity_products": len(menus),
                                                    "day_ahead_and_reserve_only": solution is not ceiling,
                                                    "strategy_capacity_eur": receipts, "solver_capacity_eur": solution.capacity_eur,
                                                    "strategy_awarded_mw_intervals": float(awarded.sum()),
                                                    "solver_awarded_mw_intervals": solution.awarded_mw_intervals})
                                if args.market_cash:
                                    actual = replay_market_cash(direct_protected, capacity_eur=receipts,
                                                                activation_eur=rolled["activation_eur"],
                                                                imbalance_eur=rolling_ledger["imbalance_eur"].sum(),
                                                                net_eur=policy["rolling_profit_eur"])
                                    reference = solution.market_cash
                                    if solution.feasible_eur is None or solution.feasible_eur < floor:
                                        reference = actual if floor == policy["rolling_profit_eur"] else replay_market_cash(
                                            direct_protected, capacity_eur=receipts, activation_eur=priced["activation_eur"],
                                            imbalance_eur=backup_ledger["imbalance_eur"].sum(), net_eur=floor)
                                    joint_cases[-1].update({f"strategy_{field}_eur": value for field, value in actual.items()})
                                    joint_cases[-1].update({f"hindsight_{field}_eur": value for field, value in reference.items()})
                            if args.energy_price_hindsight and rolled["fully_delivered"] and priced["fully_delivered"]:
                                price_bound, oracle = price_hindsight(direct_protected, awarded, profile, battery, costs,
                                                                      recovery, energy_limits, solver, export_first=export_first)
                                if price_bound.feasible_eur is None:
                                    raise RuntimeError("The aFRR price benchmark did not find a feasible set of offers")
                                metered_base = direct_protected[list(AFRR_CASH_TERMS[1:])].sum().to_numpy() @ [1, -1, -1, -1]
                                fixed_cash = base_profit - metered_base
                                best = float(fixed_cash + price_bound.feasible_eur)
                                policy = rolling_cases[-1]
                                if best < max(policy["backup_profit_eur"], policy["rolling_profit_eur"]) - .01:
                                    raise RuntimeError("The aFRR price benchmark excluded a paired replay strategy")
                                price_hindsight_cases.append({**keys, "backup_profit_eur": policy["backup_profit_eur"],
                                                              "rolling_profit_eur": policy["rolling_profit_eur"],
                                                              "hindsight_profit_eur": best,
                                                              "hindsight_upper_eur": float(fixed_cash + price_bound.upper_eur)})
                                accepted, _ = effective_price_profile(profile, oracle)
                                hindsight_quotes.extend({**keys, "delivery_utc": periods[t], "direction": "up" if side == 0 else "down",
                                                         "offered_mw": awarded[t, side], "limit_eur_mwh": oracle[t, side],
                                                         "requested_mwh": QUARTER_HOURS * awarded[t, side] * accepted[t, side]}
                                                        for t, side in np.argwhere(awarded > 0))
                if delivery_date == profile_date:
                    activation_intervals.append(ledger.assign(**keys))
                    if args.soc_feedback:
                        observer = ActivationObserver(award, *profile, export_first)
                        adjusted, adjusted_orders = replay_day(*replay_args, reserve=award, activation_observer=observer, **common_options)
                        feedback_profit = float(adjusted["net_eur"].sum() + receipts)
                        fixed_profit = float(daily[-1]["energy_eur"] + receipts + summary["energy_delta_eur"])
                        change = adjusted["scheduled_mwh"].to_numpy() - direct_protected["scheduled_mwh"].to_numpy()
                        records = pd.DataFrame(observer.records)
                        blocked = int((~records["position_supports_reserve"]).sum()) if len(records) else 0
                        feedback_cases.append({**keys, **observer.result, "protected_fully_delivered": summary["fully_delivered"],
                                               "protected_eur": fixed_profit, "feedback_eur": feedback_profit,
                                               "changed_schedule_mwh": float(np.abs(change).sum()),
                                               "continuous_filled_mwh": sum(abs(row["filled_mwh"]) for row in adjusted_orders),
                                               "guard_blocks": blocked})
                        if len(records):
                            feedback_decisions.append(records.assign(**keys))
                        feedback_intervals.append(adjusted.assign(**keys))
                        if compare_correction:
                            repair, candidate = observer, adjusted
                            if blocked:
                                repair = ActivationObserver(award, *profile, export_first, corrective_trades=True,
                                                            recovery_prices=late_prices)
                                candidate, _ = replay_day(*replay_args, reserve=award, activation_observer=repair, **common_options)
                            corrective_cases.append({**keys, **repair.result, "feedback_fully_delivered": observer.result["fully_delivered"],
                                                     "feedback_eur": feedback_profit, "corrective_eur": float(candidate["net_eur"].sum() + receipts)})
                            corrective_decisions.extend({**row, **keys} for row in repair.records if not row["position_supports_reserve"])
                    correction = ledger.loc[ledger["recovery_period"], "deviation_mwh"].to_numpy()
                    one_direction = not ((correction > 1e-8).any() and (correction < -1e-8).any())
                    if hindsight is not None and export_first and summary["fully_delivered"] and one_direction:
                        anchor = rows["price_eur_mwh"].to_numpy()
                        batches = tuple(available_batches(day, timeline, stages, tape, anchor, battery, assumptions,
                                                          continuous, config["slippage_eur_mwh"], reserve_known_at=reserve_award_time(day),
                                                          quote_quantiles=quote_quantiles, continuous_model=model))
                        if model is not None:
                            submitted = pd.DataFrame(protected_orders, columns=["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                            check_continuous_fills(day, timeline, rows, direct_protected, batches, submitted, continuous.fee_eur_mwh)
                        trading_cash = (direct_protected["da_trade_eur"] + direct_protected["ida1_trade_eur"]
                                        - direct_protected["ida1_fee_eur"] - direct_protected["da_revenue_tax_eur"]
                                        - direct_protected["ida1_revenue_tax_eur"]).sum()
                        reserve = FixedReserve(snapshot["scheduled_mwh"].to_numpy(), float(trading_cash), receipts,
                                               awarded, *profile, export_first)
                        up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
                        ceiling = solve_benchmark(anchor, up, down, batches, recovery, tolerance, battery, costs,
                                                  assumptions.final_import_fee_eur_mwh, hindsight,
                                                  fixed_reserve=reserve, fractional_lots=True)
                        replay_profit = float(daily[-1]["energy_eur"] + receipts + summary["energy_delta_eur"])
                        if ceiling.upper_eur < replay_profit - 0.02:
                            raise RuntimeError(f"{delivery_date}: hindsight ceiling does not contain the replay profit")
                        feasible = max(replay_profit, ceiling.feasible_eur) if ceiling.feasible_eur is not None else replay_profit
                        bounds.append({"date": delivery_date, "replay_eur": replay_profit, "feasible_eur": feasible,
                                       "upper_eur": max(ceiling.upper_eur, feasible)})
        tax_columns = [column for column in direct_control if column.endswith("_revenue_tax_eur")]
        control_intervals.append(direct_control[["delivery_utc", "net_eur"]].assign(
            net_eur_before_revenue_tax=direct_control["net_eur"] + direct_control[tax_columns].sum(axis=1),
        ))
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
    if "repeat_call_guard" in screen:
        report["repeat_call_guard"] = screen["repeat_call_guard"]
    if "solve_budget" in screen:
        report["solve_budget"] = screen["solve_budget"]
    if "capacity_gate_forecast" in screen:
        report["capacity_gate_forecast"] = screen["capacity_gate_forecast"]
        report["capacity_payment_model"] = screen["capacity_payment_model"]
    if "capacity_book_scenarios" in screen:
        report["capacity_book_scenarios"] = screen["capacity_book_scenarios"]
    if combined:
        report["continuous_replay"] = {**config, "replayed_days": len(data), "missing_trade_dates": missing_tape,
                                       "prior_session_tape": config.get("prior_session_tape", True),
                                       "missing_prior_session_dates": missing_prior,
                                       "untimed_trades_excluded": int(data["untimed_trades_excluded"].sum()),
                                       "energy_only_increment_eur": float(report["control_energy_eur"] - data["auctions_control_eur"].sum()),
                                       "energy_and_reserve_increment_eur": float(report["energy_eur"] - data["auctions_protected_eur"].sum()),
                                       "energy_only_filled_mwh": float(data["energy_only_continuous_mwh"].sum()),
                                       "energy_and_reserve_filled_mwh": float(data["energy_and_reserve_continuous_mwh"].sum())}
        if continuous_study is not None:
            report["continuous_replay"].update(quote_policy=CALIBRATED, fit=continuous_study["fit"],
                                               forecast_study_inputs_sha256=continuous_study["inputs_sha256"])
        atomic_write(args.output / "combined_dispatch.csv", pd.concat(combined).to_csv(index=False).encode("utf-8"))
        order_fields = ["date", *ORDER_COLUMNS]
        atomic_write(args.output / "continuous_orders.csv", pd.DataFrame(orders, columns=order_fields).to_csv(index=False).encode("utf-8"))
    if args.market_prices is not None:
        report["capacity_scenario"] = capacity_comparison(offers, data, args.market_prices)
    if simulated is not None:
        totals = {key: float(data[key].sum()) for key in ("simulated_capacity_eur", "offered_mw_intervals", "awarded_mw_intervals")}
        report["curve_award_replay"] = {**totals, "excluded_days": sorted(unmatched_awards + fractional_awards),
                                      "fractional_award_days": fractional_awards,
                                      "modeled_margin_eur_under_stress": totals["simulated_capacity_eur"]
                                      + report["energy_eur"] - report["control_energy_eur"] - data["worst_additional_cost_eur"].sum()}
        if "unrounded_award_mw" in simulated:
            report["curve_award_replay"]["award_rounding"] = "nearest MW"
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
    if hindsight is not None:
        if not bounds:
            raise ValueError("The hindsight comparison requires at least one fully delivered same-day activation path")
        gap = pd.DataFrame(bounds)
        totals = gap.drop(columns="date").sum().to_dict()
        report["fixed_award_hindsight"] = {**totals, "time_limit_per_day_seconds": args.hindsight_seconds,
                                            "tested_delivery_days": gap["date"].tolist(),
                                            "excluded_delivery_days": sorted(set(data["date"]) - set(gap["date"])),
                                            "gap_upper_fraction": (totals["upper_eur"] - totals["replay_eur"]) / totals["upper_eur"]
                                            if totals["upper_eur"] > 0 else None,
                                            "gap_lower_fraction": (totals["feasible_eur"] - totals["replay_eur"]) / totals["feasible_eur"]
                                            if totals["feasible_eur"] > 0 else None}
        atomic_write(args.output / "fixed_award_hindsight.csv", gap.to_csv(index=False).encode("utf-8"))
    if energy_limits is not None:
        cases = pd.DataFrame(energy_cases)
        report["energy_offer_sensitivity"] = {**compare_offer_cases(cases),
                                              "offered_mw_intervals": float(sum(row["offered_mw"] for row in energy_quotes)),
                                              "clipped_quotes": sum(bool(row["price_was_clipped"]) for row in energy_quotes),
                                              "profile_source": profile_source, "limits": vars(energy_limits),
                                              "award_timing": "normal schedule, no receipt time", "acceptance": "quarter-hour effective-price proxy"}
        atomic_write(args.output / "afrr_energy_offers.csv", pd.DataFrame(energy_quotes).to_csv(index=False).encode("utf-8"))
        atomic_write(args.output / "afrr_energy_offer_cases.csv", cases.to_csv(index=False).encode("utf-8"))
        if rolling_intervals:
            ledger = pd.concat(rolling_intervals, ignore_index=True)
            atomic_write(args.output / "afrr_energy_rolling_intervals.csv", ledger.to_csv(index=False).encode("utf-8"))
        if args.roll_energy_offers:
            cases = pd.DataFrame(rolling_cases)
            report["rolling_energy_offers"] = {**compare_offer_cases(cases), "matched_quote_cases": len(updated_quotes),
                                               "retained_backup_cases": sum(1 for row in updated_quotes if row["used_backup"]),
                                               "changed_quote_cases": sum(1 for row in updated_quotes
                                                                          if row["limit_eur_mwh"] != row["backup_eur_mwh"])}
            atomic_write(args.output / "afrr_energy_updates.csv", pd.DataFrame(updated_quotes).to_csv(index=False).encode("utf-8"))
            atomic_write(args.output / "afrr_energy_rolling_cases.csv", cases.to_csv(index=False).encode("utf-8"))
            if args.energy_price_hindsight:
                if not price_hindsight_cases:
                    raise ValueError("No same-day activation profiles could be matched for aFRR price hindsight")
                bounds = pd.DataFrame(price_hindsight_cases)
                report["energy_price_hindsight"] = energy_hindsight_report(bounds)
                if not report["energy_price_hindsight"]["matched_days"]:
                    raise ValueError("The aFRR price benchmark needs both activation orders on at least one delivery date")
                atomic_write(args.output / "afrr_energy_price_hindsight.csv", bounds.to_csv(index=False).encode("utf-8"))
                atomic_write(args.output / "afrr_energy_price_hindsight_quotes.csv", pd.DataFrame(hindsight_quotes).to_csv(index=False).encode("utf-8"))
    if args.joint_curves:
        if not joint_cases:
            raise ValueError("Joint hindsight requires a matching activation path with full delivery and recovery")
        bounds = pd.DataFrame(joint_cases)
        joint_report = energy_hindsight_report(bounds)
        if not joint_report["matched_days"]:
            raise ValueError("Joint hindsight needs both within-quarter activation orders on matching dates")
        # Preserve each activation order when computing its percentage rather than mixing bounds from different paths.
        totals = bounds.loc[bounds["date"].isin(joint_report["matched_days"])].groupby("export_first").sum(numeric_only=True)
        lows = 1 - totals["rolling_profit_eur"] / totals["hindsight_profit_eur"]
        highs = 1 - totals["rolling_profit_eur"] / totals["hindsight_upper_eur"]
        finite_gap = (totals[["hindsight_profit_eur", "hindsight_upper_eur"]] > 0).all().all()
        report["joint_hindsight"] = {**joint_report, "gap_fraction_range": [float(lows.min()), float(highs.max())] if finite_gap else None,
                                     "continuous": book is not None, "fractional_lots": args.joint_fractional_lots,
                                     "time_limit_seconds": args.joint_hindsight_seconds, "solver": joint_solver[0],
                                     "recovery": "matched activation replay rule", "single_call_protection": True}
        if benchmark_quotes is not None:
            report["joint_hindsight"].update(common_capacity_quote_forecasts=[path.name for path in args.joint_capacity_forecasts],
                                             repeat_call_protection=True,
                                             combined_call_protection=screen["repeat_call_guard"].get("combine_full_call", False))
            if screen["repeat_call_guard"].get("mode_specific_efficiency"):
                report["joint_hindsight"]["mode_specific_efficiency"] = True
            if args.joint_capacity_offers:
                report["joint_hindsight"]["common_capacity_offer_sha256"] = [digest(path) for path in args.joint_capacity_offers]
        atomic_write(args.output / "joint_hindsight.csv", bounds.to_csv(index=False).encode("utf-8"))
    if args.soc_feedback:
        if not feedback_cases:
            raise ValueError("Charge feedback requires at least one matched same-day activation path")
        cases = pd.DataFrame(feedback_cases)
        delivered = cases.loc[cases["fully_delivered"] & cases["protected_fully_delivered"]]
        matched_orders = delivered.groupby("date")["export_first"].nunique()
        paired = delivered.loc[delivered["date"].isin(matched_orders.index[matched_orders.eq(2)])]
        decision_data = pd.concat(feedback_decisions, ignore_index=True) if feedback_decisions else pd.DataFrame()
        totals = paired.groupby("export_first")[["protected_eur", "feedback_eur"]].sum()
        report["soc_feedback"] = {"tested_days": cases["date"].nunique(), "cases": len(cases),
                                  "continuous_enabled": book is not None,
                                  "delivered_cases": int(cases["fully_delivered"].sum()), "profit_comparison_days": paired["date"].nunique(),
                                  "cases_with_changed_schedule": int(cases["changed_schedule_mwh"].gt(1e-7).sum()),
                                  "guard_blocks": int(cases["guard_blocks"].sum()), "decisions": len(decision_data),
                                  "best_delta_eur": float((totals["feedback_eur"] - totals["protected_eur"]).max()) if len(paired) else None,
                                  "worst_delta_eur": float((totals["feedback_eur"] - totals["protected_eur"]).min()) if len(paired) else None}
        atomic_write(args.output / "soc_feedback_cases.csv", cases.to_csv(index=False).encode("utf-8"))
        atomic_write(args.output / "soc_feedback_decisions.csv", decision_data.to_csv(index=False).encode("utf-8"))
        intervals = pd.concat(feedback_intervals)
        atomic_write(args.output / "soc_feedback_intervals.csv", intervals.to_csv(index=False).encode("utf-8"))
    if compare_correction:
        repaired = pd.DataFrame(corrective_cases)
        selected = repaired.loc[repaired["fully_delivered"] & repaired["feedback_fully_delivered"]]
        matched_orders = selected.groupby("date")["export_first"].nunique()
        paired = selected.loc[selected["date"].isin(matched_orders.index[matched_orders.eq(2)])]
        change = (paired["corrective_eur"] - paired["feedback_eur"]).groupby(paired["export_first"]).sum()
        decision_fields = ["date", "profile_date", "export_first", "decision_utc", "stage", "soc_observed_at",
                           "observed_soc_mwh", "scheduled_soc_mwh", "completed_periods", "position_supports_reserve", "delivery_at_risk",
                           "corrective_offered_mwh", "corrective_filled_mwh", "corrective_restored_margin"]
        repairs = pd.DataFrame(corrective_decisions, columns=decision_fields)
        report["corrective_trades"] = {"cases": len(repaired), "delivered_cases": int(repaired["fully_delivered"].sum()),
                                       "policy": "cost_aware" if args.cost_aware_correction else "restore_buffer",
                                       "profit_comparison_days": paired["date"].nunique(), "guard_alerts": len(repairs),
                                       "delivery_alerts": int(repairs["delivery_at_risk"].sum()),
                                       "orders_submitted_at_decisions": int(repairs["corrective_offered_mwh"].gt(0).sum()),
                                       "decisions_with_fills": int(repairs["corrective_filled_mwh"].gt(0).sum()),
                                       "restored_margin_decisions": int(repairs["corrective_restored_margin"].sum()),
                                       "filled_mwh": float(repairs["corrective_filled_mwh"].sum()),
                                       "worst_delta_eur": float(change.min()) if len(change) else None,
                                       "best_delta_eur": float(change.max()) if len(change) else None}
        atomic_write(args.output / "corrective_trade_cases.csv", repaired.to_csv(index=False).encode("utf-8"))
        atomic_write(args.output / "corrective_trade_decisions.csv", repairs.to_csv(index=False).encode("utf-8"))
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
    parser.add_argument("--continuous-archive", type=Path, help="Replay timestamped trades with both energy strategies")
    parser.add_argument("--continuous-policy", type=Path, help="Directory with the saved rolling or calibrated continuous settings")
    parser.add_argument("--train-archive", type=Path, default=TRAIN_ARCHIVE, help="Training tape for the calibrated continuous study")
    parser.add_argument("--calibration-archive", type=Path, default=CALIBRATION_ARCHIVE, help="Calibration tape for the calibrated continuous study")
    parser.add_argument("--hindsight-seconds", type=int, help="Time per day for the fixed day-ahead, IDA1 and reserve hindsight ceiling")
    parser.add_argument("--energy-price-limits", type=Path,
                        help="JSON bounds for the aFRR backup energy offer price sensitivity")
    parser.add_argument("--roll-energy-offers", action="store_true", help="Test repricing aFRR energy at its final update window")
    parser.add_argument("--energy-price-hindsight", action="store_true", help="Solve hindsight for aFRR energy prices at fixed awards and trades")
    parser.add_argument("--joint-curves", type=Path, nargs="+", help="Public aFRR capacity curves used for the joint benchmark")
    parser.add_argument("--joint-hindsight-seconds", type=int, help="Time limit per joint benchmark solve")
    parser.add_argument("--joint-capacity-forecasts", type=Path, nargs="+", help="Allow a common menu of forecast capacity quotes")
    parser.add_argument("--joint-capacity-offers", type=Path, nargs="+", help="Add quotes from both policies' saved reserve_intervals.csv files")
    parser.add_argument("--joint-fractional-lots", action="store_true", help="Relax intraday trade lots in the joint benchmark")
    parser.add_argument("--market-cash", action="store_true", help="Save market cash for the joint benchmark and planned dispatch")
    parser.add_argument("--soc-feedback", action="store_true", help="Compare trading with simulated charge observations at each decision")
    correction = parser.add_mutually_exclusive_group()
    correction.add_argument("--corrective-trades", action="store_true", help="Test risk-reducing bids when the charge guard flags existing commitments")
    correction.add_argument("--cost-aware-correction", action="store_true", help="Value buffer-only corrections against forecast late recovery prices")
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
