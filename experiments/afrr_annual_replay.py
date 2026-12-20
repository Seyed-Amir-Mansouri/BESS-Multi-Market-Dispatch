"""Compare aFRR changes on the cash-screened two-day dispatch and expanded historical tape."""

import argparse
import json
import logging
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
from io import StringIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.afrr_energy import EnergyPriceLimits
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS
from bess_optimizer.dispatch import Battery, Dispatch, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, replay_market_cash
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import MADRID, Market, afrr_capacity_times
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import DeliveryDay
from bess_optimizer.pilot.afrr_capture import SUPPLY
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.reserve_activation import provider_profiles, system_profiles
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_day_ahead import plan_reserve_before_auction
from bess_optimizer.rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day
from bess_optimizer.settlement import metered_charges, wear_charges
from experiments.afrr_annual_backfill import END, START, read_market
from experiments.afrr_bid_evaluation import CALIBRATION, RECOVERY_PREMIUM_EUR_MWH, load_study_inputs, lower_capacity_quote, summaries
from experiments.afrr_bid_hindsight import build_union
from experiments.afrr_headroom_trial import signed_scenarios
from experiments.annual_market_availability import ROOT as HISTORICAL
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import BUDGET_EUR_MWH, verify_prepared
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, ReservePilot, position_report_times, reserve_day, without_reserve
from experiments.market_scope_reference import solve_window
from experiments.market_scope_replay import CASH, recovery_start
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay
from experiments.two_day_results import INPUTS


ROOT = Path("runs/afrr_annual_backfill")
FALLBACK_DELAY_DAYS = 3
LOOKBACK_DAYS = 28
MIN_OBSERVATIONS = 7
POLICIES = ("control", "capacity_q25", "activation_recovery_guard", "pending_ida1", "headroom", "coordinated")


def seasonal_capacity_forecast(market, dates):
    """Use dated older settlement observations with a historical three-day delay."""
    local = market.index.tz_convert(MADRID)
    history = market[list(CAPACITY_PRICES)].assign(day=local.tz_localize(None).normalize(),
                                                   quarter=local.hour * 4 + local.minute // 15)
    daily = history.groupby(["day", "quarter"], sort=True).median().reset_index()
    results = []
    for day in dates:
        edge = day - pd.Timedelta(days=FALLBACK_DELAY_DAYS)
        start = edge - pd.Timedelta(days=LOOKBACK_DAYS - 1)
        grouped = daily.loc[daily.day.between(start, edge)].groupby("quarter")[list(CAPACITY_PRICES)]
        estimates = grouped.quantile(QUANTILES).where(grouped.count().ge(MIN_OBSERVATIONS), axis=0, level=0)
        timeline = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))
        delivery = timeline.tz_convert(MADRID)
        quarters = delivery.hour * 4 + delivery.minute // 15
        forecast = pd.DataFrame(index=timeline)
        for name, fields in zip(CAPACITY_PRICES, CAPACITY_QUANTILE_FIELDS, strict=True):
            forecast[list(fields)] = estimates[name].unstack().reindex(index=quarters, columns=QUANTILES).to_numpy()
        results.append(forecast)
    return pd.concat(results).rename_axis("delivery_utc")


def reserve_forecasts(market, dates, path):
    before_day_ahead = seasonal_capacity_forecast(market, dates)
    saved = json.loads((path / "screen.json").read_bytes())
    if saved["price_feature_cutoff"] != "aFRR capacity" or not saved["train_end"] < saved["calibration_end"] < saved["test_start"]:
        raise ValueError("The archived capacity forecast must be calibrated before its own replay interval")
    fields = [field for side in CAPACITY_QUANTILE_FIELDS for field in side]
    archived = pd.read_csv(path / "intervals.csv", usecols=["delivery_utc", *fields])
    archived["delivery_utc"] = pd.to_datetime(archived.delivery_utc, utc=True, format="mixed")
    archived = archived.set_index("delivery_utc")
    if not archived.index.is_unique or archived.index.hasnans:
        raise ValueError("The archived forecast needs unique dated quarters")
    days = archived.index.tz_convert(MADRID).strftime("%Y-%m-%d")
    valid = (days >= saved["test_start"]) & (days <= saved["test_end"])
    archived = archived.loc[valid].reindex(before_day_ahead.index)
    use_archived = archived.notna().all(axis=1).groupby(archived.index.tz_convert(MADRID).date).transform("all")
    capacity_gate = before_day_ahead.copy()
    capacity_gate.loc[use_archived] = archived.loc[use_archived]
    return before_day_ahead, capacity_gate, set(archived.index[use_archived].tz_convert(MADRID).strftime("%Y-%m-%d"))


def annual_capacity_market(market, checked):
    if checked.duplicated(["delivery_utc", "direction"]).any() or set(checked.direction) != {"up", "down"} or not checked.matched.all():
        raise ValueError("Capacity evidence must include one verified row per direction and quarter")
    capacity = market.copy()
    for side in ("up", "down"):
        awards = checked.loc[checked.direction.eq(side)].set_index("delivery_utc")
        fields = [f"afrr_reserve_{side}_mw", f"afrr_reserve_{side}_price"]
        published = capacity.loc[awards.index, fields[1]]
        if not np.allclose(published, awards.public_price_eur_mw, rtol=0, atol=1e-8):
            raise ValueError("Capacity clearing prices do not match the backfilled market tape")
        capacity.loc[awards.index, fields[0]] = awards.public_award_mw
    return capacity


def annual_profiles(market, activation, provider, dates):
    full_year, _, _ = system_profiles(activation, START, END)
    tags = dates.strftime("%Y-%m-%d")
    profiles = {day: full_year[day] for day in tags if day in full_year}
    if provider.is_file():
        closing = pd.read_csv(provider)
        closing["delivery_utc"] = pd.to_datetime(closing.delivery_utc, utc=True, format="mixed")
        labels = closing.delivery_utc.dt.tz_convert(MADRID).dt.strftime("%Y-%m-%d")
        earlier = tags.difference(list(profiles)).tolist()
        additional = closing.loc[labels.isin(earlier)]
        if not additional.empty:
            directions = dict(zip(SUPPLY, ("up", "down"), strict=True))
            capacity = market.reindex(additional.delivery_utc.unique())[list(SUPPLY)].rename(columns=directions)
            capacity = capacity.rename_axis("delivery_utc").reset_index().melt(
                "delivery_utc", var_name="direction", value_name="public_award_mw")
            provider_daily, _, _ = provider_profiles(StringIO(additional.to_csv(index=False)), capacity)
            profiles.update(provider_daily)
    return profiles


def different_day_ahead(plan, battery, study, forecast, scenarios, duty, planning_solver):
    objective = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    baseline = Dispatch(plan.imported_mwh.to_numpy(), plan.exported_mwh.to_numpy(), plan.soc_mwh.to_numpy(), study.solver[0])
    median, paths = scenarios
    suggestion, _, status, _ = plan_reserve_before_auction(
        forecast[list(PRICE_FIELDS)].to_numpy(), median, paths, baseline, battery, objective,
        battery.usable_mwh * BUDGET_EUR_MWH, .10, RECOVERY_QUARTERS, planning_solver, study.solver,
        repeat_fractions=duty, combine_full_call=True,
    )
    hours = plan.duration_minutes.to_numpy() / 60.
    prices = plan.price_eur_mwh.to_numpy()
    imports, exports = suggestion.imported_mwh, suggestion.exported_mwh
    if abs(suggestion.soc_mwh[-1] - battery.target_soc_mwh) > 1e-6:
        raise ValueError("The day-ahead change moved the agreed charge handoff")
    return plan.assign(imported_mwh=imports, exported_mwh=exports, soc_mwh=suggestion.soc_mwh,
                       net_eur=suggestion.settle(prices, objective, hours=hours),
                       wear_eur=wear_charges(exports, hours, study.costs),
                       final_import_fee_eur=study.auction.final_import_fee_eur_mwh * imports,
                       da_revenue_tax_eur=exports * study.costs.sale_tax(prices, "DA"),
                       **metered_charges(imports, exports, study.costs)), status


def load_coverage(coverage_path, clears_path, start, end):
    coverage = pd.read_csv(coverage_path).set_index("date").loc[start:end]
    if not coverage.index.equals(pd.date_range(start, end).strftime("%Y-%m-%d").rename("date")):
        raise ValueError("The historical coverage ledger must retain every declared delivery day")
    cleared = pd.read_csv(clears_path)
    cleared["delivery_utc"] = pd.to_datetime(cleared.delivery_utc, utc=True, format="mixed")
    eligible = coverage.index[coverage.capacity_status.eq("Verified") & coverage.activation_profile]
    cleared = cleared.loc[cleared.date.isin(eligible)].copy()
    if not cleared.groupby("date").size().reindex(eligible, fill_value=0).eq(coverage.loc[eligible, "quarters"] * 2).all():
        raise ValueError("Each eligible date needs verified capacity evidence for both directions of every quarter")
    if not cleared.award_source.eq(cleared.date.map(coverage.capacity_source)).all():
        raise ValueError("The capacity evidence and daily coverage use different award sources")
    return coverage, eligible, cleared


def confirmed_recovery_conflict(day, plan, auctions, battery, study):
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    cutoff, _ = afrr_capacity_times(day.date())
    _, known = position_report_times(day, timeline, study, auctions)
    if pd.isna(known) or known >= cutoff:
        return False
    schedule = (plan.exported_mwh - plan.imported_mwh + auctions.ida1_filled_mwh).to_numpy()
    zeros = np.zeros(len(plan))
    reserve = ReserveCommitment(zeros, zeros, 1, 2.)
    return not reserve.baseline_is_feasible(schedule, np.full(len(plan), .25), battery, recovery_start(timeline, True), None)


def replay_day_policies(day, original, headroom, battery, study, pilot, guarded_history, history, tape, solver_cost,
                        policies, headroom_time, headroom_status, *, interval_sink=None):
    timeline = pd.DatetimeIndex(original.delivery_utc)
    ordinary_recovery = recovery_start(timeline, False)
    continuous = replace(study.auction, quote_buffer_eur_mwh=3.)
    slippage = 2. if tape else 0.
    premiums = recovery_premiums(history, day) if tape else np.zeros(2)
    plans = {}
    for label, dispatch in (("original", original), ("headroom", headroom)):
        if label == "headroom" and not {"headroom", "coordinated"}.intersection(policies):
            continue
        started = perf_counter()
        auctions = study.replay(day, dispatch, battery, recovery_start=ordinary_recovery)
        verify_auction_replay(study, day, dispatch, auctions, battery, ordinary_recovery)
        common = (dispatch, day, study.stages, tape, premiums, battery, study.costs, study.auction,
                  continuous, study.solver, study.settings["risk_weight"], 2.)
        energy, _ = replay_day(*common, RECENT, slippage, recovery_start=ordinary_recovery) if tape else (None, None)
        conflict = confirmed_recovery_conflict(day, dispatch, auctions, battery, study)
        plans[label] = (dispatch, auctions, energy, common, conflict, perf_counter() - started)
    lower = lower_capacity_quote(pilot.prices)
    rows = []
    for policy in policies:
        adjusted = policy in ("headroom", "coordinated")
        quote = lower if policy in ("capacity_q25", "coordinated") else pilot.prices
        book = replace(pilot, prices=quote)
        guarded = policy in ("activation_recovery_guard", "coordinated")
        pending = policy in ("pending_ida1", "coordinated")
        dispatch, auctions, energy, common, conflict, auction_seconds = plans["headroom" if adjusted else "original"]
        started = perf_counter()
        label = "auctions_continuous_afrr" if tape else "auctions_afrr"
        if conflict:
            cases = without_reserve(day.date().isoformat(), {label: energy if tape else auctions}, "short recovery unavailable")
        else:
            cases, _, _, _ = reserve_day(book, study, day, dispatch, battery, auctions, guarded_history if guarded else history,
                                        continuous=energy, common=common, slippage=slippage, pending_ida1=pending,
                                        auction_scenario_policy=None, include_settled_metrics=True,
                                        interval_sink=partial(interval_sink, policy) if interval_sink is not None else None)
        seconds = auction_seconds + solver_cost + perf_counter() - started + (headroom_time if adjusted else 0.)
        selected = [case for case in cases if case["case"] == label]
        if len(selected) != 2 or any(case["status"] == "unverified clearing" for case in selected):
            raise ValueError(f"{day.date()}: {policy} needs two verified activation-order replays")
        unchanged = replay_market_cash(energy if tape else auctions)
        for case in selected:
            cash = case.get("settled_market_cash", unchanged)
            if not np.isfinite(case["net_eur"]) or abs(sum(cash.values()) - case["net_eur"]) > .02:
                raise ValueError(f"{day.date()}: {policy} cash failed reconciliation")
            rows.append({"date": day.date().isoformat(), "policy": policy, "export_first": case["export_first"],
                         "status": case["status"], "fully_delivered": case["fully_delivered"], "net_eur": case["net_eur"],
                         "missed_mwh": case["missed_mwh"], "requested_mwh": case["requested_mwh"],
                         "opening_mwh": battery.initial_soc_mwh, "closing_mwh": battery.target_soc_mwh,
                         "seconds": seconds, "continuous_available": bool(tape),
                         "headroom_status": headroom_status if adjusted else "original dispatch",
                         **{f"cash_{market}": amount for market, amount in cash.items()}})
    ordinary_cash = max((replay_market_cash(energy if tape else auctions) for _, auctions, energy, *_ in plans.values()),
                        key=lambda cash: sum(cash.values()))
    return rows, plans["original"][1], {f"cash_{market}": amount for market, amount in ordinary_cash.items()}


def replay_reference(day, plan, battery, study, pilot, checked, duty, observed, auctions, ordinary_cash, tape, solver, seconds):
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    recovery = len(timeline) - RECOVERY_QUARTERS
    continuous = replace(study.auction, quote_buffer_eur_mwh=3.)
    batches = tuple(available_batches(day, timeline, study.stages, tape, plan.price_eur_mwh.to_numpy(),
                                     battery, study.auction, continuous, 2. if tape else 0.))
    da_known, _ = position_report_times(day, timeline, study, auctions)
    gate = pd.Timestamp(afrr_capacity_times(day.date())[0])
    joint = None
    if pd.notna(da_known) and da_known < gate:
        varied_quote = any(row["policy"] in ("capacity_q25", "coordinated") for row in observed)
        alternatives = (lower_capacity_quote(pilot.prices),) if varied_quote else ()
        union = build_union(timeline, pilot.prices, alternatives)
        book = pilot.curves[day]
        zero_bids = pilot.prices.reindex(timeline)[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
        # A recorded zero offer supplies the menu with independently checked clearing, without presuming an award.
        saved = verify_curves(book, pilot.initial_capacity_market, zero_bids, round_awards=True)
        both = saved.merge(checked, on=["delivery_utc", "direction"], suffixes=("", "_audit"), validate="one_to_one")
        if (len(both) != 2 * len(plan) or not both.matched.all()
                or not np.allclose(both.public_award_mw, both.public_award_mw_audit, rtol=0, atol=1e-8)):
            raise ValueError(f"{day.date()}: the hindsight cleared on different capacity evidence")
        curves = dict(tuple(book.groupby(["delivery_utc", "direction"])))
        menus = capacity_menus(timeline, curves, saved.set_index(["delivery_utc", "direction"]),
                               np.zeros((len(plan), 2)), (battery.export_mw, battery.import_mw), recovery,
                               additional_quotes=union)
        joint = JointReserve(gate, menus, *pilot.profiles[day.date().isoformat()], pilot.energy_limits,
                             False, False, 2., repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)
    output = []
    plain = DeliveryDay(day, plan.price_eur_mwh.to_numpy(), plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(),
                        batches, recovery_start(timeline, False), battery.initial_soc_mwh, battery.target_soc_mwh,
                        sum(ordinary_cash.values()))
    started = perf_counter()
    plain_cash, plain_bound = solve_window([plain], ordinary_cash, battery, study.costs, study.auction.final_import_fee_eur_mwh,
                                           solver, seconds, None, None)
    plain_seconds = perf_counter() - started
    for order in (False, True):
        started = perf_counter()
        incumbent, upper = plain_cash, plain_bound
        if joint:
            feasible = [row for row in observed if row["export_first"] == order and row["fully_delivered"] and row["status"] == "awarded"]
            if feasible:
                known = max(feasible, key=lambda row: row["net_eur"])
                cash = {name: known[name] for name in CASH}
            else:
                day_ahead = study.replay(day, plan, battery, recovery_start=recovery, eligible_auctions=())
                cash = {f"cash_{market}": value for market, value in replay_market_cash(day_ahead).items()}
            trial = replace(plain, recovery_start=recovery, net_eur=sum(cash.values()), joint_reserve=replace(joint, export_first=order))
            reserve_cash, reserve_bound = solve_window([trial], cash, battery, study.costs, study.auction.final_import_fee_eur_mwh,
                                                       solver, seconds, None, None)
            incumbent = max((plain_cash, reserve_cash), key=lambda values: sum(values.values()))
            upper = max(plain_bound, reserve_bound)
        optimum = sum(incumbent.values())
        if upper < optimum - .02:
            raise ValueError(f"{day.date()}: the hindsight bound excludes feasible cash")
        output.append({"date": day.date().isoformat(), "export_first": order, "feasible_eur": optimum, "upper_eur": upper,
                       "capacity_access": joint is not None, "seconds": plain_seconds + perf_counter() - started, **incumbent})
    return output


def reference_summary(daily, reference):
    keys = ["date", "export_first"]
    strategy_days = daily[keys].drop_duplicates()
    reference_days = strategy_days.merge(reference[keys], how="outer", indicator=True)
    if reference.duplicated(keys).any() or reference_days["_merge"].ne("both").any():
        raise ValueError("The strategy and hindsight summaries need the same paired dates and activation orders")
    joined = daily.merge(reference[keys + ["feasible_eur", "upper_eur"]], on=keys, validate="many_to_one")
    result = []
    for (policy, order), rows in joined.groupby(["policy", "export_first"], sort=False):
        net, feasible, upper = rows[["net_eur", "feasible_eur", "upper_eur"]].sum()
        result.append({"policy": policy, "export_first": bool(order), "days": len(rows), "net_eur": net,
                       "verified_hindsight_eur": feasible, "hindsight_upper_eur": upper,
                       "minimum_gap_eur": feasible - net, "maximum_gap_eur": upper - net,
                       "capture_pct_at_upper_bound": 100 * net / upper if upper > 0 else None,
                       "capture_pct_at_verified_schedule": 100 * net / feasible if feasible > 0 else None})
    return result


def run(args):
    recovery_premium = getattr(args, "recovery_premium_eur_mwh", RECOVERY_PREMIUM_EUR_MWH)
    capture_intervals = getattr(args, "capture_intervals", False)
    if not np.isfinite(recovery_premium) or recovery_premium < 0:
        raise ValueError("The activation recovery allowance must be finite and nonnegative")
    coverage, eligible, checked = load_coverage(args.coverage, args.clears, args.start, args.end)
    if eligible.empty:
        raise ValueError("No date has both verified aFRR capacity and a complete activation profile")
    dates = pd.DatetimeIndex(pd.to_datetime(eligible))
    prepare_started = perf_counter()
    prepared = verify_prepared()
    dispatch = prepared / "dispatch_annual.csv"
    schedule = pd.read_csv(dispatch)
    schedule["delivery_utc"] = pd.to_datetime(schedule.delivery_utc, utc=True, format="mixed")
    selected = schedule.loc[schedule.date.isin(coverage.index)]
    if (selected.date.drop_duplicates().tolist() != coverage.index.tolist()
            or not np.allclose(selected.groupby("date").target_soc_mwh.last().iloc[:-1],
                               selected.groupby("date").opening_soc_mwh.first().iloc[1:], rtol=0, atol=1e-6)):
        raise ValueError("The finalized two-day schedule changed the annual calendar or charge handoffs")
    plans = dict(tuple(selected.groupby("date", sort=True)))
    settings, stages = load_study_inputs()
    policies = POLICIES
    if args.control_only:
        policies = ("control",)
    elif args.policy:
        policies = ("control", *args.policy)
    needs_headroom = bool({"headroom", "coordinated"}.intersection(policies))
    costs, asset, auction = TradingCosts(**settings["costs"]), Battery(**settings["battery"]), AuctionAssumptions(**settings["auction_assumptions"])
    solver, planning, hindsight = (make_solver("gurobi") for _ in range(3))
    for model in (solver, planning, hindsight):
        model[1].options["Threads"] = 1
    planning[1].options["TimeLimit"] = args.seconds
    hindsight[1].options["TimeLimit"] = args.hindsight_seconds
    study = BudgetStudy(stages, costs, auction, solver, settings, 2.)
    market = read_market(args.market)
    capacity_market = annual_capacity_market(market, checked)
    profiles = annual_profiles(market, args.activation, args.provider, dates)
    if not set(eligible) <= profiles.keys():
        raise ValueError("The active replay calendar is missing audited activation profiles")
    forecast_started = perf_counter()
    da_prices, prices, archived = reserve_forecasts(market, dates, args.archived_forecast)
    scenarios = signed_scenarios(plans, eligible, settings) if needs_headroom else {}
    forecast_seconds = (perf_counter() - forecast_started) / len(eligible)
    history = read_activation_history(args.market)
    imbalance = pd.read_csv(INPUTS / "esios.csv", usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    auctions = pd.read_csv(INPUTS / "omie.csv", usecols=["delivery_utc", "market", "price_eur_mwh"])
    for frame in (imbalance, auctions):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    imbalance_history = recovery_history(imbalance.set_index("delivery_utc"), auctions)
    guarded = imbalance_history.assign(imbalance_up=imbalance_history.imbalance_up - recovery_premium,
                                       imbalance_down=imbalance_history.imbalance_down + recovery_premium)
    eligible_curves = coverage.loc[eligible, "curve"].map(Path)
    tape_path = HISTORICAL / "continuous.zip" if args.continuous else None
    code = [Path(__file__), Path("experiments/linked_afrr_pilot.py"), Path("bess_optimizer/reserve_day_ahead.py"),
            Path("bess_optimizer/afrr_energy.py"), Path("bess_optimizer/afrr_capacity_hindsight.py"),
            Path("experiments/afrr_headroom_trial.py"), Path("experiments/market_scope_reference.py"),
            Path("experiments/recovery_budget_study.py"), Path("bess_optimizer/rolling_continuous.py"),
            Path("bess_optimizer/reserve.py"), Path("bess_optimizer/five_market_benchmark.py")]
    sources = (args.coverage, args.clears, args.market, args.activation, args.archived_forecast / "screen.json",
               args.archived_forecast / "intervals.csv", prepared / "manifest.json", dispatch, INPUTS / "esios.csv",
               INPUTS / "omie.csv", CALIBRATION / "prepared/audit.json", CALIBRATION / "prepared/settings.json",
               *eligible_curves, *code, *([args.provider] if args.provider.is_file() else []),
               *([tape_path] if tape_path else []))
    manifest = {"development_only": True, "eligible_dates": eligible.tolist(), "start": args.start, "end": args.end,
                "settlement_delay_assumption_days": FALLBACK_DELAY_DAYS, "policies": list(policies), "seconds": args.seconds,
                "recovery_premium_eur_mwh": recovery_premium, "capture_intervals": capture_intervals,
                "hindsight": args.hindsight, "hindsight_seconds": args.hindsight_seconds, "continuous": args.continuous,
                "sources": {str(path): fingerprint(path) for path in sources}}
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("Choose a new directory when the data, settings or replay logic change")
    write_json(manifest_path, manifest)
    schedule_rows, reference_rows = [], []
    checkpoint = args.output / "days"
    checkpoint.mkdir(exist_ok=True)
    interval_paths = []
    skipped = []
    for date in eligible:
        path = checkpoint / f"{date}.json"
        if path.is_file():
            complete = json.loads(path.read_bytes())
            schedule_rows.extend(complete["strategy"])
            reference_rows.extend(complete["hindsight"])
            if digest := complete.get("intervals_sha256"):
                intervals_path = checkpoint / f"{date}-intervals.csv"
                if fingerprint(intervals_path) != digest:
                    raise ValueError(f"{date}: the saved interval data differ from the replay checkpoint")
                interval_paths.append(intervals_path)
    complete_dates = {row["date"] for row in schedule_rows}
    with (ZipFile(tape_path) if tape_path else nullcontext()) as archive:
        sessions = archive_days(archive) if archive else {}
        for label, day in zip(eligible, dates, strict=True):
            if label in complete_dates:
                continue
            plan = plans[label].reset_index(drop=True)
            battery = battery_for_delivery(asset, plan)
            timeline = pd.DatetimeIndex(plan.delivery_utc)
            past = repeat_call_fractions(history, timeline)
            if (past is None or prices.reindex(timeline).isna().any().any()
                    or (needs_headroom and da_prices.reindex(timeline).isna().any().any())):
                skipped.append({"date": label, "reason": "Incomplete pre-gate historical model inputs"})
                continue
            head = plan
            head_time, head_status = 0., "original dispatch"
            if needs_headroom:
                started = perf_counter()
                head, head_status = different_day_ahead(plan, battery, study, da_prices.reindex(timeline), scenarios[label], past, planning)
                head_time = perf_counter() - started
            curve = read_curves(eligible_curves.at[label])
            pilot = ReservePilot(prices.reindex(timeline), market, {day: curve}, profiles,
                                 history, EnergyPriceLimits(-1000., 1000.), {}, initial_capacity_market=capacity_market)
            previous = day - pd.Timedelta(days=1)
            tape, _ = read_tape(archive, sessions[day], timeline, prior_session=sessions[previous]) if day in sessions and previous in sessions else ({}, 0)
            interval_rows = []

            def save_meter(policy, order, protected, _orders, meters):
                fields = ["delivery_utc", "scheduled_mwh", *(f"ida{i}_bid_mw" for i in (1, 2, 3))]
                # The submitted bids distinguish an unconfirmed possible fill from an auction the asset skipped.
                interval_rows.append(meters.assign(**{field: protected[field] for field in fields}, policy=policy, export_first=order))

            rows, original, ordinary_cash = replay_day_policies(day, plan, head, battery, study, pilot, guarded, imbalance_history,
                                                                tape, forecast_seconds, policies, head_time, head_status,
                                                                interval_sink=save_meter if capture_intervals else None)
            for row in rows:
                row["capacity_forecast"] = "archived" if label in archived else "lagged seasonal"
            ref = replay_reference(day, plan, battery, study, pilot, checked.loc[checked.date.eq(label)], past, rows,
                                   original, ordinary_cash, tape, hindsight, args.hindsight_seconds) if args.hindsight else []
            saved = {"strategy": rows, "hindsight": ref}
            if interval_rows:
                intervals_path = checkpoint / f"{label}-intervals.csv"
                atomic_write(intervals_path, pd.concat(interval_rows, ignore_index=True).to_csv(index=False).encode())
                saved["intervals_sha256"] = fingerprint(intervals_path)
                interval_paths.append(intervals_path)
            write_json(checkpoint / f"{label}.json", saved)
            schedule_rows.extend(rows)
            reference_rows.extend(ref)
            if len(schedule_rows) % (10 * 2 * len(policies)) == 0:
                print(f"Replayed {len(schedule_rows) // (2 * len(policies))} paired delivery dates through {label}", flush=True)
    if not schedule_rows:
        raise ValueError("The expanded dataset provided no complete historical replay days")
    daily = pd.DataFrame(schedule_rows).sort_values(["date", "policy", "export_first"])
    if not daily.groupby("date").size().eq(2 * len(policies)).all():
        raise ValueError("A completed date needs a paired row for every policy and activation order")
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    if capture_intervals:
        frames = [pd.read_csv(path) for path in sorted(interval_paths)]
        intervals = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["delivery_utc", "policy", "export_first"])
        atomic_write(args.output / "verified-intervals.csv", intervals.to_csv(index=False).encode())
    coverage = coverage.assign(replayed=coverage.index.isin(daily.date))
    atomic_write(args.output / "coverage.csv", coverage.to_csv().encode())
    comparisons = []
    if reference_rows:
        reference = pd.DataFrame(reference_rows).sort_values(["date", "export_first"])
        comparisons = reference_summary(daily, reference)
        atomic_write(args.output / "hindsight.csv", reference.to_csv(index=False).encode())
    write_json(args.output / "summary.json", {"historical_development_only": True, "eligible_dates": len(eligible),
               "completed_dates": sorted(daily.date.unique()), "skipped": skipped, "cases": summaries(daily),
               "daily_sha256": fingerprint(args.output / "daily.csv"), "matched_hindsight": bool(reference_rows),
               "hindsight_comparison": comparisons,
               "intervals_sha256": fingerprint(args.output / "verified-intervals.csv") if capture_intervals else None,
               "elapsed_seconds": perf_counter() - prepare_started})
    print(f"Completed {daily.date.nunique()} replay days, {len(skipped)} lacked historical pre-gate inputs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=START.isoformat())
    parser.add_argument("--end", default=END.isoformat())
    parser.add_argument("--coverage", type=Path, default=ROOT / "first-reconciled-coverage/coverage.csv")
    parser.add_argument("--clears", type=Path, default=ROOT / "verified-year/capacity-clears.csv")
    parser.add_argument("--market", type=Path, default=ROOT / "verified-year/market-filled.csv")
    parser.add_argument("--activation", type=Path, default=ROOT / "verified-year/activation-filled.csv")
    parser.add_argument("--provider", type=Path, default=ROOT / "verified-year/provider-activation.csv")
    parser.add_argument("--archived-forecast", type=Path, default=HISTORICAL / "capacity_forecast")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--control-only", action="store_true")
    parser.add_argument("--policy", action="append", choices=POLICIES[1:], help="Replay this alternative alongside the control")
    parser.add_argument("--hindsight", action="store_true")
    parser.add_argument("--continuous", action="store_true", help="Include continuous trading when both archive sessions exist")
    parser.add_argument("--seconds", type=float, default=6.)
    parser.add_argument("--hindsight-seconds", type=float, default=6.)
    parser.add_argument("--recovery-premium-eur-mwh", type=float, default=RECOVERY_PREMIUM_EUR_MWH,
                        help="Allowance for activation recovery risk in the guarded policies")
    parser.add_argument("--capture-intervals", action="store_true", help="Save interval evidence for each modeled reserve award")
    args = parser.parse_args()
    if not START.isoformat() <= args.start <= args.end <= END.isoformat() or not all(0. < limit < np.inf for limit in (args.seconds, args.hindsight_seconds)):
        parser.error("Select dates inside the registered historical year and a positive solve limit")
    if args.policy and (args.control_only or len(set(args.policy)) != len(args.policy)):
        parser.error("Select distinct alternatives or a control-only replay")
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    run(args)
