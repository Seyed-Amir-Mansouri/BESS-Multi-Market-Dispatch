"""Replay volume-specific aFRR capacity quotes from earlier Spanish offer books."""

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_capacity_hindsight import JointReserve, capacity_menus
from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, offer_updates, rolling_offer_profile
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.five_market_benchmark import available_batches, replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import afrr_backup_deadline, afrr_capacity_times, continuous_gate
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import DeliveryDay
from bess_optimizer.reserve import PRICE_FIELDS, reserve_plan
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers
from bess_optimizer.reserve_activation import replay_profile
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import replayed_awards
from bess_optimizer.rolling_continuous import forecast_recovery_prices, recovery_history, reserve_award_time
from experiments.afrr_annual_backfill import END, START, read_market
from experiments.afrr_annual_replay import (
    FALLBACK_DELAY_DAYS, ROOT, annual_capacity_market, annual_profiles, confirmed_recovery_conflict, different_day_ahead,
    reference_summary, replay_day_policies, reserve_forecasts,
)
from experiments.afrr_bid_evaluation import CALIBRATION, RECOVERY_PREMIUM_EUR_MWH, load_study_inputs, lower_capacity_quote, summaries
from experiments.afrr_book_input_validation import read_validated_capacity_books
from experiments.afrr_closing_recovery import closing_recovery_prices
from experiments.afrr_fixed_quote_book_sizing import checked_size_bid
from experiments.afrr_position_attribution import FIXED_DA, FIXED_DA_IDA1, paired_values, pinned_reference
from experiments.afrr_headroom_trial import signed_scenarios
from experiments.afrr_weekend_headroom import WEEKEND_POLICIES, weekend_planning_forecasts
from experiments.annual_market_availability import ROOT as HISTORICAL
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forward_cash_screen_prepare import verify_prepared
from experiments.ida2_dispatch_study import check_earlier_auctions
from experiments.linked_afrr_pilot import RECOVERY_QUARTERS, ReservePilot, position_report_times, reserve_day
from experiments.market_scope_reference import solve_window
from experiments.market_scope_replay import CASH, recovery_start
from experiments.recovery_budget_study import BudgetStudy, verify_auction_replay
from experiments.two_day_results import INPUTS


BOOK_POLICY = "book_price_and_size"
JOINT_POLICY = "coordinated_with_book_bids"
LATE_CAP_POLICY = "coordinated_with_late_capacity_limit"
RECOVERY_DECISION_LEAD_MINUTES = 25
CLOSING_MEDIAN_POLICY = "coordinated_with_closing_median"
CLOSING_TAIL_POLICY = "coordinated_with_closing_tail"
CLOSING_TAIL_FRACTION = .20


def build_bid(timeline, prices, position, asset, solver, duty, menu=None, size_seconds=None):
    quantiles = np.stack([prices.loc[timeline, list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0.).any():
        raise ValueError("Capacity price forecasts must be finite and ordered")
    weights = expected_capacity_payment(quantiles)
    audit = {}
    up, down, _ = reserve_plan(position, weights, asset, 1, 2., solver, recovery_periods=RECOVERY_QUARTERS,
                               repeat_fractions=duty, offer_menu=menu, combine_full_call=True, mode_specific_efficiency=True,
                               solve_seconds=size_seconds, solve_audit=audit)
    quantities = np.column_stack((up, down))
    quotes = prices.loc[timeline, list(PRICE_FIELDS)].to_numpy(copy=True)
    expected_cash = 0.
    if menu is not None:
        for t, side in np.argwhere(quantities > 0):
            offer = next(offer for offer in menu[t, side] if offer.mw == quantities[t, side])
            quotes[t, side] = offer.quote_eur_mw
            expected_cash += offer.expected_capacity_eur
    else:
        expected_cash = float((quantities * weights).sum())
    return pd.DataFrame(quotes, index=timeline, columns=PRICE_FIELDS).assign(reserve_up_mw=up, reserve_down_mw=down), expected_cash, audit


def settle_confirmed_bid(day, original, auctions, asset, study, profiles, market, curve, bids, duty, confirmed, history,
                         *, closing_tail_fraction=None):
    timeline = pd.DatetimeIndex(original.delivery_utc)
    evidence = verify_curves(curve, market, bids, round_awards=True)
    priced = replayed_awards(evidence, bids.rename_axis("delivery_utc").reset_index())
    if priced is None:
        raise ValueError(f"{day.date()}: capacity fills could not be reproduced")
    awards, capacity = priced
    if not awards.any():
        cash = replay_market_cash(auctions)
        return evidence, [(order, "no award", True, 0., 0., cash) for order in (False, True)]

    position = (original.exported_mwh - original.imported_mwh + auctions.ida1_filled_mwh).to_numpy()
    reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, 2., repeat_fractions=duty,
                                combine_full_call=True, mode_specific_efficiency=True)
    recovery = recovery_start(timeline, True)
    anchor = original.price_eur_mwh.to_numpy()
    prices = forecast_recovery_prices(history, day, timeline, anchor, recovery)[recovery:]
    if closing_tail_fraction is not None:
        closing = closing_recovery_prices(history, day, timeline, anchor, recovery, closing_tail_fraction)
        if closing is not None:
            prices = closing
    limits = EnergyPriceLimits(-1000., 1000.)
    quotes, _ = backup_offers(day.date(), timeline, position, awards, asset, study.costs, prices, limits,
                              award_received_at=reserve_award_time(day), position_known_at=confirmed,
                              decision_at=afrr_backup_deadline(day.date()) - pd.Timedelta(minutes=5))
    protected = study.replay(day, original, asset, reserve=reserve, recovery_start=recovery,
                             ida1_snapshot=auctions.assign(scheduled_mwh=position))
    check_earlier_auctions(auctions, protected)
    verify_cash(protected)
    if not reserve.baseline_is_feasible(protected.scheduled_mwh.to_numpy(), np.full(len(timeline), .25), asset, recovery, 2.):
        raise RuntimeError(f"{day.date()}: the later auctions used protected reserve flexibility")
    updates = offer_updates(day.date(), timeline, position, protected, [], awards, confirmed)
    cases = []
    for order in (False, True):
        calls, _ = rolling_offer_profile(updates, timeline, profiles[day.date().isoformat()], quotes, awards, asset,
                                         study.costs, prices, limits, export_first=order)
        delivery, meters = replay_profile(protected, awards, calls, asset, study.costs, recovery, export_first=order)
        net = float(protected.net_eur.sum()) + capacity + delivery["energy_delta_eur"]
        cash = replay_market_cash(protected, capacity_eur=capacity, activation_eur=delivery["activation_eur"],
                                  imbalance_eur=meters.imbalance_eur.sum(), net_eur=net)
        cases.append((order, "awarded", delivery["fully_delivered"], delivery["missed_mwh"], delivery["requested_mwh"], cash))
    return evidence, cases


def book_reference_day(day, plan, energy, battery, study, profiles, curve, menu, price, control_awards, duty, *, extra_prices=()):
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    ordinary = recovery_start(timeline, False)
    protected = recovery_start(timeline, True)
    gate = pd.Timestamp(afrr_capacity_times(day.date())[0])
    books = dict(tuple(curve.groupby(["delivery_utc", "direction"])))
    quotes = {}
    for t, stamp in enumerate(timeline):
        for side, name in enumerate(("up", "down")):
            forecast_quotes = [round(float(forecast.at[stamp, PRICE_FIELDS[side]]), 2) for forecast in (price, *extra_prices)]
            earlier_book_quotes = [bid.quote_eur_mw for bid in menu.get((t, side), ())]
            quotes[stamp, name] = tuple(dict.fromkeys([*forecast_quotes, *earlier_book_quotes]))
    clearing = control_awards.set_index(["delivery_utc", "direction"])
    quantities = clearing.offer_mw.unstack().reindex(timeline)[["up", "down"]].to_numpy()
    menus = capacity_menus(timeline, books, clearing, quantities, (battery.export_mw, battery.import_mw), protected,
                           additional_quotes=quotes)
    joint = JointReserve(gate, menus, *profiles[day.date().isoformat()], EnergyPriceLimits(-1000., 1000.),
                         False, False, 2., repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)
    batches = tuple(available_batches(day, timeline, study.stages, {}, plan.price_eur_mwh.to_numpy(),
                                     battery, study.auction, study.auction, 0.))
    plain = DeliveryDay(day, plan.price_eur_mwh.to_numpy(), plan.imbalance_up.to_numpy(), plan.imbalance_down.to_numpy(),
                        batches, ordinary, battery.initial_soc_mwh, battery.target_soc_mwh, sum(energy.values()))
    return plain, replace(plain, recovery_start=protected, joint_reserve=joint)


def book_hindsight(day, plan, energy, battery, study, profiles, curve, menu, price, control_awards, duty, observed, solver, seconds,
                   *, extra_prices=(), capacity_available=True):
    plain, reserved = book_reference_day(day, plan, energy, battery, study, profiles, curve, menu, price, control_awards, duty,
                                         extra_prices=extra_prices)
    return solve_reference_days(plain, reserved, plan, energy, battery, study, observed, solver, seconds, capacity_available)


def solve_reference_days(plain, reserved, plan, energy, battery, study, observed, solver, seconds, capacity_available):
    day = plain.date
    cash, upper = solve_window([plain], energy, battery, study.costs, study.auction.final_import_fee_eur_mwh,
                                solver, seconds, None, None)
    results = []
    for order in (False, True):
        incumbent, bound = cash, upper
        if capacity_available:
            feasible = [row for row in observed if row["export_first"] == order and row["fully_delivered"] and row["status"] == "awarded"]
            if feasible:
                known = max(feasible, key=lambda row: row["net_eur"])
                award_cash = {key: known[key] for key in CASH}
            else:
                da = study.replay(day, plan, battery, recovery_start=reserved.recovery_start, eligible_auctions=())
                award_cash = {f"cash_{market}": value for market, value in replay_market_cash(da).items()}
            trial = replace(reserved, net_eur=sum(award_cash.values()), joint_reserve=replace(reserved.joint_reserve, export_first=order))
            result, bound = solve_window([trial], award_cash, battery, study.costs, study.auction.final_import_fee_eur_mwh,
                                         solver, seconds, None, None)
            incumbent = max((cash, result), key=lambda values: sum(values.values()))
        results.append({"date": day.date().isoformat(), "export_first": order, "feasible_eur": sum(incumbent.values()),
                        "upper_eur": max(upper, bound), "capacity_access": bool(capacity_available), **incumbent})
    return results


def limit_late_bids(bids, timeline, cap_mw):
    recovery = recovery_start(timeline, True)
    last_gate = max(continuous_gate(stamp) for stamp in timeline[recovery:])
    deadline = pd.Timestamp(last_gate) - pd.Timedelta(minutes=RECOVERY_DECISION_LEAD_MINUTES)
    at_risk = timeline + pd.Timedelta(minutes=15) >= deadline
    updated = bids.copy()
    fields = ["reserve_up_mw", "reserve_down_mw"]
    updated.loc[at_risk, fields] = updated.loc[at_risk, fields].clip(upper=cap_mw)
    return updated


def retain_verified_capacity_bids(base_rows, policy, verification, elapsed):
    if {row["export_first"] for row in base_rows if row["fully_delivered"]} != {False, True}:
        raise ValueError("An unverified book bid needs a parent policy with verified delivery under both activation orders")
    return [{**row, "policy": policy, "book_bid_status": "retained verified parent bids",
             "book_bid_verification": verification, "seconds": row["seconds"] + elapsed} for row in base_rows]


def apply_book_bids(day, plan, battery, study, pilot, duty, recovery_prices, menu, seconds, base_rows, policy, menu_seconds,
                    *, late_capacity_mw=None, closing_tail_fraction=None):
    """Change bids on confirmed positions and preserve the parent policy on other days."""
    if not menu and late_capacity_mw is None and closing_tail_fraction is None:
        return [{**row, "policy": policy, "book_bid_status": "insufficient earlier books"} for row in base_rows]
    started = perf_counter()
    timeline = pd.DatetimeIndex(plan.delivery_utc)
    auctions = study.replay(day, plan, battery, recovery_start=recovery_start(timeline, False))
    _, known = position_report_times(day, timeline, study, auctions)
    cutoff, _ = afrr_capacity_times(day.date())
    if pd.isna(known) or known >= cutoff:
        status = "position confirmation unavailable"
    elif confirmed_recovery_conflict(day, plan, auctions, battery, study):
        status = "short recovery unavailable"
    else:
        status = "repriced"
    if status != "repriced":
        return [{**row, "policy": policy, "book_bid_status": status, "seconds": row["seconds"] + menu_seconds} for row in base_rows]

    position = (plan.exported_mwh - plan.imported_mwh + auctions.ida1_filled_mwh).to_numpy()
    quote = pilot.prices if menu else lower_capacity_quote(pilot.prices)
    verification = None
    if menu:
        verified, verification = checked_size_bid(
            lambda: build_bid(timeline, quote, position, battery, study.solver, duty, menu, seconds), study.solver)
        if verified is None:
            return retain_verified_capacity_bids(base_rows, policy, verification, perf_counter() - started + menu_seconds)
        bids, expected, audit = verified
    else:
        bids, expected, audit = build_bid(timeline, quote, position, battery, study.solver, duty)
    if late_capacity_mw is not None:
        limited = limit_late_bids(bids, timeline, late_capacity_mw)
        if bids.equals(limited):
            elapsed = perf_counter() - started
            return [{**row, "policy": policy, "book_bid_status": "within late capacity limit", "seconds": row["seconds"] + elapsed}
                    for row in base_rows]
        bids = limited
        quantiles = np.stack([quote[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
        expected = float((bids[["reserve_up_mw", "reserve_down_mw"]].to_numpy() * expected_capacity_payment(quantiles)).sum())
        status = "late capacity limited"
    elif closing_tail_fraction is not None:
        status = "closing recovery prices"
    ledger, cases = settle_confirmed_bid(day, plan, auctions, battery, study, pilot.profiles, pilot.initial_capacity_market,
                                         pilot.curves[day], bids, duty, known, recovery_prices,
                                         closing_tail_fraction=closing_tail_fraction)
    duration = perf_counter() - started + menu_seconds
    base = {row["export_first"]: row for row in base_rows}
    if closing_tail_fraction is not None:
        fixed_markets = ("DA", "IDA1", "IDA2", "IDA3", "Continuous", "aFRR capacity")
        if any(abs(cash[market] - base[order][f"cash_{market}"]) > .02
               for order, _, _, _, _, cash in cases for market in fixed_markets):
            raise RuntimeError(f"{day.date()}: the closing-price trial changed a fixed award or auction position")
    return [{**base[order], "policy": policy, "status": result, "fully_delivered": delivered, "net_eur": sum(cash.values()),
             "missed_mwh": missed, "requested_mwh": requested, "expected_capacity_eur": expected, "book_bid_status": status,
             "book_bid_verification": verification,
             "seconds": duration + base[order]["planning_seconds"], "solver_status": audit["solver_status"],
             "awarded_mw_quarters": int(ledger.simulated_award_mw.sum()), **{f"cash_{market}": amount for market, amount in cash.items()}}
            for order, result, delivered, missed, requested, cash in cases]


def run(start, end, output, seconds, hindsight_seconds=None, *, coordinate=False, late_capacity_mw=None, closing_recovery=False,
        selected_dates=(), position_attribution=False, weekend_headroom=False):
    if weekend_headroom and (coordinate or late_capacity_mw is not None or closing_recovery or position_attribution):
        raise ValueError("Weekend headroom compares only the original coordination and its day-ahead forecast alternatives")
    use_headroom = coordinate or late_capacity_mw is not None or closing_recovery or weekend_headroom
    use_books = coordinate or not use_headroom
    folder = ROOT / "verified-year"
    coverage_path = ROOT / "first-reconciled-coverage/coverage.csv"
    clearing_path = folder / "capacity-clears.csv"
    market_path = folder / "market-filled.csv"
    activation_path = folder / "activation-filled.csv"
    provider_path = folder / "provider-activation.csv"
    all_dates = pd.read_csv(coverage_path)
    first = (pd.Timestamp(start) - pd.Timedelta(days=CURVE_LOOKBACK_DAYS)).date().isoformat()
    last = (pd.Timestamp(end) - pd.Timedelta(days=CURVE_DELAY_DAYS)).date().isoformat()
    candidates = all_dates.loc[all_dates.date.between(start, end) & all_dates.capacity_status.eq("Verified") & all_dates.activation_profile]
    if weekend_headroom:
        candidates = candidates.loc[pd.to_datetime(candidates.date).dt.day_of_week.ge(5)]
    historical = all_dates.loc[all_dates.date.between(first, last) & all_dates.capacity_status.eq("Verified")]
    if selected_dates:
        candidates = candidates.loc[candidates.date.isin(selected_dates)]
        if set(candidates.date) != set(selected_dates):
            raise ValueError("Every explicitly selected delivery date needs verified capacity and activation")
        lookback = {(pd.Timestamp(label) - pd.Timedelta(days=lag)).date().isoformat() for label in selected_dates
                    for lag in range(CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS + 1)}
        historical = historical.loc[historical.date.isin(lookback)]
    if candidates.empty or (use_books and historical.empty):
        raise ValueError("The replay needs verified capacity and activation dates and, when requested, earlier offer books")
    dates = pd.DatetimeIndex(pd.to_datetime(candidates.date))
    market = read_market(market_path)
    clearings = pd.read_csv(clearing_path)
    clearings["delivery_utc"] = pd.to_datetime(clearings.delivery_utc, utc=True, format="mixed")
    capacity_market = annual_capacity_market(market, clearings)
    profiles = annual_profiles(market, activation_path, provider_path, dates)
    if not set(candidates.date) <= profiles.keys():
        raise ValueError("A selected day lacks the registered activation profile")
    da_price, price, archived = reserve_forecasts(market, dates, HISTORICAL / "capacity_forecast")
    headroom_forecasts, weekend_quarters = weekend_planning_forecasts(market, dates, da_price) if weekend_headroom else ({}, {})
    history = read_activation_history(market_path)
    output.mkdir(parents=True, exist_ok=True)
    books = None
    if use_books:
        market_input = output / "audited-capacity-market.csv"
        atomic_write(market_input, capacity_market.reset_index().to_csv(index=False).encode())
        print(f"Loading {len(historical)} earlier verified capacity books", flush=True)
        books = read_validated_capacity_books(historical.curve.map(Path), market_input)
    dispatch = verify_prepared() / "dispatch_annual.csv"
    signed_dispatch = pd.read_csv(dispatch)
    signed_dispatch["delivery_utc"] = pd.to_datetime(signed_dispatch.delivery_utc, utc=True, format="mixed")
    plans = dict(tuple(signed_dispatch.loc[signed_dispatch.date.isin(candidates.date)].groupby("date")))
    settings, stages = load_study_inputs()
    costs, plant, auction = TradingCosts(**settings["costs"]), Battery(**settings["battery"]), AuctionAssumptions(**settings["auction_assumptions"])
    solver = make_solver("gurobi")
    solver[1].options["Threads"] = 1
    policies = ("control", BOOK_POLICY) if use_books else ("control",)
    planning, scenarios = None, {}
    if use_headroom:
        policies += ("coordinated", JOINT_POLICY) if use_books else ("coordinated",)
        if late_capacity_mw is not None:
            policies += (LATE_CAP_POLICY,)
        if closing_recovery:
            policies += (CLOSING_MEDIAN_POLICY, CLOSING_TAIL_POLICY)
        if weekend_headroom:
            policies += WEEKEND_POLICIES
        planning = make_solver("gurobi")
        planning[1].options.update({"Threads": 1, "TimeLimit": seconds})
        scenarios = signed_scenarios(plans, candidates.date, settings)
    oracle = None
    if hindsight_seconds:
        oracle = make_solver("gurobi")
        oracle[1].options.update({"Threads": 1, "TimeLimit": hindsight_seconds})
    study = BudgetStudy(stages, costs, auction, solver, settings, 2.)
    imbalance = pd.read_csv(INPUTS / "esios.csv", usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    auctions = pd.read_csv(INPUTS / "omie.csv", usecols=["delivery_utc", "market", "price_eur_mwh"])
    for frame in (imbalance, auctions):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    imbalance_history = recovery_history(imbalance.set_index("delivery_utc"), auctions)
    guarded = imbalance_history.assign(imbalance_up=imbalance_history.imbalance_up - RECOVERY_PREMIUM_EUR_MWH,
                                       imbalance_down=imbalance_history.imbalance_down + RECOVERY_PREMIUM_EUR_MWH)
    sources = (Path(__file__), Path("experiments/afrr_annual_replay.py"), Path("experiments/linked_afrr_pilot.py"),
               Path("bess_optimizer/reserve.py"), Path("bess_optimizer/reserve_acceptance.py"), coverage_path, clearing_path,
               market_path, activation_path, provider_path, dispatch, HISTORICAL / "capacity_forecast/screen.json",
               HISTORICAL / "capacity_forecast/intervals.csv", INPUTS / "esios.csv", INPUTS / "omie.csv",
               *(historical.curve.map(Path) if use_books else ()), *candidates.curve.map(Path))
    if use_headroom:
        sources += (Path("experiments/afrr_headroom_trial.py"), Path("experiments/recovery_budget_study.py"),
                    Path("experiments/afrr_bid_evaluation.py"), Path("experiments/market_scope_reference.py"),
                    Path("bess_optimizer/reserve_day_ahead.py"), Path("bess_optimizer/afrr_capacity_hindsight.py"),
                    Path("bess_optimizer/afrr_energy.py"), Path("bess_optimizer/five_market_benchmark.py"), INPUTS / "mibgas.csv",
                    *[CALIBRATION / "prepared" / name for name in ("audit.json", "settings.json", "stages_current.pickle")])
    if use_books:
        sources += (Path("experiments/afrr_book_input_validation.py"), Path("experiments/afrr_fixed_quote_book_sizing.py"))
    if closing_recovery:
        sources += (Path("experiments/afrr_closing_recovery.py"),)
    if position_attribution:
        sources += (Path("experiments/afrr_position_attribution.py"), Path("bess_optimizer/overnight_hindsight.py"))
    if weekend_headroom:
        sources += (Path("experiments/afrr_weekend_headroom.py"),)
    manifest = {"development_only": True, "interval": [start, end], "seconds": seconds, "hindsight_seconds": hindsight_seconds,
                "settlement_delay_assumption_days": FALLBACK_DELAY_DAYS, "eligible_dates": candidates.date.tolist(),
                "policies": list(policies), "continuous": False, "hindsight": oracle is not None,
                "late_capacity_mw": late_capacity_mw, "closing_recovery": closing_recovery,
                "sources": {str(path): fingerprint(path) for path in sources}}
    if position_attribution:
        manifest["position_attribution"] = True
    if weekend_headroom:
        manifest["weekend_headroom"] = True
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_bytes()) != manifest:
        raise ValueError("The book replay needs the original settings and dated inputs")
    write_json(manifest_path, manifest)
    rows, skipped, checks, reference, attribution = [], [], [], [], []
    for candidate in candidates.itertuples():
        label = candidate.date
        checkpoint = output / "days" / f"{label}.json"
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_bytes())
            rows.extend(saved["strategy"])
            reference.extend(saved["hindsight"])
            checks.append(saved["older_books"])
            attribution.extend(saved.get("position_attribution", ()))
            continue
        day = pd.Timestamp(label)
        plan = plans[label].reset_index(drop=True)
        timeline = pd.DatetimeIndex(plan.delivery_utc)
        prices = price.reindex(timeline)
        duty = repeat_call_fractions(history, timeline)
        if duty is None or prices.isna().any().any() or (use_headroom and da_price.reindex(timeline).isna().any().any()):
            skipped.append({"date": label, "reason": "insufficient earlier forecast data"})
            continue
        battery = battery_for_delivery(plant, plan)
        offers, menu_seconds = None, 0.
        if use_books:
            menu_start = perf_counter()
            quantiles = np.stack([prices[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
            offers = capacity_offers(books, timeline, quantiles, (battery.export_mw, battery.import_mw))
            menu_seconds = perf_counter() - menu_start
        if offers is None and not use_headroom:
            skipped.append({"date": label, "reason": "insufficient older verified order books for both directions"})
            continue
        menu, evidence = offers if offers is not None else ({}, {})
        history_used = {"date": label, **evidence}
        curve = read_curves(Path(candidate.curve))
        pilot = ReservePilot(prices, market, {day: curve}, profiles, history, EnergyPriceLimits(-1000., 1000.),
                             {}, initial_capacity_market=capacity_market)
        if use_headroom:
            started = perf_counter()
            head, head_status = different_day_ahead(plan, battery, study, da_price.reindex(timeline), scenarios[label], duty, planning)
            head_seconds = perf_counter() - started
            day_rows, original, energy = replay_day_policies(day, plan, head, battery, study, pilot, guarded, imbalance_history,
                                                            {}, 0., ("control", "coordinated"), head_seconds, head_status)
            if weekend_headroom:
                original_coordination = [row for row in day_rows if row["policy"] == "coordinated"]
                for policy, valuation in headroom_forecasts.items():
                    forecast = valuation.loc[timeline]
                    if np.array_equal(forecast[list(PRICE_FIELDS)].to_numpy(), da_price.loc[timeline, list(PRICE_FIELDS)].to_numpy()):
                        trial = original_coordination
                    else:
                        started = perf_counter()
                        adjusted, status = different_day_ahead(plan, battery, study, forecast, scenarios[label], duty, planning)
                        planning_seconds = perf_counter() - started
                        trial, _, _ = replay_day_policies(day, plan, adjusted, battery, study, pilot, guarded, imbalance_history,
                                                         {}, 0., ("coordinated",), planning_seconds, status)
                    day_rows.extend({**row, "policy": policy, "weekend_observations_quarters": weekend_quarters[label]} for row in trial)
            if use_books:
                for base_policy, trial_policy, dispatch_plan, recovery_prices, planning_seconds in (
                    ("control", BOOK_POLICY, plan, imbalance_history, 0.), ("coordinated", JOINT_POLICY, head, guarded, head_seconds),
                ):
                    base_rows = [dict(row, planning_seconds=planning_seconds) for row in day_rows if row["policy"] == base_policy]
                    day_rows.extend(apply_book_bids(day, dispatch_plan, battery, study, pilot, duty, recovery_prices, menu, seconds,
                                                    base_rows, trial_policy, menu_seconds))
            if late_capacity_mw is not None:
                base_rows = [dict(row, planning_seconds=head_seconds) for row in day_rows if row["policy"] == "coordinated"]
                day_rows.extend(apply_book_bids(day, head, battery, study, pilot, duty, guarded, None, seconds, base_rows,
                                                LATE_CAP_POLICY, 0., late_capacity_mw=late_capacity_mw))
            if closing_recovery:
                base_rows = [dict(row, planning_seconds=head_seconds) for row in day_rows if row["policy"] == "coordinated"]
                for policy, fraction in ((CLOSING_MEDIAN_POLICY, 0.), (CLOSING_TAIL_POLICY, CLOSING_TAIL_FRACTION)):
                    day_rows.extend(apply_book_bids(day, head, battery, study, pilot, duty, guarded, None, seconds, base_rows,
                                                   policy, 0., closing_tail_fraction=fraction))
            day_reference = []
            day_attribution = []
            if oracle is not None:
                zeros = prices[list(PRICE_FIELDS)].assign(reserve_up_mw=0., reserve_down_mw=0.)
                clearing = verify_curves(curve, capacity_market, zeros, round_awards=True)
                da_issue, _ = position_report_times(day, timeline, study, original)
                cutoff, _ = afrr_capacity_times(day.date())
                plain, reserved = book_reference_day(day, plan, energy, battery, study, profiles, curve, menu, prices, clearing,
                                                     duty, extra_prices=(lower_capacity_quote(prices),))
                day_reference = solve_reference_days(plain, reserved, plan, energy, battery, study, day_rows, oracle,
                                                     hindsight_seconds, pd.notna(da_issue) and da_issue < cutoff)
                if position_attribution:
                    confirmed = study.replay(day, head, battery, recovery_start=recovery_start(timeline, False))
                    day_attribution = pinned_reference(plain, reserved, day_reference, head, confirmed.ida1_filled_mwh.to_numpy(),
                                                       battery, study.costs, study.auction.final_import_fee_eur_mwh, oracle)
                    parent = {row["export_first"]: row for row in day_rows if row["policy"] == "coordinated"}
                    for row in day_attribution:
                        fixed = {FIXED_DA: ("cash_DA",), FIXED_DA_IDA1: ("cash_DA", "cash_IDA1")}.get(row["stage"], ())
                        if any(abs(row[market] - parent[row["export_first"]][market]) > .02 for market in fixed):
                            raise ValueError(f"{label}: the attribution changed a fixed auction cash line")
            for row in day_rows:
                row["capacity_forecast"] = "archived" if label in archived else "lagged seasonal"
            rows.extend(day_rows)
            reference.extend(day_reference)
            checks.append(history_used)
            attribution.extend(day_attribution)
            day_result = {"strategy": day_rows, "hindsight": day_reference, "older_books": history_used}
            if position_attribution:
                day_result["position_attribution"] = day_attribution
            write_json(checkpoint, day_result)
            print(f"Checked coordinated capacity policies on {label}", flush=True)
            continue
        elapsed_start = perf_counter()
        ordinary = recovery_start(timeline, False)
        baseline = study.replay(day, plan, battery, recovery_start=ordinary)
        verify_auction_replay(study, day, plan, baseline, battery, ordinary)
        _, known = position_report_times(day, timeline, study, baseline)
        cutoff, _ = afrr_capacity_times(day.date())
        if pd.isna(known) or known >= cutoff or confirmed_recovery_conflict(day, plan, baseline, battery, study):
            skipped.append({"date": label, "reason": "position unconfirmed or short recovery unavailable"})
            continue
        existing_position = (plan.exported_mwh - plan.imported_mwh + baseline.ida1_filled_mwh).to_numpy()
        prepared_seconds = perf_counter() - elapsed_start
        checks.append(history_used)
        day_rows = []
        control_ledger = None
        for policy, options in (("control", None), (BOOK_POLICY, menu)):
            started = perf_counter()
            # The control preserves its existing uncapped sizing; the experimental menu has a bounded solve.
            verification = None
            if options is None:
                bids, expected_cash, audit = build_bid(timeline, prices, existing_position, battery, solver, duty)
            else:
                verified, verification = checked_size_bid(
                    lambda: build_bid(timeline, prices, existing_position, battery, solver, duty, options, seconds), solver)
                if verified is None:
                    day_rows.extend(retain_verified_capacity_bids(day_rows, policy, verification,
                                                                 perf_counter() - started + menu_seconds))
                    continue
                bids, expected_cash, audit = verified
            ledger, cases = settle_confirmed_bid(day, plan, baseline, battery, study, profiles, capacity_market, curve,
                                                  bids, duty, known, imbalance_history)
            elapsed = prepared_seconds + perf_counter() - started + (menu_seconds if options is not None else 0.)
            if policy == "control":
                original, _, _, _ = reserve_day(pilot, study, day, plan, battery, baseline, imbalance_history,
                                                auction_scenario_policy=None, include_settled_metrics=True)
                for case in original:
                    replay_cash = next(cash for side, _, _, _, _, cash in cases if case["export_first"] == side)
                    saved_cash = case.get("settled_market_cash", replay_market_cash(baseline))
                    if any(abs(saved_cash[name] - replay_cash[name]) > .02 for name in saved_cash):
                        raise RuntimeError(f"{label}: the fixed-position control failed independent settlement verification")
                control_ledger = ledger
            for order, status, delivered, missed, requested, cash in cases:
                day_rows.append({"date": label, "policy": policy, "export_first": order, "status": status, "fully_delivered": delivered,
                             "net_eur": sum(cash.values()), "missed_mwh": missed, "requested_mwh": requested,
                             "expected_capacity_eur": expected_cash, "seconds": elapsed,
                                 "book_bid_verification": verification,
                             "opening_mwh": battery.initial_soc_mwh, "closing_mwh": battery.target_soc_mwh,
                             "solver_status": audit["solver_status"], "awarded_mw_quarters": int(ledger.simulated_award_mw.sum()),
                             "capacity_forecast": "archived" if label in archived else "lagged seasonal",
                             **{f"cash_{market}": amount for market, amount in cash.items()}})
        day_reference = []
        if oracle is not None:
            energy = {f"cash_{market}": value for market, value in replay_market_cash(baseline).items()}
            day_reference = book_hindsight(day, plan, energy, battery, study, profiles, curve, menu, prices,
                                           control_ledger, duty, day_rows, oracle, hindsight_seconds)
        rows.extend(day_rows)
        reference.extend(day_reference)
        write_json(checkpoint, {"strategy": day_rows, "hindsight": day_reference, "older_books": history_used})
        print(f"Checked price and size on {label}", flush=True)
    if not rows:
        raise ValueError("No date had both confirmed positions and complete older offer books")
    daily = pd.DataFrame(rows)
    if not set(CASH) <= set(daily.columns):
        raise ValueError("The book study is missing cash components")
    for name, table in (("daily.csv", daily), ("older-books.csv", pd.DataFrame(checks)), ("skipped.csv", pd.DataFrame(skipped))):
        atomic_write(output / name, table.to_csv(index=False).encode())
    comparison = []
    if reference:
        hindsight = pd.DataFrame(reference)
        comparison = reference_summary(daily, hindsight)
        atomic_write(output / "hindsight.csv", hindsight.to_csv(index=False).encode())
    if position_attribution:
        if skipped or len(attribution) != 6 * len(candidates):
            raise ValueError("Every attribution day must have all three stages in both activation orders")
        positions = pd.DataFrame(attribution)
        atomic_write(output / "position-attribution.csv", positions.to_csv(index=False).encode())
        atomic_write(output / "position-values.csv", paired_values(positions).to_csv(index=False).encode())
    write_json(output / "summary.json", {"development_only": True, "dates": sorted(daily.date.unique()),
               "completed_dates": sorted(daily.date.unique()), "skipped": skipped,
               "hindsight_recomputed": bool(reference), "hindsight_comparison": comparison,
               "daily_sha256": fingerprint(output / "daily.csv"), "cases": summaries(daily)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seconds", type=float, default=5.)
    parser.add_argument("--hindsight-seconds", type=float)
    parser.add_argument("--coordinate", action="store_true", help="Compare both capacity bid rules with and without coordinated scheduling")
    parser.add_argument("--late-capacity-mw", type=int,
                        help="Test a late capacity limit with coordination. Add --coordinate to include book-based bids")
    parser.add_argument("--closing-recovery", action="store_true", help="Test closing-quarter median and tail recovery prices")
    parser.add_argument("--date", action="append", default=[], help="Use only these verified delivery dates inside the interval")
    parser.add_argument("--position-attribution", action="store_true", help="Also solve hindsight with day-ahead and IDA1 positions fixed")
    parser.add_argument("--weekend-headroom", action="store_true", help="Test day-ahead downward reserve valuation on weekends")
    args = parser.parse_args()
    if not START.isoformat() <= args.start <= args.end <= END.isoformat() or not 0 < args.seconds < np.inf:
        parser.error("Select dates within the historical development year and a positive solve limit")
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    if args.hindsight_seconds is not None and not 0 < args.hindsight_seconds < np.inf:
        parser.error("The optional hindsight solve limit must be finite and positive")
    if args.late_capacity_mw is not None and args.late_capacity_mw < 0:
        parser.error("The late capacity limit must be nonnegative whole MW")
    if args.position_attribution and (not args.coordinate or not args.hindsight_seconds):
        parser.error("Position attribution requires the coordinated policies and a hindsight solve budget")
    run(args.start, args.end, args.output, args.seconds, args.hindsight_seconds,
        coordinate=args.coordinate, late_capacity_mw=args.late_capacity_mw, closing_recovery=args.closing_recovery,
        selected_dates=args.date, position_attribution=args.position_attribution, weekend_headroom=args.weekend_headroom)
