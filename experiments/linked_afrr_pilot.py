"""Replay capacity awards and energy activation on the linked auction schedule."""

import json
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions, repeat_guard_settings
from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, offer_updates, rolling_offer_profile
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_history import confirmed_issues, report_times
from bess_optimizer.balancing import CAPACITY_GATE, CAPACITY_QUANTILE_FIELDS, expected_capacity_payment
from bess_optimizer.five_market_benchmark import replay_market_cash
from bess_optimizer.five_market_revenue_tax import verify_cash
from bess_optimizer.market import Market, afrr_backup_deadline, afrr_capacity_times
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths
from bess_optimizer.reserve import PRICE_FIELDS, reserve_plan
from bess_optimizer.reserve_activation import provider_profiles, replay_profile, system_profiles
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import replayed_awards
from bess_optimizer.rolling_continuous import RECENT, forecast_recovery_prices, replay_day, reserve_award_time
from experiments.ida2_dispatch_study import check_earlier_auctions


RECOVERY_QUARTERS = 5


@dataclass(frozen=True)
class ReservePilot:
    prices: pd.DataFrame
    market: pd.DataFrame
    curves: dict
    profiles: dict
    activation_history: pd.DataFrame
    energy_limits: EnergyPriceLimits
    note: dict


def load_reserve_pilot(args, days):
    settings = json.loads((args.afrr_forecast / "screen.json").read_text(encoding="utf-8-sig"))
    first, last = days[[0, -1]].strftime("%Y-%m-%d")
    if (settings["price_feature_cutoff"] != CAPACITY_GATE
            or not settings["train_end"] < settings["calibration_end"] < first
            or not settings["test_start"] <= first <= last <= settings["test_end"]):
        raise ValueError("The capacity forecast must cover the pilot using training and calibration before the pilot")
    fields = [key for side in CAPACITY_QUANTILE_FIELDS for key in side]
    prices = pd.read_csv(args.afrr_forecast / "intervals.csv", usecols=["delivery_utc", *fields])
    market = pd.read_csv(args.afrr_market)
    for frame in (market, prices):
        frame["delivery_utc"] = report_times(frame["delivery_utc"])
        frame.set_index("delivery_utc", inplace=True, verify_integrity=True)
        if frame.index.hasnans:
            raise ValueError("aFRR inputs require offset-aware delivery timestamps")
    curves = {day: read_curves(args.afrr_curves / f"afrr_curves_{day:%Y-%m-%d}.xls") for day in days}
    if args.afrr_activations:
        profiles, excluded, compressed = provider_profiles(
            args.afrr_activations, verify_curves(pd.concat(curves.values(), ignore_index=True), market),
        )
        profile_source = "provider settlements"
    else:
        profiles, excluded, compressed = system_profiles(args.afrr_market, days[0].date(), days[-1].date())
        profile_source = "public system indicators"
    if missing := sorted(set(days.strftime("%Y-%m-%d")) - profiles.keys()):
        raise ValueError(f"No complete activation data for {', '.join(missing)}")
    limits = EnergyPriceLimits(*args.afrr_energy_limits)
    note = {"capacity_forecast": {key: settings[key] for key in (
                "train_end", "calibration_end", "test_start", "test_end", "price_feature_cutoff",
            )}, "capacity_quote": "median", "round_awards": True, "recovery_quarters": RECOVERY_QUARTERS,
            "repeat_call_guard": repeat_guard_settings(True, True), "energy_limits": asdict(limits),
            "profile_source": profile_source, "compressed_activation_intervals": compressed, "excluded_activation_dates": excluded}
    if args.afrr_activations:
        note["compressed_provider_intervals"] = compressed
    return ReservePilot(prices, market, curves, profiles, read_activation_history(args.afrr_market), limits, note)


def position_report_times(day, timeline, study, original):
    da = study.stages[Market.IDA1][day][0]["volume_report_issued_at"].reindex(timeline)
    da_issues = confirmed_issues(da, Market.DAY_AHEAD.auction_gate(day.date()))
    ida1 = original.loc[original["ida1_bid_mw"].ne(0), "ida1_position_known_at"]
    ida1_issues = confirmed_issues(ida1, Market.IDA1.intraday_gate(day.date()))
    issues = pd.concat([da_issues, ida1_issues])
    da_known = da_issues.max() if da_issues.notna().all() else pd.NaT
    return da_known, issues.max() if issues.notna().all() else pd.NaT


def pending_capacity(day_ahead, ida1_bid_mw, prices, battery, solver, duty):
    """Size reserve against independently filled IDA1 orders."""
    offered = ida1_bid_mw * .25
    low = day_ahead + np.minimum(offered, 0.)
    high = day_ahead + np.maximum(offered, 0.)
    hours = np.full(len(day_ahead), .25)
    recovery = len(day_ahead) - RECOVERY_QUARTERS
    zeros = np.zeros(len(day_ahead))
    empty = ReserveCommitment(zeros, zeros, 1, TOLERANCE_MWH)
    if not all(empty.baseline_is_feasible(bound, hours, battery, recovery, None) for bound in (low, high)):
        return None

    # A variable charging/discharging mode makes the fixed-mode activation slopes differ across fills.
    weights = np.where((np.sign(low) == np.sign(high))[:, None], prices, 0.)
    options = dict(recovery_periods=RECOVERY_QUARTERS, repeat_fractions=duty, combine_full_call=True,
                   mode_specific_efficiency=True)
    # With a common mode, activation shifts are constant across fills. The most export leaves the
    # least upward margin, and the most import leaves the least downward margin.
    up, _, _ = reserve_plan(high, weights * [1, 0], battery, 1, TOLERANCE_MWH, solver, **options)
    _, down, _ = reserve_plan(low, weights * [0, 1], battery, 1, TOLERANCE_MWH, solver, **options)
    commitment = ReserveCommitment(up, down, 1, TOLERANCE_MWH, repeat_fractions=duty,
                                   combine_full_call=True, mode_specific_efficiency=True)
    if not all(commitment.baseline_is_feasible(bound, hours, battery, recovery, None) for bound in (low, high)):
        raise RuntimeError("Pending IDA1 capacity failed the extreme fill checks")
    return up, down, low, high


def without_reserve(date, controls, status):
    return [{"date": date, "case": case, "export_first": order, "status": status, "net_eur": float(control["net_eur"].sum()),
             "capacity_eur": 0., "activation_eur": 0., "requested_mwh": 0., "missed_mwh": 0., "fully_delivered": True}
            for case, control in controls.items() for order in (True, False)]


def reserve_day(inputs, study, day, plan, battery, original, history, *, continuous=None, common=None, slippage=0.,
                pending_ida1=False, auction_scenario_policy=auction_paths, include_settled_metrics=False):
    date = day.strftime("%Y-%m-%d")
    timeline = pd.DatetimeIndex(plan["delivery_utc"])
    cutoff, _ = afrr_capacity_times(day.date())
    da_issue, issue = position_report_times(day, timeline, study, original)
    confirmed = pd.notna(issue) and issue < cutoff
    controls = {"auctions_afrr": original}
    if continuous is not None:
        controls["auctions_continuous_afrr"] = continuous
    if not confirmed and (not pending_ida1 or pd.isna(da_issue) or da_issue >= cutoff):
        return without_reserve(date, controls, "position unconfirmed"), [], [], []

    day_ahead = (plan["exported_mwh"] - plan["imported_mwh"]).to_numpy()
    quantiles = np.stack([inputs.prices.reindex(timeline)[list(side)].to_numpy() for side in CAPACITY_QUANTILE_FIELDS], axis=1)
    if not np.isfinite(quantiles).all() or (np.diff(quantiles, axis=2) < 0.).any():
        raise ValueError(f"{date}: capacity price quantiles are missing or unordered")
    duty = repeat_call_fractions(inputs.activation_history, timeline)
    if duty is None:
        raise ValueError(f"{date}: insufficient prior activation history")
    prices = expected_capacity_payment(quantiles)
    bounds = None
    if confirmed:
        schedule = day_ahead + original["ida1_filled_mwh"].to_numpy()
        up, down, _ = reserve_plan(
            schedule, prices, battery, 1, TOLERANCE_MWH, study.solver,
            recovery_periods=RECOVERY_QUARTERS, repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True,
        )
    else:
        result = pending_capacity(day_ahead, original["ida1_bid_mw"].to_numpy(), prices, battery, study.solver, duty)
        if result is None:
            return without_reserve(date, controls, "pending IDA1 outside reserve envelope"), [], [], []
        up, down, low, high = result
        bounds = low, high
    bids = inputs.prices.reindex(timeline)[list(PRICE_FIELDS)].assign(reserve_up_mw=up, reserve_down_mw=down)
    cleared = verify_curves(inputs.curves[day], inputs.market, bids, round_awards=True)
    priced = replayed_awards(cleared, bids.rename_axis("delivery_utc").reset_index())
    if priced is None:
        # The published clearing could not be reproduced where the asset bid.
        # Keep the offer evidence, and exclude this date from every paired total.
        missing = [{**row, **dict.fromkeys(("net_eur", "capacity_eur", "activation_eur", "requested_mwh",
                                          "missed_mwh", "fully_delivered"))}
                   for row in without_reserve(date, controls, "unverified clearing")]
        return missing, cleared.to_dict("records"), [], []
    awards, receipts = priced
    if not awards.any():
        return without_reserve(date, controls, "no award"), cleared.to_dict("records"), [], []

    commitment = ReserveCommitment(awards[:, 0], awards[:, 1], 1, TOLERANCE_MWH, repeat_fractions=duty,
                                   combine_full_call=True, mode_specific_efficiency=True)
    recovery = len(timeline) - RECOVERY_QUARTERS
    anchor = plan["price_eur_mwh"].to_numpy()
    recovery_prices = forecast_recovery_prices(history, day, timeline, anchor, recovery)[recovery:]
    schedule = day_ahead + original["ida1_filled_mwh"].to_numpy()
    if bounds is not None and (np.any(schedule < low - 1e-8) or np.any(schedule > high + 1e-8)):
        raise RuntimeError(f"{date}: IDA1 fills fell outside the submitted order bounds")
    decision = afrr_backup_deadline(day.date()) - pd.Timedelta(minutes=5)
    options = dict(award_received_at=reserve_award_time(day), decision_at=decision)
    pricing = (day.date(), timeline)
    costs = (awards, battery, study.costs, recovery_prices, inputs.energy_limits)
    if pd.notna(issue) and issue < decision:
        quotes, backup = backup_offers(*pricing, schedule, *costs, position_known_at=issue, **options)
    else:
        low_quotes, low_ledger = backup_offers(*pricing, low, *costs, position_known_at=cutoff, **options)
        high_quotes, high_ledger = backup_offers(*pricing, high, *costs, position_known_at=cutoff, **options)
        # With a fixed power mode, only the high-power wear increment can vary with the fill.
        quotes = np.column_stack((np.maximum(low_quotes[:, 0], high_quotes[:, 0]),
                                  np.minimum(low_quotes[:, 1], high_quotes[:, 1])))
        backup = []
        for earlier, later in zip(low_ledger, high_ledger, strict=True):
            select = max if earlier["direction"] == "up" else min
            row = select((earlier, later), key=lambda item: item["break_even_eur_mwh"])
            backup.append({**row, "position_basis": "pending IDA1 fill bounds"})
    snapshot = original.assign(scheduled_mwh=schedule)
    result, updates = [], []
    for case in controls:
        if case == "auctions_afrr":
            protected = study.replay(day, plan, battery, reserve=commitment, recovery_start=recovery,
                                     ida1_snapshot=snapshot, auction_scenario_policy=auction_scenario_policy)
            orders = []
        else:
            protected, orders = replay_day(
                *common, RECENT, slippage, reserve=commitment, recovery_start=recovery, ida1_snapshot=snapshot,
                auction_scenario_policy=auction_scenario_policy,
            )
        check_earlier_auctions(original, protected)
        position = protected["scheduled_mwh"].to_numpy()
        if not commitment.baseline_is_feasible(position, np.full(len(timeline), .25), battery, recovery, TOLERANCE_MWH):
            raise RuntimeError(f"{date}: {case} dispatch violates reserve protection")
        if include_settled_metrics:
            verify_cash(protected)
        known = offer_updates(day.date(), timeline, schedule, protected, orders, awards, issue)
        for export_first in (True, False):
            calls, ledger = rolling_offer_profile(known, timeline, inputs.profiles[date], quotes, awards, battery,
                                                  study.costs, recovery_prices, inputs.energy_limits, export_first=export_first)
            delivery, meters = replay_profile(protected, awards, calls, battery, study.costs, recovery, export_first=export_first)
            energy = float(protected["net_eur"].sum())
            net = energy + receipts + delivery["energy_delta_eur"]
            if include_settled_metrics:
                cash = replay_market_cash(protected, capacity_eur=receipts, activation_eur=delivery["activation_eur"],
                                          imbalance_eur=meters.imbalance_eur.sum(), net_eur=net)
                costs = protected.final_import_fee_eur.sum() + meters[["grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum().sum()
                if abs(cash["Battery costs"] + costs) > 1e-6:
                    raise RuntimeError(f"{date}: {case} reserve cash did not reconcile to settled charges")
                delivery.update({"settled_market_cash": cash, "corrective_mwh": delivery["recovery_mwh"],
                                 "discharged_mwh": float(meters.exported_mwh.sum()),
                                 "auction_turnover_mwh": float(protected[["ida1_filled_mwh", "ida2_filled_mwh",
                                                                          "ida3_filled_mwh"]].abs().sum().sum())})
            result.append({"date": date, "case": case, "export_first": export_first, "status": "awarded",
                           "net_eur": net, "protected_energy_eur": energy, "capacity_eur": receipts, **delivery})
            updates.extend({**row, "case": case, "export_first": export_first} for row in ledger)
    return result, cleared.to_dict("records"), backup, updates
