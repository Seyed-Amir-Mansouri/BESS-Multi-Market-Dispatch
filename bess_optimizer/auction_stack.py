"""Replay sequential day-ahead and Spanish intraday auction decisions."""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .auction_calibration import rolling_quantiles
from .auction_history import confirmed_issues, gate_times, intraday_fit_history, report_times
from .dispatch import (
    Battery, TradingCosts, add_day_ahead_fill_guard, battery_for_delivery, battery_model, load_solution, make_solver, power_wear_at, solve_dispatch,
)
from .forecast import QUANTILES, fit_forecast
from .fundamental_history import coverage, saved_archive
from .ida1 import (
    ADAPTIVE_QUOTE_QUANTILES, BASELINE, SPREAD_FEATURES, AuctionAssumptions, AuctionScenarios, clear_bids, dispatch_after_fills,
    estimate_bid_economics, make_bids, recovery_inputs, scheduled_dispatch, spread_frame,
)
from .market import Market
from .market_inputs import read_market_inputs
from .omie import atomic_write
from .settlement import energy_settlement, wear_charges
from .weather import WEATHER_COLUMNS, weather_features

AUCTIONS = (Market.IDA1, Market.IDA2, Market.IDA3)
STACK_LABELS = tuple("Day-ahead + " + " + ".join(AUCTIONS[:i]) for i in range(1, 4))
DEFAULT_INPUT = Path("data/fresh")


@dataclass(frozen=True)
class AuctionBidReview:
    market: Market
    gate: pd.Timestamp
    timeline: pd.DatetimeIndex
    eligible: np.ndarray
    committed_mwh: np.ndarray
    da_prices: np.ndarray
    earlier_spreads: dict[Market, np.ndarray]
    price_quantiles: np.ndarray
    opposing_volume_mw: np.ndarray
    recovery_premiums: np.ndarray
    price_paths: np.ndarray
    battery: Battery
    proposed_mw: np.ndarray
    limit_eur_mwh: np.ndarray


def shrink_bids(offered, limits, multipliers):
    """Keep a subset of the outcomes already protected by the optimizer."""
    weights = np.asarray(multipliers, dtype=float)
    if weights.shape != offered.shape or not (np.isfinite(weights) & (weights >= 0.) & (weights <= 1.)).all():
        raise ValueError("A bid reviewer must supply one size multiplier between zero and one per delivery period")
    size = np.floor(np.abs(offered) * weights * 10 + 1e-7) / 10
    reviewed = np.sign(offered) * np.minimum(np.abs(offered), size)
    return reviewed, np.where(reviewed != 0., limits, np.nan)


def prepare_auction_forecast(auctions, esios, gas, market, archive, settings, *, weather=None,
                             update_weather=True, as_of=None):
    decision = market if as_of is None else as_of
    if AUCTIONS.index(decision) > AUCTIONS.index(market):
        raise ValueError("An auction cannot be forecast after its gate")
    fundamental_archive = saved_archive(settings)
    frame = spread_frame(auctions, esios, gas, market, as_of=decision, fundamental_archive=fundamental_archive)
    frame = frame.join(archive, on="delivery_utc", validate="one_to_one")
    eligible = frame["quarter"].ge(48 if market == Market.IDA3 else 0)
    frame = frame.loc[eligible].reset_index(drop=True)
    extra = list(SPREAD_FEATURES)
    if weather is not None:
        if market != Market.IDA1:
            raise ValueError("Archived weather features are currently configured for IDA1 only")
        frame = weather_features(frame, weather, Market.IDA1 if update_weather else Market.DAY_AHEAD)
        extra.extend(WEATHER_COLUMNS)
    for earlier in AUCTIONS[:AUCTIONS.index(decision)]:
        price = auctions.loc[auctions["market"].eq(earlier)].set_index("delivery_utc")
        snapshot = price.reindex(frame["delivery_utc"])
        issue = confirmed_issues(snapshot["volume_report_issued_at"].reset_index(drop=True), gate_times(frame["date"], earlier))
        known = issue.lt(frame["gate"]) & snapshot["status"].reset_index(drop=True).eq("cleared")
        col = f"{earlier.lower()}_known_spread"
        frame[col] = snapshot["price_eur_mwh"].reset_index(drop=True).where(known) - frame["da_price"]
        extra.append(col)

    train, calibration, history = intraday_fit_history(frame, market, decision, settings["train_end"], settings["calibration_end"])
    window = frame["date"].between(settings["test_start"], settings["test_end"])
    if "test_delivery_dates" in settings:
        window &= frame["date"].isin(pd.DatetimeIndex(settings["test_delivery_dates"]))
    test = frame.loc[window].copy()
    if test.empty or not test["ida_status"].isin(["cleared", "cancelled"]).all():
        raise ValueError(f"{market} has missing auction outcomes in the replay window")
    model = fit_forecast(train, calibration, use_gas=False, rolling=False, extra_features=tuple(extra),
                         scenario_quarters=range(48 if market == Market.IDA3 else 0, 96))
    quantiles = np.full((len(test), len(QUANTILES)), np.nan)
    ready = test["da_known"].to_numpy()
    if ready.any():
        quantiles[ready] = model.predict(test.loc[ready], calibration) + test.loc[ready, "da_price"].to_numpy()[:, None]
    metrics = {**score_auction_forecast(test, quantiles), "training_days": history["training"]["used_days"],
               "calibration_days": history["calibration"]["used_days"], "published_history": history}
    if fundamental_archive is not None:
        metrics["fundamental_availability"] = {"intervals": len(test), **coverage(test)}
    return frame, test, quantiles, model, metrics


def score_auction_forecast(test, quantiles):
    scored = test["da_known"].to_numpy() & test["ida_status"].eq("cleared").to_numpy()
    observed = test.loc[scored, "ida_price"].to_numpy()
    estimates = quantiles[scored]
    error = observed[:, None] - estimates
    if not error.size:
        return {"observations": 0, "median_mae_eur_mwh": None, "pinball_eur_mwh": None, "q10_q90_coverage": None,
                "q10_q90_mean_width_eur_mwh": None, "below_q10": None, "above_q90": None}
    if not np.isfinite(error).all():
        raise ValueError("Auction forecast evaluation needs finite prices and forecasts for scored intervals")
    return {
        "observations": len(error),
        "median_mae_eur_mwh": float(np.abs(error[:, 4]).mean()),
        "pinball_eur_mwh": float(np.maximum(QUANTILES * error, (QUANTILES - 1) * error).mean()),
        "q10_q90_coverage": float(((error[:, 2] >= 0) & (error[:, 6] <= 0)).mean()),
        "q10_q90_mean_width_eur_mwh": float((estimates[:, 6] - estimates[:, 2]).mean()),
        "below_q10": float((error[:, 2] < 0).mean()),
        "above_q90": float((error[:, 6] > 0).mean()),
    }


def recalibrate_auction(prepared, market, train_end):
    frame, test, fixed, model, metrics = prepared
    ready = test["da_known"].to_numpy()
    if not ready.any():
        return frame, test, fixed, model, {**metrics, "updated_days": 0, "fallback_days": 0}
    estimate, updates = rolling_quantiles(model, frame, test.loc[ready], market, train_end=train_end)
    quantiles = fixed.copy()
    quantiles[ready] = estimate + test.loc[ready, "da_price"].to_numpy()[:, None]
    revised = {**metrics, **score_auction_forecast(test, quantiles), **updates}
    return frame, test, quantiles, model, revised


def make_auction_stages(prepared, scenario_count, *, shared_dates=None):
    frame, test, quantiles, model, _ = prepared
    days = {}
    for day, indices in test.groupby("date").indices.items():
        rows = test.iloc[indices].set_index("delivery_utc")
        gate = rows["gate"].iloc[0]
        estimates = quantiles[indices]
        economics = None
        if rows["da_known"].all():
            quarters = rows["quarter"].to_numpy()
            volume, premium = recovery_inputs(frame, day, gate, quarters)
            seed = int(day.strftime("%Y%m%d"))
            if shared_dates is None:
                paths = model.scenarios(estimates, quarters, scenario_count, seed)
            else:
                indices = model.residual_dates.get_indexer(shared_dates)
                if len(indices) < scenario_count or (indices < 0).any():
                    raise ValueError("Not enough matching residual days for joint auction forecasts")
                sampled = np.random.default_rng(seed).choice(indices, scenario_count, replace=False)
                paths = model.scenarios_from_indices(estimates, quarters, sampled)
            economics = (volume, premium, paths)
        days[day] = (rows, estimates, economics)
    return days


def fit_auction(auctions, esios, gas, market, archive, settings, *, weather=None, update_weather=True):
    prepared = prepare_auction_forecast(auctions, esios, gas, market, archive, settings,
                                        weather=weather, update_weather=update_weather)
    if settings.get("auction_calibration") == "recent":
        prepared = recalibrate_auction(prepared, market, settings["train_end"])
    return make_auction_stages(prepared, settings["scenarios"]), prepared[-1]


def auction_order(stage, timeline, schedule, battery, costs, assumptions, solver, risk_weight,
                  max_terminal_error_mwh=None, *, acceptance_quantile=None, recovery_start=None, reserve=None,
                  correction=None, quote_quantiles=(), quote_audit=None, quote_seconds=5., market="IDA1",
                  economics_policy=None, continuation=None):
    rows, estimate, (volume, premium, paths) = stage
    positions = timeline.get_indexer(rows.index)
    if (positions < 0).any():
        raise ValueError("The order must use the original delivery timeline")
    # Quarters outside this auction have zero available volume, so cannot be changed.
    hours = np.full(len(timeline), 0.25)
    full_estimate = np.zeros((len(timeline), len(QUANTILES)))
    full_estimate[positions] = estimate
    full_opposing_paths = None
    if isinstance(paths, AuctionScenarios):
        full_opposing_paths = np.zeros((len(paths.prices), len(timeline), 2))
        full_opposing_paths[:, positions] = paths.opposing_volume_mw
        paths = paths.prices
    full_paths = np.zeros((len(paths), len(timeline)))
    full_paths[:, positions] = paths
    full_volume = np.zeros((len(timeline), 2))
    full_volume[positions] = volume
    economics = estimate_bid_economics(rows["da_price"].to_numpy(), full_estimate, full_paths,
                                      full_volume, premium, battery, costs, assumptions,
                                      acceptance_quantile=acceptance_quantile, market=market,
                                      quote_offset_eur_mwh=correction.corrective_price_offset_eur_mwh if correction else 0.,
                                      opposing_volume_paths=full_opposing_paths)
    base_risk_weight = risk_weight
    if economics_policy is not None:
        economics, risk_weight = economics_policy(market, economics, risk_weight)
    if correction is not None:
        return correction.quote_correction(schedule, hours, battery, economics, reserve, recovery_start,
                                           max_terminal_error_mwh, solver, costs, assumptions, risk_weight)
    current = scheduled_dispatch(schedule, hours, battery, solver)
    quotes = tuple(estimate_bid_economics(rows["da_price"].to_numpy(), full_estimate, full_paths,
                                         full_volume, premium, battery, costs, assumptions, acceptance_quantile=q, market=market,
                                         opposing_volume_paths=full_opposing_paths)
                   for q in quote_quantiles)
    if economics_policy is not None:
        quotes = tuple(economics_policy(market, option, base_risk_weight)[0] for option in quotes)
    return make_bids(current, hours, full_estimate, battery, costs, assumptions, solver,
                     economics, risk_weight, max_terminal_error_mwh, recovery_start=recovery_start, reserve=reserve,
                     quote_options=quotes, quote_audit=quote_audit, quote_seconds=quote_seconds, continuation=continuation)


def clear_auction_at_gate(rows, positions, offered, limits, market, costs, assumptions, prior_issue):
    prices = np.full(len(offered), np.nan)
    prices[positions] = rows["ida_price"].where(rows["ida_status"].eq("cleared"))
    fills = np.zeros(len(offered))
    fills[positions] = clear_bids(offered[positions], limits[positions], prices[positions],
                                 rows["ida_buy_volume"].to_numpy(), rows["ida_sell_volume"].to_numpy(), .25, assumptions)
    if np.any(offered):
        issue = rows["ida_published_at"]
        prior_issue = issue.max() if issue.notna().all() else pd.NaT
    actual = np.where(fills != 0, prices, 0.)
    trade = fills * actual
    fees = np.abs(fills) * assumptions.fee_eur_mwh
    tax = np.maximum(fills, 0.) * costs.sale_tax(actual, market)
    return fills, prices, trade, fees, tax, prior_issue


def bid_at_gate(market, stage, timeline, schedule, battery, costs, assumptions, solver, risk_weight, prior_issue,
                max_terminal_error_mwh=None, *, acceptance_quantile=None, order_policy=None, recovery_start=None, reserve=None,
                activation_observer=None, quote_quantiles=(), quote_seconds=5., economics_policy=None, continuation=None,
                bid_reviewer=None):
    if bid_reviewer is not None and order_policy is not None:
        raise ValueError("Choose one post-solve bid policy")
    rows, estimates, inputs = stage
    positions = timeline.get_indexer(rows.index)
    if (positions < 0).any():
        raise ValueError(f"{market} does not align with the day-ahead delivery periods")
    hours = np.full(len(timeline), 0.25)
    offered = np.zeros(len(timeline))
    limits = np.full(len(timeline), np.nan)
    gate = rows["gate"].iloc[0]
    reason = "Day-ahead publication unverified at gate"
    corrective = False
    quote_audit = {}
    if prior_issue is not None and (pd.isna(prior_issue) or prior_issue >= gate):
        reason = "Previous auction fill publication unverified at gate"
    elif inputs is not None:
        position, feasible = schedule, True
        if activation_observer is not None:
            position, reserve, feasible = activation_observer.planning_position(
                schedule, timeline, gate, battery, recovery_start, max_terminal_error_mwh, market.value,
            )
        corrective = not feasible and activation_observer.corrective_trades
        if feasible or corrective:
            offered, limits = auction_order(stage, timeline, position, battery, costs, assumptions, solver, risk_weight,
                                            max_terminal_error_mwh, acceptance_quantile=acceptance_quantile,
                                            recovery_start=recovery_start, reserve=reserve,
                                            correction=activation_observer if corrective else None,
                                            quote_quantiles=quote_quantiles, quote_audit=quote_audit, quote_seconds=quote_seconds,
                                            market=market, economics_policy=economics_policy, continuation=continuation)
            if order_policy is not None:
                proposed, limits = order_policy(market, timeline, schedule, offered, limits)
                if reserve is not None:
                    proposed = np.where(proposed * offered > 0, np.sign(offered) * np.minimum(np.abs(proposed), np.abs(offered)), 0)
                    limits = np.where(proposed != 0, limits, np.nan)
                offered = proposed
            if bid_reviewer is not None and not corrective and np.any(offered):
                volume, premium, paths = inputs
                prices = paths.prices if isinstance(paths, AuctionScenarios) else paths
                earlier = {m: rows[f"{m.lower()}_known_spread"].to_numpy(copy=True)
                           for m in AUCTIONS[:AUCTIONS.index(market)] if f"{m.lower()}_known_spread" in rows}
                context = AuctionBidReview(market, gate, timeline, positions.copy(), position.copy(),
                                           rows["da_price"].to_numpy(copy=True), earlier, estimates.copy(), volume.copy(),
                                           premium.copy(), prices.copy(), battery, offered.copy(), limits.copy())
                offered, limits = shrink_bids(offered, limits, bid_reviewer(context))
            if corrective:
                reason = "Corrective bids submitted" if np.any(offered) else "No corrective bid available"
            else:
                reason = "Bids submitted" if np.any(offered) else "No bids selected"
        else:
            reason = "Observed charge cannot protect existing commitments"
    fills, prices, trade, fees, tax, prior_issue = clear_auction_at_gate(rows, positions, offered, limits, market, costs,
                                                                       assumptions, prior_issue)
    if corrective:
        activation_observer.record_correction(position, reserve, hours, battery, recovery_start,
                                              max_terminal_error_mwh, offered, fills)
    if rows["ida_status"].eq("cancelled").all():
        reason = "Auction cancelled"
    prefix = market.lower()
    ledger = {f"{prefix}_price_eur_mwh": prices, f"{prefix}_limit_eur_mwh": limits,
              f"{prefix}_bid_mw": offered, f"{prefix}_filled_mwh": fills, f"{prefix}_status": reason,
              f"{prefix}_trade_eur": trade, f"{prefix}_fee_eur": fees, f"{prefix}_revenue_tax_eur": tax,
              f"{prefix}_position_known_at": prior_issue}
    if quote_quantiles:
        ledger[f"{prefix}_quote_solver_status"] = quote_audit.get("status", "no quote solve")
    if continuation is not None:
        ledger[f"{prefix}_target_soc_mwh"] = quote_audit.get("closing_target_mwh", battery.target_soc_mwh)
    return fills, trade - fees - tax, ledger, prior_issue


def settle(rows, da, schedule, cash, battery, costs, assumptions, solver, first_period):
    hours = np.full(len(schedule), 0.25)
    physical = dispatch_after_fills(schedule, hours, battery, solver, first_period)
    settlement = energy_settlement(physical.imported_mwh, physical.exported_mwh, schedule,
                                   rows["imbalance_up"], rows["imbalance_down"], costs,
                                   assumptions.final_import_fee_eur_mwh)
    wear = wear_charges(physical.exported_mwh, hours, costs)
    da_cash = da * rows["price_eur_mwh"].to_numpy()
    tax = np.maximum(da, 0) * costs.sale_tax(rows["price_eur_mwh"].to_numpy(), "DA")
    net = (da_cash + cash + settlement["imbalance_eur"] - settlement["final_import_fee_eur"]
           - settlement["grid_charge_eur"] - settlement["energy_tax_eur"] - wear - tax)
    return {**settlement, "net_eur": net, "scheduled_mwh": schedule.copy(),
            "soc_mwh": physical.soc_mwh, "wear_eur": wear, "da_trade_eur": da_cash, "da_revenue_tax_eur": tax,
            "exported_mwh": physical.exported_mwh, "imported_mwh": physical.imported_mwh}


def auction_oracle(da_prices, timeline, stages, day, battery, costs, assumptions, solver, *,
                   inventory_tolerance=None, fixed_day_ahead=None, minimum_day_ahead_fill=1., day_ahead_recovery_periods=None):
    """Hindsight benchmark with each auction's liquidity cap and zero imbalance."""
    coefficients = []
    for market in AUCTIONS:
        rows = stages[market][day][0].reindex(timeline)
        observed = rows["ida_status"].eq("cleared")
        prices = rows["ida_price"].where(observed, 0).to_numpy()
        buy = rows["ida_sell_volume"].where(observed).fillna(0).to_numpy()
        sell = rows["ida_buy_volume"].where(observed).fillna(0).to_numpy()
        buy_caps = np.floor(np.minimum(buy * assumptions.opposing_volume_share, battery.import_mw) * 10 + 1e-7) / 40
        sell_caps = np.floor(np.minimum(sell * assumptions.opposing_volume_share, battery.export_mw) * 10 + 1e-7) / 40
        coefficients.append((prices, buy_caps, sell_caps))
    return solve_auction_plan(da_prices, coefficients, battery, costs, assumptions, solver,
                              inventory_tolerance=inventory_tolerance, fixed_day_ahead=fixed_day_ahead,
                              minimum_day_ahead_fill=minimum_day_ahead_fill,
                              day_ahead_recovery_periods=day_ahead_recovery_periods)[0]


def solve_auction_plan(da_prices, coefficients, battery, costs, assumptions, solver, *, inventory_tolerance=None,
                       fixed_day_ahead=None, prospective_volume_mwh=None, price_margin_eur_mwh=0.0,
                       minimum_day_ahead_fill=1., day_ahead_recovery_periods=None):
    """Optimize a common physical schedule and its changes across auction price curves."""
    hours = np.full(len(da_prices), 0.25)
    model = battery_model(hours, battery, costs=costs)
    model.stage = pyo.RangeSet(0, len(coefficients) - 1)
    model.buy = pyo.Var(model.stage, model.period, bounds=lambda m, s, t: (0, coefficients[s][1][t]))
    model.sell = pyo.Var(model.stage, model.period, bounds=lambda m, s, t: (0, coefficients[s][2][t]))
    da_net = {t: model.discharge[t] - model.charge[t] - sum(model.sell[s, t] - model.buy[s, t] for s in model.stage)
              for t in model.period}
    model.base_power = pyo.Constraint(model.period, rule=lambda m, t: pyo.inequality(
        -battery.import_mw * 0.25, da_net[t], battery.export_mw * 0.25,
    ))
    def interim_power(m, s, t):
        position = da_net[t] + sum(m.sell[k, t] - m.buy[k, t] for k in range(s + 1))
        return pyo.inequality(-battery.import_mw * 0.25, position, battery.export_mw * 0.25)

    model.interim_power = pyo.Constraint([0, 1], model.period, rule=interim_power)
    if prospective_volume_mwh is not None:
        model.volume_budget = pyo.Constraint(model.stage, rule=lambda m, s: sum(
            m.buy[s, t] + m.sell[s, t] for t in m.period
        ) <= prospective_volume_mwh)
    if fixed_day_ahead is not None:
        model.fixed_day_ahead = pyo.Constraint(model.period, rule=lambda m, t: da_net[t] == fixed_day_ahead[t])
    protect_day_ahead = fixed_day_ahead is None and minimum_day_ahead_fill < 1.
    if inventory_tolerance is not None or protect_day_ahead:
        def stage_inventory(block, step):
            block.transfer_attributes_from(battery_model(hours, battery))
            if step:
                end = block.soc[len(da_prices) - 1]
                end.unfix()
                end.setlb(max(0, battery.target_soc_mwh - inventory_tolerance))
                end.setub(min(battery.usable_mwh, battery.target_soc_mwh + inventory_tolerance))
            block.position = pyo.Constraint(block.period, rule=lambda b, t: b.discharge[t] - b.charge[t] ==
                                            da_net[t] + sum(model.sell[k, t] - model.buy[k, t] for k in range(step)))

        # The fixed starting schedule was already checked by the day-ahead replay.
        first = 1 if fixed_day_ahead is not None else 0
        last = len(AUCTIONS) if inventory_tolerance is not None else 1
        model.interim_inventory = pyo.Block(range(first, last), rule=stage_inventory)
        if protect_day_ahead:
            add_day_ahead_fill_guard(model.interim_inventory[0], hours, battery, minimum_day_ahead_fill,
                                    day_ahead_recovery_periods, start=battery.initial_soc_mwh, target=battery.target_soc_mwh)
    transaction_cost = assumptions.fee_eur_mwh + price_margin_eur_mwh
    da_levy = costs.sale_tax(da_prices, "DA")
    ida_levy = [costs.sale_tax(stage[0], AUCTIONS[s] if s < len(AUCTIONS) else "") for s, stage in enumerate(coefficients)]
    da_revenue_tax = 0.
    if np.any(da_levy):
        taxed = np.flatnonzero(da_levy > 0).tolist()
        model.da_sale = pyo.Var(taxed, bounds=(0., battery.export_mw * .25))
        model.da_sale_floor = pyo.Constraint(taxed, rule=lambda m, t: m.da_sale[t] >= da_net[t])
        da_revenue_tax = sum(da_levy[t] * model.da_sale[t] for t in taxed)
    model.objective = pyo.Objective(expr=sum(
        da_prices[t] * da_net[t] - costs.marginal_import_eur_mwh * model.charge[t]
        - assumptions.final_import_fee_eur_mwh * model.charge[t]
        - costs.marginal_export_eur_mwh * model.discharge[t] - power_wear_at(model, t)
        + sum(coefficients[s][0][t] * (model.sell[s, t] - model.buy[s, t])
              - ida_levy[s][t] * model.sell[s, t]
              - transaction_cost * (model.sell[s, t] + model.buy[s, t]) for s in model.stage)
        for t in model.period
    ) - da_revenue_tax, sense=pyo.maximize)
    load_solution(model, solver)
    return pyo.value(model.objective), np.array([pyo.value(da_net[t]) for t in model.period])


def recorded_ida1(timeline, da, snapshot, costs=None):
    if not timeline.equals(pd.DatetimeIndex(snapshot["delivery_utc"])):
        raise ValueError("The recorded IDA1 positions must align with the day-ahead schedule")
    entries = {key: snapshot[key].to_numpy() for key in snapshot if key.startswith("ida1_")}
    fills = entries["ida1_filled_mwh"]
    if not np.allclose(da + fills, snapshot["scheduled_mwh"], atol=1e-6, rtol=0):
        raise ValueError("The recorded IDA1 fills do not reconcile with the open energy position")
    traded = entries["ida1_trade_eur"] - entries["ida1_fee_eur"]
    if costs is not None:
        tax = costs.sale_tax(np.where(fills > 0, entries["ida1_trade_eur"], 0.), "IDA1")
        entries["ida1_revenue_tax_eur"] = tax
        traded -= tax
    bid = entries["ida1_bid_mw"] != 0
    reports = report_times(snapshot.loc[bid, "ida1_position_known_at"])
    issue = None if not bid.any() else (reports.max() if reports.notna().all() else pd.NaT)
    return fills, traded, entries, issue


def replay_auction_day(rows, stages, day, battery, costs, assumptions, solver, risk_weight,
                       max_terminal_error_mwh=None, *, acceptance_quantile=None, order_policy=None, reserve=None,
                       recovery_start=0, ida1_snapshot=None, quote_quantiles=(), quote_seconds=5., planned_reserve=None):
    """Settle each stage of a delivery day from the same starting day-ahead schedule."""
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    if (not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
            or not rows["duration_minutes"].eq(15).all()):
        raise ValueError(f"{day:%Y-%m-%d}: incomplete quarter-hour timeline")
    if not np.allclose(rows["price_eur_mwh"], stages[Market.IDA1][day][0]["da_price"], atol=1e-8, rtol=0):
        raise ValueError(f"{day:%Y-%m-%d}: day-ahead prices differ from the baseline archive")

    da = rows["exported_mwh"].to_numpy() - rows["imported_mwh"].to_numpy()
    schedule, cash = da.copy(), np.zeros(len(da))
    first_period, issue, ledger = 0, None, {}
    yield rows.assign(**settle(rows, da, schedule, cash, battery, costs, assumptions, solver, 0), strategy=BASELINE)
    for market, label in zip(AUCTIONS, STACK_LABELS, strict=True):
        protected = reserve if market != Market.IDA1 else planned_reserve
        recovery = max(recovery_start, protected.recovery_start if protected is not None else 0)
        stage = stages[market][day]
        if market == Market.IDA1 and ida1_snapshot is not None:
            fills, trade, new_entries, issue = recorded_ida1(timeline, da, ida1_snapshot, costs)
        else:
            fills, trade, new_entries, issue = bid_at_gate(
                market, stage, timeline, schedule, battery, costs, assumptions, solver, risk_weight, issue,
                max_terminal_error_mwh, acceptance_quantile=acceptance_quantile, order_policy=order_policy,
                recovery_start=recovery, reserve=protected, quote_quantiles=quote_quantiles, quote_seconds=quote_seconds,
            )
        schedule += fills
        cash += trade
        ledger.update(new_entries)
        if np.any(fills):
            first_period = int(timeline.get_indexer(stage[0].index)[0])
        physical = settle(rows, da, schedule, cash, battery, costs, assumptions, solver, max(first_period, recovery))
        yield rows.assign(**ledger, **physical, strategy=label)


def run(args):
    settings = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    if settings["market"] != "Day-ahead":
        raise ValueError("The baseline must be a day-ahead backtest")
    battery, costs = Battery(**settings["battery"]), TradingCosts(**settings["costs"])
    overrides = {"fee_eur_mwh": args.fee, "quote_buffer_eur_mwh": args.quote_buffer,
                 "opposing_volume_share": args.volume_share, "marginal_fill": args.marginal_fill,
                 "final_import_fee_eur_mwh": args.final_import_fee}
    assumptions = AuctionAssumptions(**{**settings.get("auction_assumptions", {}),
                                        **{key: value for key, value in overrides.items() if value is not None}})
    guard = settings.get("day_ahead_fill_guard", {})
    guard_options = {"minimum_day_ahead_fill": guard.get("minimum_fraction", 1.),
                     "day_ahead_recovery_periods": guard.get("recovery_periods")}
    settings["auction_calibration"] = args.auction_calibration
    solver = make_solver(args.solver)
    (auctions, esios, gas), fingerprints = read_market_inputs(args.auctions, args.esios, args.gas)
    auctions["delivery_utc"] = pd.to_datetime(auctions["delivery_utc"], utc=True, format="mixed")
    esios["delivery_utc"] = pd.to_datetime(esios["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    baseline = pd.read_csv(args.baseline / "dispatch.csv").query("strategy == 'Median forecast'")
    baseline["delivery_utc"] = pd.to_datetime(baseline["delivery_utc"], utc=True, format="mixed")
    baseline["date"] = pd.to_datetime(baseline["date"])
    if not baseline["duration_minutes"].eq(15).all():
        raise ValueError("The auction stack requires quarter-hour delivery periods")

    stages, scores = {}, {}
    for market in AUCTIONS:
        stages[market], scores[market] = fit_auction(auctions, esios, gas, market, archive, settings)
        print(f"{market} fitted on {scores[market]['training_days']} days", flush=True)
    results = []
    oracle_eur = 0.0
    auction_oracle_eur = 0.0
    oracle_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + assumptions.final_import_fee_eur_mwh)
    for day, original in baseline.sort_values("delivery_utc").groupby("date"):
        rows = original.join(archive, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
        delivery_battery = battery_for_delivery(battery, rows)
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        prices = rows["price_eur_mwh"].to_numpy()
        hours = rows["duration_minutes"].to_numpy() / 60
        results.extend(replay_auction_day(rows, stages, day, delivery_battery, costs, assumptions, solver, args.risk_weight,
                                          args.max_terminal_error_mwh,
                                          quote_quantiles=ADAPTIVE_QUOTE_QUANTILES if args.adaptive_quotes else (),
                                          quote_seconds=args.quote_seconds))
        hindsight = solve_dispatch(prices, hours, delivery_battery, oracle_costs, solver, **guard_options)
        oracle_eur += float(hindsight.settle(prices, oracle_costs, hours=hours).sum())
        auction_oracle_eur += auction_oracle(prices, timeline, stages, day, delivery_battery, costs, assumptions, solver, **guard_options)
    output = pd.concat(results, ignore_index=True)
    metadata = {**settings, "market": "Sequential auction replay", "solver": solver[0],
                "auction_market_inputs_sha256": fingerprints,
                "auction_market_input_paths": {key: str(getattr(args, key)) for key in fingerprints},
                "auction_assumptions": asdict(assumptions),
                "day_ahead_forecast_mode": settings.get("forecast_mode", "fixed"),
                "forecast_mode": f"Intraday spreads, {args.auction_calibration} calibration", "forecast_scores": scores,
                "auction_stack": {"strategies": [*reversed(STACK_LABELS), BASELINE], "risk_weight": args.risk_weight,
                                  "assumptions": asdict(assumptions), "day_ahead_oracle_eur": oracle_eur,
                                  "auction_oracle_eur": auction_oracle_eur,
                                  "oracle_charge_targets": "Conditional on the recorded day-ahead overnight commitments",
                                  "quote_quantiles": ADAPTIVE_QUOTE_QUANTILES if args.adaptive_quotes else (),
                                  "quote_seconds": args.quote_seconds,
                                  "max_terminal_error_mwh": args.max_terminal_error_mwh}}
    atomic_write(args.output / "dispatch.csv", output.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(metadata, indent=2).encode("utf-8"))
    print(output.groupby("strategy")["net_eur"].sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("auctions", "esios", "gas"):
        stem = {"auctions": "omie", "gas": "mibgas"}.get(source, source)
        parser.add_argument(f"--{source}", type=Path, default=DEFAULT_INPUT / f"{stem}_combined.csv")
    parser.add_argument("--baseline", type=Path, default=Path("runs/day_ahead_november"))
    parser.add_argument("--output", type=Path, default=Path("runs/auction_stack_november"))
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    parser.add_argument("--risk-weight", type=float, default=0.10)
    parser.add_argument("--auction-calibration", choices=("fixed", "recent"), default="fixed")
    parser.add_argument("--adaptive-quotes", action="store_true", help="Choose the bid quantity and limit together")
    parser.add_argument("--quote-seconds", type=float, default=5., help="Solver time per auction for adaptive quotes")
    parser.add_argument("--fee", type=float, help="Trading fee per filled intraday MWh")
    parser.add_argument("--quote-buffer", type=float, help="Bid offset from the median forecast in EUR/MWh")
    parser.add_argument("--volume-share", type=float, help="Maximum share of opposite cleared volume")
    parser.add_argument("--marginal-fill", type=float, help="Fill fraction at the exact bid limit")
    parser.add_argument("--final-import-fee", type=float, help="Fee per MWh of final scheduled imports")
    parser.add_argument("--max-terminal-error-mwh", type=float,
                        help="Limit end-of-day scheduled SOC deviation under any combination of auction fills")
    args = parser.parse_args()
    if args.output.resolve() == args.baseline.resolve() or not 0 <= args.risk_weight <= 1:
        parser.error("Use a distinct result directory and a risk weight in [0, 1]")
    if not np.isfinite(args.quote_seconds) or args.quote_seconds <= 0:
        parser.error("Provide a positive solver time for adaptive quotes")
    if args.max_terminal_error_mwh is not None and (
        not np.isfinite(args.max_terminal_error_mwh) or args.max_terminal_error_mwh < 0
    ):
        parser.error("Terminal inventory tolerance must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
