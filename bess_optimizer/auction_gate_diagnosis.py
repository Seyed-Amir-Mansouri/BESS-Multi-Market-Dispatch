"""Measure the value of better information at an individual intraday auction."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS
from .day_ahead_horizon import forward_forecast
from .dispatch import make_solver, solve_dispatch
from .five_market_benchmark import auction_opportunities
from .ida1 import auction_quote_limits, price_fill_fraction
from .intraday_quarter_study import verify_dispatch
from .intraday_rule_study import MARKETS, directional_rates
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import (
    FIXED, TOLERANCE_MWH, asset_settings, auction_paths, baseline_rows, replay_contract, stages_for_days, verify_reference,
)
from .reserve_commitment import charge_change
from .rolling_continuous import recovery_history, replay_day
from .settlement import export_levy

PROBES = ("price", "liquidity", "both")


def realized_inputs(stage, opportunities, timeline, auction):
    rows, estimates, _ = stage
    cleared = rows["ida_status"].eq("cleared")
    prices = rows["ida_price"].where(cleared).to_numpy()
    buy_limit, sell_limit = auction_quote_limits(estimates, auction)
    positions = timeline.get_indexer(rows.index)
    price_known = np.zeros(len(timeline), dtype=bool)
    price_known[positions] = np.isfinite(prices)
    liquidity = np.zeros((2, len(timeline)))
    volume = rows[["ida_sell_volume", "ida_buy_volume"]].fillna(0).clip(lower=0).to_numpy().T
    liquidity[:, positions] = np.floor(volume * auction.opposing_volume_share * 10 + 1e-7) / 10 * cleared.to_numpy()
    executable = np.zeros_like(liquidity)
    for side, fraction in enumerate((price_fill_fraction(buy_limit - prices, auction.marginal_fill),
                                     price_fill_fraction(prices - sell_limit, auction.marginal_fill))):
        for period, acceptance in zip(positions, fraction, strict=True):
            if acceptance <= 0 or period not in opportunities:
                continue
            opportunity = opportunities[period]
            filled = opportunity.buy_mwh if side == 0 else opportunity.sell_mwh
            executable[side, period] = np.ceil(40. * filled / acceptance - 1e-7) / 10.
    return np.nan_to_num(prices, nan=0.)[None, :], liquidity, executable, price_known


def reveal_execution(economics, prices, eligible, known, executable, auction):
    """Reveal whether the fixed quotes clear and cap the volume, holding price uncertainty within those limits."""
    realized = np.zeros_like(economics.buy_limit)
    realized[eligible] = prices
    buy = price_fill_fraction(economics.buy_limit - realized, auction.marginal_fill) * known
    sell = price_fill_fraction(realized - economics.sell_limit, auction.marginal_fill) * known
    buy_paths = np.broadcast_to(buy, economics.buy_paths.shape)
    sell_paths = np.broadcast_to(sell, economics.sell_paths.shape)
    lower = np.where(sell > 0., economics.sell_limit, -np.inf)
    upper = np.where(buy > 0., economics.buy_limit, np.inf)
    exact = ((buy > 0.) & (buy < 1.)) | ((sell > 0.) & (sell < 1.))
    constrained_prices = np.clip(economics.price_paths, np.where(exact, realized, lower), np.where(exact, realized, upper))
    net_sale = constrained_prices - export_levy(constrained_prices, economics.sell_tax_fraction) - auction.fee_eur_mwh
    return replace(economics, buy_cap=np.minimum(economics.buy_cap, executable[0]),
                   sell_cap=np.minimum(economics.sell_cap, executable[1]),
                   buy_fill=buy, sell_fill=sell, buy_paths=buy_paths, sell_paths=sell_paths, price_paths=constrained_prices,
                   buy_value=(-buy_paths * (constrained_prices + auction.fee_eur_mwh)).mean(axis=0),
                   sell_value=(sell_paths * net_sale).mean(axis=0))


def gate_features(market, day, stage, timeline, opening, baseline, battery, rates, auction):
    rows, quantiles, (volume, premiums, _) = stage
    indices = timeline.get_indexer(rows.index)
    soc = battery.initial_soc_mwh + np.r_[0., np.cumsum(charge_change(opening, battery))]
    buy, sell = auction_quote_limits(quantiles, auction)
    tag = market.lower()
    return pd.DataFrame({
        "date": day.date().isoformat(), "market": market, "delivery_utc": rows.index, "gate_utc": rows["gate"].to_numpy(),
        "day_ahead_eur_mwh": rows["da_price"].to_numpy(),
        "ida1_known_spread": rows["ida1_known_spread"].to_numpy() if "ida1_known_spread" in rows else np.nan,
        "ida2_known_spread": rows["ida2_known_spread"].to_numpy() if "ida2_known_spread" in rows else np.nan,
        "q10_eur_mwh": quantiles[:, 2], "q50_eur_mwh": quantiles[:, 4], "q90_eur_mwh": quantiles[:, 6],
        "bid_buy_limit_eur_mwh": buy, "bid_sell_limit_eur_mwh": sell,
        "expected_opposing_buy_mw": volume[:, 0], "expected_opposing_sell_mw": volume[:, 1],
        "pre_gate_position_mwh": opening[indices], "projected_soc_before_period_mwh": soc[indices],
        "pre_gate_closing_soc_mwh": soc[-1], "overnight_target_mwh": battery.target_soc_mwh,
        "forecast_deficit_recovery_eur_mwh": rates[0], "forecast_surplus_recovery_eur_mwh": rates[1],
        "deficit_premium_eur_mwh": premiums[0], "surplus_premium_eur_mwh": premiums[1],
        "current_bid_mw": baseline[f"{tag}_bid_mw"].to_numpy()[indices],
    })


def load_control(path):
    control = pd.read_csv(path, parse_dates=["date"])
    control = control.loc[control["strategy"].eq(FIXED)].set_index("date")
    if len(control) < 2:
        raise ValueError("The fixed two-day control needs at least two delivery dates")
    dates = pd.date_range(control.index.min(), control.index.max())
    if not control.index.equals(dates):
        raise ValueError("Use a complete fixed two-day overnight replay")
    return control, dates


def control_day_plan(day, sessions, forward, last, stored, battery, costs, bounds, solver):
    day_rows = sessions[day].reset_index(drop=True)
    hours = day_rows["duration_minutes"].to_numpy() / 60.
    current = day_rows["q50"].to_numpy()
    horizon_prices, horizon_hours, interim = current, hours, None
    if day < last:
        upcoming = sessions[day + pd.Timedelta(days=1)]
        shift = np.median(current) - np.median(forward.loc[day_rows["delivery_utc"]])
        horizon_prices = np.r_[current, forward.loc[upcoming["delivery_utc"]].to_numpy() + shift]
        horizon_hours = np.r_[hours, upcoming["duration_minutes"].to_numpy() / 60.]
        interim = (len(hours) - 1, *bounds)
    asset = replace(battery, initial_soc_mwh=stored["opening_soc_mwh"], terminal_soc_mwh=battery.target_soc_mwh)
    plan = solve_dispatch(horizon_prices, horizon_hours, asset, costs, solver, interim_soc_bounds=interim)
    target = float(np.clip(plan.soc_mwh[len(hours) - 1], *bounds))
    if abs(target - stored["closing_soc_mwh"]) > 1e-6:
        raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the two-day charge target")
    asset = replace(asset, terminal_soc_mwh=target)
    scheduled = day_rows.assign(imported_mwh=plan.imported_mwh[:len(hours)], exported_mwh=plan.exported_mwh[:len(hours)])
    return scheduled, asset


def known_day_ahead_plan(schedule, battery, costs, solver, prices=None):
    """Reveal only today's day-ahead price while keeping the original linked charge target."""
    hours = schedule["duration_minutes"].to_numpy() / 60.
    clear = schedule["price_eur_mwh"].to_numpy() if prices is None else prices
    plan = solve_dispatch(clear, hours, battery, costs, solver)
    return schedule.assign(imported_mwh=plan.imported_mwh, exported_mwh=plan.exported_mwh)


def day_ahead_price_factors(schedule):
    actual, forecast = schedule[["price_eur_mwh", "q50"]].to_numpy().T
    level_error = np.median(actual) - np.median(forecast)
    return {"level": forecast + level_error, "shape": actual - level_error, "price": actual}


def linked_day_ahead_plans(days, sessions, control, battery, costs, bounds, solver, *, block_days=7):
    """Choose overnight charge with known day-ahead prices and matched endpoints per block."""
    for start in range(0, len(days), block_days):
        block = days[start:start + block_days]
        rows = pd.concat([sessions[day] for day in block])
        endpoints = np.cumsum([len(sessions[day]) for day in block])
        opening = float(control.at[block[0], "opening_soc_mwh"])
        final = float(control.at[block[-1], "closing_soc_mwh"])
        linked = replace(battery, initial_soc_mwh=opening, terminal_soc_mwh=final)
        plan = solve_dispatch(rows["price_eur_mwh"].to_numpy(), rows["duration_minutes"].to_numpy() / 60.,
                              linked, costs, solver, interim_soc_bounds=[(end - 1, *bounds) for end in endpoints[:-1]])
        first = 0
        for day, end in zip(block, endpoints, strict=True):
            closing = float(plan.soc_mwh[end - 1])
            daily = replace(battery, initial_soc_mwh=opening, terminal_soc_mwh=closing)
            yield day, (sessions[day].assign(imported_mwh=plan.imported_mwh[first:end], exported_mwh=plan.exported_mwh[first:end]), daily)
            first, opening = end, closing


def run(args):
    control, dates = load_control(args.control)
    options = SimpleNamespace(**vars(args), reference=None,
                              replay_window=(dates[0].date().isoformat(), dates[-1].date().isoformat()))
    metadata, _, inputs, hashes, imbalance, rows = baseline_rows(options)
    battery, costs, auction, bounds = asset_settings(metadata, None)
    full_control = args.four_auctions or args.day_ahead_factors
    markets = AUCTIONS if full_control else MARKETS
    probes = (*PROBES, "execution") if args.four_auctions else PROBES
    if full_control:
        verify_reference(args.control.parent, control, replay_contract(metadata, hashes, bounds, markets))
    da_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + auction.final_import_fee_eur_mwh)
    solver = make_solver(args.solver)
    wanted = dates[(dates >= pd.Timestamp(args.start or dates[0])) & (dates <= pd.Timestamp(args.end or dates[-1]))]
    if not len(wanted):
        raise ValueError("Choose dates within the two-day control run")
    stages = stages_for_days(inputs, imbalance, metadata, wanted[0], wanted[-1])
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    prices, actual, _ = forward_forecast(inputs, metadata, timeline)
    np.testing.assert_allclose(actual, rows["price_eur_mwh"], atol=1e-8, rtol=0)
    forward = pd.Series(prices, index=timeline)
    sessions = dict(tuple(rows.groupby("date", sort=True)))
    linked = (dict(linked_day_ahead_plans(wanted, sessions, control, battery, da_costs, bounds, solver))
              if args.day_ahead_factors else {})
    recovery = None if args.day_ahead_factors else recovery_history(imbalance, inputs[0])
    data, features, outcomes = [], [], []

    for day in wanted:
        stored = control.loc[day]
        scheduled, asset = control_day_plan(day, sessions, forward, dates[-1], stored, battery, da_costs, bounds, solver)
        timeline = pd.DatetimeIndex(scheduled["delivery_utc"])
        opportunities = {market: {item.period: item for item in auction_opportunities(
            stages[market][day], timeline, battery, auction)} for market in markets}

        def replay(probe_market=None, probe=None, market_data=None, *, day_plan=scheduled, day_asset=asset):
            observed = {}

            def paths(market, times, position, anchor, estimates, depth, scenarios):
                observed[market] = position.copy()
                if market == probe_market and probe in ("price", "both"):
                    return market_data[0]
                return auction_paths(market, times, position, anchor, estimates, depth, scenarios)

            def cap(market, economics, risk):
                if market != probe_market:
                    return economics, risk
                if probe == "price":
                    return replace(economics, buy_cap=np.where(market_data[3], economics.buy_cap, 0.),
                                   sell_cap=np.where(market_data[3], economics.sell_cap, 0.)), risk
                if probe == "execution":
                    eligible = timeline.get_indexer(stages[market][day][0].index)
                    return reveal_execution(economics, market_data[0][0], eligible, market_data[3], market_data[2], auction), risk
                buy, sell = market_data[1 if probe == "liquidity" else 2]
                return replace(economics, buy_cap=np.minimum(economics.buy_cap, buy),
                               sell_cap=np.minimum(economics.sell_cap, sell)), risk

            result, _ = replay_day(day_plan, day, stages, {}, np.zeros(2), day_asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], TOLERANCE_MWH, None, 0., eligible_auctions=markets,
                                   auction_scenario_policy=paths, auction_economics_policy=cap if probe is not None else None)
            verify_dispatch(result, day, opportunities, day_asset, eligible_auctions=markets)
            return result, observed

        baseline, known = replay()
        original_profit = float(baseline["net_eur"].sum())
        if abs(original_profit - stored["net_eur"]) >= .02:
            raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the current strategy's settled cash")
        if args.day_ahead_factors:
            plans = {name: (known_day_ahead_plan(scheduled, asset, da_costs, solver, prices), asset)
                     for name, prices in day_ahead_price_factors(scheduled).items()}
            plans["price_flexible_overnight"] = linked[day]
            for name, (plan, probe_asset) in plans.items():
                traded, _ = replay(day_plan=plan, day_asset=probe_asset)
                net = float(traded["net_eur"].sum())
                data.append({"date": day.date().isoformat(), "market": Market.DAY_AHEAD, "probe": name,
                             "current_eur": original_profit, "probe_eur": net, "gain_eur": net - original_profit,
                             "opening_soc_mwh": probe_asset.initial_soc_mwh, "closing_soc_mwh": probe_asset.target_soc_mwh})
            print(f"{day:%Y-%m-%d}: checked day-ahead price shape and overnight charge", flush=True)
            continue
        if args.four_auctions:
            actual_plan = known_day_ahead_plan(scheduled, asset, da_costs, solver)
            traded, _ = replay(day_plan=actual_plan)
            net = float(traded["net_eur"].sum())
            data.append({"date": day.date().isoformat(), "market": Market.DAY_AHEAD, "probe": "price",
                         "current_eur": original_profit, "probe_eur": net, "gain_eur": net - original_profit})
        rates = directional_rates(recovery, day, timeline, scheduled["price_eur_mwh"].to_numpy(), asset, costs) or (np.nan, np.nan)
        for index, market in enumerate(markets):
            tag = market.lower()
            stage = stages[market][day]
            before = baseline[f"{tag}_filled_mwh"].to_numpy()
            bid = baseline[f"{tag}_bid_mw"].to_numpy()
            market_data = realized_inputs(stage, opportunities[market], timeline, auction)
            results = {"date": day.date().isoformat(), "market": market, "delivery_utc": timeline,
                       "clearing_price_eur_mwh": baseline[f"{tag}_price_eur_mwh"].to_numpy(), "current_fill_mwh": before}
            if market in known:
                features.append(gate_features(market, day, stage, timeline, known[market], baseline, asset, rates, auction))
            for probe in probes:
                traded, observed = replay(market, probe, market_data)
                if market in known:
                    np.testing.assert_allclose(known[market], observed[market], atol=1e-8, rtol=0)
                for earlier in markets[:index]:
                    column = f"{earlier.lower()}_filled_mwh"
                    np.testing.assert_allclose(baseline[column], traded[column], atol=1e-8, rtol=0)
                after = traded[f"{tag}_filled_mwh"].to_numpy()
                results[f"{probe}_fill_mwh"] = after
                new_fill = (np.abs(before) <= 1e-8) & (np.abs(after) > 1e-8)
                net = float(traded["net_eur"].sum())
                data.append({"date": day.date().isoformat(), "market": market, "probe": probe, "current_eur": original_profit,
                             "probe_eur": net, "gain_eur": net - original_profit,
                             "new_fills_no_bid": int((new_fill & (np.abs(bid) <= 1e-8)).sum()),
                             "new_fills_prior_bid": int((new_fill & (np.abs(bid) > 1e-8)).sum())})
            outcomes.append(pd.DataFrame(results))
        print(f"{day:%Y-%m-%d}: checked price and liquidity at each gate", flush=True)

    daily = pd.DataFrame(data)
    report = {"dates": wanted.strftime("%Y-%m-%d").tolist(), "market_inputs_sha256": hashes, "solver": solver[0],
              "markets": [Market.DAY_AHEAD, *markets] if full_control else list(markets), "probes": list(daily["probe"].unique())}
    if args.four_auctions:
        report["day_ahead_probe"] = "today's realized price with fixed opening and closing charge"
    if args.day_ahead_factors:
        report["overnight_probe"] = "known day-ahead prices in linked seven-day blocks, common endpoints and charge limits"
    gate_data = (pd.concat(features, ignore_index=True) if features
                 else pd.DataFrame(columns=["date", "market", "delivery_utc", "gate_utc"]))
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "gate_inputs.csv", gate_data.to_csv(index=False).encode())
    if outcomes:
        atomic_write(args.output / "outcomes.csv", pd.concat(outcomes, ignore_index=True).to_csv(index=False).encode())
    atomic_write(args.output / "diagnosis.json", json.dumps(report, indent=2).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "control", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--four-auctions", action="store_true", help="Test day-ahead and all three intraday auctions on the matched control")
    mode.add_argument("--day-ahead-factors", action="store_true", help="Separate day-ahead price level, shape and linked charge decisions")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
