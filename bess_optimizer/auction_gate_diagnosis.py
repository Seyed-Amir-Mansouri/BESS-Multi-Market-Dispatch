"""Measure the value of better information at an individual intraday auction."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .day_ahead_horizon import forward_forecast
from .dispatch import make_solver, solve_dispatch
from .five_market_benchmark import auction_opportunities
from .ida1 import auction_quote_limits, price_fill_fraction
from .intraday_quarter_study import verify_dispatch
from .intraday_rule_study import MARKETS, directional_rates
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import FIXED, TOLERANCE_MWH, asset_settings, auction_paths, baseline_rows, stages_for_days
from .reserve_commitment import charge_change
from .rolling_continuous import recovery_history, replay_day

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


def gate_features(market, day, stage, timeline, opening, baseline, battery, rates, auction):
    rows, quantiles, (volume, premiums, _) = stage
    indices = timeline.get_indexer(rows.index)
    soc = battery.initial_soc_mwh + np.r_[0., np.cumsum(charge_change(opening, battery))]
    buy, sell = auction_quote_limits(quantiles, auction)
    tag = market.lower()
    return pd.DataFrame({
        "date": day.date().isoformat(), "market": market, "delivery_utc": rows.index, "gate_utc": rows["gate"].to_numpy(),
        "day_ahead_eur_mwh": rows["da_price"].to_numpy(),
        "ida1_known_spread": rows["ida1_known_spread"].to_numpy(),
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


def run(args):
    control, dates = load_control(args.control)
    options = SimpleNamespace(**vars(args), reference=None,
                              replay_window=(dates[0].date().isoformat(), dates[-1].date().isoformat()))
    metadata, _, inputs, hashes, imbalance, rows = baseline_rows(options)
    battery, costs, auction, bounds = asset_settings(metadata, None)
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
    recovery = recovery_history(imbalance, inputs[0])
    data, features, outcomes = [], [], []

    for day in wanted:
        stored = control.loc[day]
        scheduled, asset = control_day_plan(day, sessions, forward, dates[-1], stored, battery, da_costs, bounds, solver)
        timeline = pd.DatetimeIndex(scheduled["delivery_utc"])
        opportunities = {market: {item.period: item for item in auction_opportunities(
            stages[market][day], timeline, battery, auction)} for market in MARKETS}

        def replay(probe_market=None, probe=None, market_data=None):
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
                buy, sell = market_data[1 if probe == "liquidity" else 2]
                return replace(economics, buy_cap=np.minimum(economics.buy_cap, buy),
                               sell_cap=np.minimum(economics.sell_cap, sell)), risk

            result, _ = replay_day(scheduled, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], TOLERANCE_MWH, None, 0., eligible_auctions=MARKETS,
                                   auction_scenario_policy=paths, auction_economics_policy=cap if probe is not None else None)
            verify_dispatch(result, day, opportunities, asset)
            return result, observed

        baseline, known = replay()
        original_profit = float(baseline["net_eur"].sum())
        if abs(original_profit - stored["net_eur"]) >= .02:
            raise ValueError(f"{day:%Y-%m-%d}: cannot reproduce the current strategy's settled cash")
        rates = directional_rates(recovery, day, timeline, scheduled["price_eur_mwh"].to_numpy(), asset, costs) or (np.nan, np.nan)
        for market in MARKETS:
            tag = market.lower()
            stage = stages[market][day]
            before = baseline[f"{tag}_filled_mwh"].to_numpy()
            bid = baseline[f"{tag}_bid_mw"].to_numpy()
            market_data = realized_inputs(stage, opportunities[market], timeline, auction)
            results = {"date": day.date().isoformat(), "market": market, "delivery_utc": timeline,
                       "clearing_price_eur_mwh": baseline[f"{tag}_price_eur_mwh"].to_numpy(), "current_fill_mwh": before}
            if market in known:
                features.append(gate_features(market, day, stage, timeline, known[market], baseline, asset, rates, auction))
            for probe in PROBES:
                traded, observed = replay(market, probe, market_data)
                if market in known:
                    np.testing.assert_allclose(known[market], observed[market], atol=1e-8, rtol=0)
                if market == Market.IDA3:
                    np.testing.assert_allclose(baseline["ida2_filled_mwh"], traded["ida2_filled_mwh"], atol=1e-8, rtol=0)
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
              "markets": list(MARKETS), "probes": list(PROBES)}
    gate_data = (pd.concat(features, ignore_index=True) if features
                 else pd.DataFrame(columns=["date", "market", "delivery_utc", "gate_utc"]))
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "gate_inputs.csv", gate_data.to_csv(index=False).encode())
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
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
