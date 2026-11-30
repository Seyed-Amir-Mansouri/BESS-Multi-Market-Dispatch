"""Backward least-squares Monte Carlo for the remaining auction opportunities."""

from dataclasses import replace

import numpy as np
import pandas as pd

from .auction_scenario_paths import GATES, gate_market_forecast, gate_signals, project_joint_fills
from .auction_stack import auction_order
from .dispatch import solve_dispatch
from .ida1 import AuctionScenarios, auction_quote_limits, dispatch_after_fills, scheduled_dispatch
from .market import MADRID, Market, continuous_gate
from .overnight_target_study import TOLERANCE_MWH, auction_paths
from .reserve_commitment import charge_change
from .settlement import energy_settlement, wear_charges

TRAIN_PATHS = 3
CONDITIONAL_PATHS = 6
POOL_PATHS = 16
LIVE_PATHS = 32
MAX_SHADOW_PRICE = 8.
REGULARIZATION = (.002, .02, .2)


def windows(timeline):
    hour = timeline.tz_convert(MADRID).hour.to_numpy()
    return np.stack([np.logical_and(hour >= first, hour < last) for first, last in zip((0, 7, 12, 18, 21), (7, 12, 18, 21, 24))], axis=1)


def value_basis(position, buckets, battery, signals):
    positions = np.atleast_2d(position)
    capacity = battery.usable_mwh
    imported = np.maximum(-positions, 0.)
    exported = np.maximum(positions, 0.)
    stored = battery.initial_soc_mwh + np.cumsum(imported * battery.charge_efficiency - exported / battery.discharge_efficiency, axis=1)
    volume = positions @ buckets / capacity
    anchors = stored[:, np.flatnonzero(np.any(buckets, axis=1) & ~np.all(buckets == np.roll(buckets, -1, axis=0), axis=1))]
    features = np.column_stack((volume, anchors / capacity, imported.sum(axis=1) / capacity,
                                exported.sum(axis=1) / capacity, (stored[:, -1] - battery.target_soc_mwh) / capacity))
    info = np.clip(np.nan_to_num(np.asarray(signals)) / [100., 100., 25., 40., 10., 20., 20., 25., 4.], -4., 4.)
    return np.column_stack((features, features ** 2, (features[:, :, None] * info[None, None, :]).reshape(len(positions), -1)))


def conditioned_signals(stage, next_prices=None, next_stage=None):
    signals = gate_signals(stage)
    if next_prices is None:
        return np.r_[signals, 0., 0.]
    estimate = np.median(next_prices.prices, axis=0)
    anchor = next_stage[0]["da_price"].to_numpy()
    forecast_volume = np.maximum(next_stage[2][0], 1.)
    depth = np.minimum(1., next_prices.opposing_volume_mw / forecast_volume[None, :, :])
    return np.r_[signals, np.abs(estimate - anchor).mean(), depth.mean()]


def estimate(coefficients, position, buckets, battery, signals):
    if coefficients is None:
        return 0.
    return float((value_basis(position, buckets, battery, signals) @ np.asarray(coefficients))[0])


def shadow_price(coefficients, position, buckets, battery, signals):
    if coefficients is None:
        return np.zeros(len(position))
    increment = np.eye(len(position)) * .025
    higher = value_basis(position + increment, buckets, battery, signals)
    lower = value_basis(position - increment, buckets, battery, signals)
    return np.clip((higher - lower) @ np.asarray(coefficients) / .05, -MAX_SHADOW_PRICE, MAX_SHADOW_PRICE)


def ridge_fit(design, rewards, penalty):
    matrix = np.asarray(design)
    means = np.sqrt(np.mean(matrix ** 2, axis=0))
    scale = np.maximum(means, .015)
    scaled = matrix / scale
    low, high = np.quantile(rewards, [.01, .99])
    target = np.clip(rewards, low, high)
    gram = scaled.T @ scaled + penalty * len(scaled) * np.eye(scaled.shape[1])
    return np.linalg.solve(gram, scaled.T @ target) / scale


def fit_stage(records):
    days = sorted({day for day, _, _ in records})
    if len(days) < 20:
        raise ValueError("Continuation training needs at least twenty days of feasible transitions")
    cutoff = days[int(.75 * len(days))]
    train = [(features, gain) for day, features, gain in records if day < cutoff]
    validation = [(features, gain) for day, features, gain in records if day >= cutoff]
    matrix, rewards = zip(*train, strict=True)
    valid_x, valid_y = zip(*validation, strict=True)
    trials = []
    for penalty in REGULARIZATION:
        coefficients = ridge_fit(matrix, rewards, penalty)
        error = np.asarray(valid_x) @ coefficients - valid_y
        trials.append({"penalty": penalty, "validation_rmse_eur": float(np.sqrt(np.mean(error ** 2)))})
    preferred = min(trials, key=lambda trial: trial["validation_rmse_eur"])
    matrix, rewards = zip(*[(features, gain) for _, features, gain in records], strict=True)
    final = ridge_fit(matrix, rewards, preferred["penalty"])
    return {**preferred, "trials": trials, "days": len(days), "samples": len(records), "validation_start": cutoff,
            "zero_rmse_eur": float(np.sqrt(np.mean(np.square(valid_y)))), "coefficients": final.tolist()}


def open_gate_positions(study, day, schedule, battery):
    positions = {}

    def collect(market, timeline, position, anchor, estimates, volume, paths):
        positions[market] = position.copy()
        return auction_paths(market, timeline, position, anchor, estimates, volume, paths)

    result = study.replay(day, schedule, battery, auction_scenario_policy=collect)
    if abs(float(result["net_eur"].sum()) - study.control.at[day, "net_eur"]) >= .02:
        raise ValueError(f"{day:%Y-%m-%d}: continuation states differ from the saved base replay")
    positions[Market.DAY_AHEAD] = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    return positions


def recovery_index(timeline):
    return timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))


def settled_position_value(position, study, battery, recovery, anchor, premiums):
    hours = np.full(len(position), .25)
    delivery = dispatch_after_fills(position, hours, battery, study.solver, recovery)
    cash = energy_settlement(delivery.imported_mwh, delivery.exported_mwh, position, anchor - premiums[1],
                             anchor + premiums[0], study.costs, study.auction.final_import_fee_eur_mwh)
    cost = cash["final_import_fee_eur"] + cash["grid_charge_eur"] + cash["energy_tax_eur"]
    cost += wear_charges(delivery.exported_mwh, hours, study.costs)
    return float(np.sum(cash["imbalance_eur"] - cost))


def robust_portfolio(position, offer, battery, recovery):
    for signed_fill in (np.maximum(offer, 0.) / 4., np.minimum(offer, 0.) / 4.):
        net = position + signed_fill
        soc = battery.initial_soc_mwh + np.cumsum(charge_change(net, battery))
        if (soc.min() < -1e-7 or soc.max() > battery.usable_mwh + 1e-7
                or net.min() < -battery.import_mw / 4 - 1e-7 or net.max() > battery.export_mw / 4 + 1e-7
                or abs(soc[-1] - battery.target_soc_mwh) > TOLERANCE_MWH + 1e-7):
            return False
        if recovery:
            duration = (len(position) - recovery) / 4.
            error = soc[recovery - 1] - battery.target_soc_mwh
            if not -duration * battery.import_mw * battery.charge_efficiency - 1e-7 <= error <= duration * battery.export_mw / battery.discharge_efficiency + 1e-7:
                return False
    return True


def training_positions(market, stage, paths, timeline, position, battery, study, recovery, generator):
    if market == Market.DAY_AHEAD:
        anchor = stage[1][:, 1]
        hours = np.full(len(position), .25)
        costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
        alternatives = []
        for _ in range(3):
            perturbation = windows(timeline) @ generator.normal(0., 7., 5) + generator.normal(0., 2., len(position))
            plan = solve_dispatch(anchor, hours, battery, costs, study.solver, continuation_eur_per_mwh=perturbation)
            alternatives.append(np.broadcast_to(plan.exported_mwh - plan.imported_mwh, (TRAIN_PATHS, len(position))))
        return alternatives
    rows, quantiles, (depth, _, _) = stage
    eligible = timeline.get_indexer(rows.index)
    buy, sell = auction_quote_limits(quantiles, study.auction)
    limit = np.full(len(timeline), np.nan)
    volume = np.minimum(4., np.floor(depth * study.auction.opposing_volume_share * 10 + 1e-7) / 10)
    training = []
    for direction in ((-1,), (1,), (-1, 1)):
        offer = np.zeros(len(position))
        for side in direction:
            cap = volume[:, 0 if side < 0 else 1]
            quote = buy if side < 0 else sell
            acceptance = (side * (paths.prices[TRAIN_PATHS:] - quote) >= 0.).mean(axis=0)
            available = np.flatnonzero((cap >= .1) & (acceptance > 0.) & (offer[eligible] == 0.))
            if not len(available):
                continue
            for index in generator.choice(available, min(3, len(available)), replace=False):
                for factor in (1., .5, .25):
                    offer[eligible[index]] = side * np.floor(cap[index] * factor * 10 + 1e-7) / 10
                    if robust_portfolio(position, offer, battery, recovery):
                        limit[eligible[index]] = quote[index]
                        break
                else:
                    offer[eligible[index]] = 0.
        draws = AuctionScenarios(paths.prices[:TRAIN_PATHS], paths.opposing_volume_mw[:TRAIN_PATHS])
        fills, _ = project_joint_fills(market, eligible, offer, limit, draws, study.costs, study.auction)
        training.append(position + fills)
    return training


def day_stages(horizons, market, day):
    return {future: by_day[day] for future, by_day in horizons[market].items()}


def draw_paths(history, stages, market, count, seed_offset=0):
    stage = stages[market]
    timestamp = stage[0]["gate"].iat[0]
    if stage[2] is None or (history.available_at < timestamp).sum() < 10:
        return None
    forecasts = {key: gate_market_forecast(forecast) for key, forecast in stages.items() if forecast[2] is not None}
    return history.draw(timestamp, gate_signals(stage), forecasts, count=count, seed=timestamp.value + seed_offset)


def inner_indices(root, scenario):
    """Update next-gate beliefs from the current simulated report, using independent draws."""
    levels = np.array_split(root.prices, 3, axis=1)
    price_shape = np.column_stack([piece.mean(axis=1) for piece in levels])
    depth = np.log1p(root.opposing_volume_mw.mean(axis=1))
    context = np.column_stack((price_shape, depth * 4.))
    others = context[TRAIN_PATHS:]
    distance = np.square(others - context[scenario]).sum(axis=1)
    return TRAIN_PATHS + np.argsort(distance, kind="stable")[:CONDITIONAL_PATHS]


def next_information(market, later, scenario, paths, stages):
    root = stages[market][0]
    rows, estimates, (volume, premiums, _) = stages[later]
    mask = rows.columns.isin(["da_price", "ida1_known_spread", "ida2_known_spread"])
    rows = rows.loc[:, mask].copy()
    observed_root_price = pd.Series(paths[market].prices[scenario], index=root.index)
    if market == Market.DAY_AHEAD:
        rows["da_price"] = observed_root_price.reindex(rows.index)
    else:
        rows[f"{market.lower()}_known_spread"] = (observed_root_price - root["da_price"]).reindex(rows.index)
    inner = inner_indices(paths[market], scenario)
    forecast = AuctionScenarios(paths[later].prices[inner], paths[later].opposing_volume_mw[inner])
    conditioned = rows, estimates, (volume, premiums, forecast)
    return conditioned, inner


def next_payoff(study, later, timeline, position, battery, stage, realized, anchor, buckets, recovery,
                signals, future_coefficients):
    margin = shadow_price(future_coefficients, position, buckets, battery, signals)

    def econ(_market, economics, risk):
        return replace(economics, continuation_eur_per_mwh=margin), risk

    offered, limits = auction_order(stage, timeline, position, battery, study.costs, study.auction, study.solver,
                                    study.settings["risk_weight"], TOLERANCE_MWH, market=later, recovery_start=recovery,
                                    economics_policy=econ if future_coefficients is not None else None)
    eligible = timeline.get_indexer(stage[0].index)
    fill, trade = project_joint_fills(later, eligible, offered, limits, realized, study.costs, study.auction)
    net = position + fill[0]
    premiums = stage[2][1]
    later_cost = settled_position_value(net, study, battery, recovery, anchor, premiums)
    current_cost = settled_position_value(position, study, battery, recovery, anchor, premiums)
    return float(trade[0]) + later_cost - current_cost + estimate(future_coefficients, net, buckets, battery, signals)


def training_pairs(study, market, later, day, timeline, battery, position, stages, paths, models):
    buckets = windows(timeline)
    recovery = recovery_index(timeline)
    root_signals = conditioned_signals(stages[market], paths[later], stages[later])
    stage = GATES.index(later)
    beyond = GATES[stage + 1] if stage + 1 < len(GATES) else None
    future_coefficients = models[later]["coefficients"] if later in models and beyond in paths else None
    generator = np.random.default_rng(int(day.strftime("%Y%m%d")) + stage)
    explored = training_positions(market, stages[market], paths[market], timeline, position, battery, study, recovery, generator)
    base_features = value_basis(position, buckets, battery, root_signals)[0]
    result = []
    for i in range(TRAIN_PATHS):
        changes = {trial[i].tobytes(): trial[i] for trial in explored if not np.allclose(trial[i], position, atol=1e-8, rtol=0)}
        if not changes:
            continue
        future, subset = next_information(market, later, i, paths, stages)
        future_signals = conditioned_signals(future)
        if future_coefficients is not None:
            projected = AuctionScenarios(paths[beyond].prices[subset], paths[beyond].opposing_volume_mw[subset])
            future_signals = conditioned_signals(future, projected, stages[beyond])
        realized = AuctionScenarios(paths[later].prices[i:i + 1], paths[later].opposing_volume_mw[i:i + 1])
        anchor = paths[market].prices[i] if market == Market.DAY_AHEAD else stages[market][0]["da_price"].reindex(timeline).to_numpy()

        def score(net):
            return next_payoff(study, later, timeline, net, battery, future, realized, anchor, buckets, recovery,
                               future_signals, future_coefficients)

        original = score(position)
        for net in changes.values():
            features = value_basis(net, buckets, battery, root_signals)[0] - base_features
            result.append((day.date().isoformat(), features, score(net) - original))
    return result


def fit_backward(study, histories, horizons, days, stride):
    snapshots = {}
    for day in days[::stride]:
        schedule, battery = study.plan(day)
        timeline = pd.DatetimeIndex(schedule["delivery_utc"])
        snapshots[day] = timeline, battery, open_gate_positions(study, day, schedule, battery)
    print(f"Prepared opening positions at the auction gates on {len(snapshots)} days", flush=True)
    models = {}
    for market, later in reversed(list(zip(GATES[:-1], GATES[1:], strict=True))):
        records = []
        for k, (day, (timeline, battery, positions)) in enumerate(snapshots.items(), 1):
            if market not in positions:
                continue
            stages = day_stages(horizons, market, day)
            paths = draw_paths(histories[market], stages, market, TRAIN_PATHS + POOL_PATHS, seed_offset=189)
            if paths is None or later not in paths:
                continue
            records.extend(training_pairs(study, market, later, day, timeline, battery, positions[market], stages, paths, models))
            if k % 10 == 0:
                print(f"{market}: simulated {len(records)} transitions by {day:%Y-%m-%d}", flush=True)
        models[market] = fit_stage(records)
        print(f"{market}: fitted {len(records)} transitions on {models[market]['days']} days", flush=True)
    return models


def gate_margin(market, position, timeline, battery, stages, paths, models, scale):
    if market not in models:
        return None
    following = GATES[GATES.index(market) + 1]
    if following not in paths:
        return None
    signals = conditioned_signals(stages[market], paths[following], stages[following])
    return scale * shadow_price(models[market]["coefficients"], position, windows(timeline), battery, signals)


def intraday_policies(study, day, battery, histories, horizons, models, scale):
    margins, seen = {}, set()

    def paths(market, timeline, position, anchor, estimates, depth, issued):
        stages = day_stages(horizons, market, day)
        sampled = draw_paths(histories[market], stages, market, LIVE_PATHS)
        if sampled is None:
            return auction_paths(market, timeline, position, anchor, estimates, depth, issued)
        margins[market] = gate_margin(market, position, timeline, battery, stages, sampled, models, scale)
        seen.add(market)
        return sampled[market]

    def economics(market, current, risk):
        if margins.get(market) is None:
            return current, risk
        return replace(current, continuation_eur_per_mwh=margins[market]), risk

    return {"auction_scenario_policy": paths, "auction_economics_policy": economics}, seen


def revise_day_ahead(study, day, schedule, battery, history, horizons, models, scale):
    market = Market.DAY_AHEAD
    stages = day_stages(horizons, market, day)
    sampled = draw_paths(history, stages, market, LIVE_PATHS)
    if sampled is None or scale == 0.:
        return schedule, False
    timeline = pd.DatetimeIndex(schedule["delivery_utc"])
    original = schedule["exported_mwh"].to_numpy() - schedule["imported_mwh"].to_numpy()
    margin = gate_margin(market, original, timeline, battery, stages, sampled, models, scale)
    if margin is None:
        return schedule, False
    da_costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    hours = np.full(len(original), .25)
    prices = schedule["q50"].to_numpy()
    planned = solve_dispatch(prices, hours, battery, da_costs, study.solver, continuation_eur_per_mwh=margin)
    reference = scheduled_dispatch(original, hours, battery, study.solver)
    forecasts = sampled[market].prices
    delta = (planned.settle(forecasts, da_costs, hours=hours) - reference.settle(forecasts, da_costs, hours=hours)).sum(axis=1)
    expected_loss = (reference.settle(prices, da_costs, hours=hours) - planned.settle(prices, da_costs, hours=hours)).sum()
    if expected_loss > 10. + 1e-7 or np.sort(delta)[:3].mean() < -35. or not np.any(np.abs(original - (planned.exported_mwh - planned.imported_mwh)) > 1e-7):
        return schedule, False
    return schedule.assign(imported_mwh=planned.imported_mwh, exported_mwh=planned.exported_mwh), True
