"""Select a feasible revision to an auction's proposed bid portfolio."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, shrink_bids
from .forecast import QUANTILES
from .ida1 import price_fill_fraction
from .market import MADRID
from .reserve_commitment import charge_change

KEEP = "keep"
ACTIONS = (KEEP, "halve", "skip", "cut_buys", "cut_sells", "cut_late", "cut_low_acceptance",
           "cut_reversals", "cut_terminal_risk")
CALIBRATION_LAG_DAYS = 4


def proposal_features(context, assumptions):
    periods = context.eligible
    offered = context.proposed_mw[periods]
    side = np.sign(offered)
    position = context.committed_mwh[periods]
    hour = context.timeline[periods].tz_convert(MADRID).hour.to_numpy()
    soc = context.battery.initial_soc_mwh + np.cumsum(charge_change(context.committed_mwh, context.battery))
    # A dense grid of the calibrated marginal quantiles supplies a confidence
    # measure even when the sizing model runs the median price alone.
    probabilities = (np.arange(40) + .5) / 40
    marginal = np.array([np.interp(probabilities, QUANTILES, row) for row in context.price_quantiles])
    limits = np.where(side != 0., context.limit_eur_mwh[periods], 0.)
    clears = price_fill_fraction(side[:, None] * (marginal - limits[:, None]), assumptions.marginal_fill)
    accepts = np.where(side != 0., clears.mean(axis=1), 0.)
    depth = np.where(side < 0, context.opposing_volume_mw[:, 0], context.opposing_volume_mw[:, 1])
    return offered, side, position, hour, soc, marginal, clears, accepts, depth


def bid_candidates(context, assumptions):
    offered, side, position, hour, soc, marginal, clears, accepts, depth = proposal_features(context, assumptions)
    periods = context.eligible
    battery = context.battery
    spread = context.price_quantiles[:, 4] - context.da_prices
    forecast_width = context.price_quantiles[:, 6] - context.price_quantiles[:, 2]
    expected_cash = (clears * side[:, None] * (marginal - context.da_prices[:, None])).mean(axis=1)
    expected_fills = accepts * offered * .25
    inventory_error = (battery.initial_soc_mwh + charge_change(context.committed_mwh +
                       np.bincount(periods, weights=expected_fills, minlength=len(context.timeline)), battery).sum()
                       - battery.target_soc_mwh)
    selected_side = np.sign(inventory_error)
    selectors = (np.zeros(len(offered), bool), np.ones(len(offered), bool), np.ones(len(offered), bool),
                 side < 0, side > 0, hour >= 20, accepts < .65, side * position < 0,
                 side == -selected_side if abs(inventory_error) >= .25 else np.zeros(len(offered), bool))
    common = {"opening_soc": battery.initial_soc_mwh / battery.usable_mwh,
              "closing_target": battery.target_soc_mwh / battery.usable_mwh,
              "min_soc": float(soc.min() / battery.usable_mwh), "max_soc": float(soc.max() / battery.usable_mwh),
              "expected_terminal_error_mwh": float(inventory_error), "days_week": context.gate.day_of_week,
              "da_spread": float(np.quantile(context.da_prices, .9) - np.quantile(context.da_prices, .1)),
              "forecast_spread": float(np.mean(spread)), "forecast_width": float(np.mean(forecast_width)),
              "deficit_premium": float(context.recovery_premiums[0]), "surplus_premium": float(context.recovery_premiums[1])}
    for earlier in AUCTIONS[:-1]:
        values = context.earlier_spreads.get(earlier, np.empty(0))
        common[f"{earlier.lower()}_published_spread"] = float(np.nanmean(values)) if np.isfinite(values).any() else np.nan
    proposals, features = {}, []
    for name, mask in zip(ACTIONS, selectors, strict=True):
        weights = np.ones(len(context.timeline))
        weights[periods[mask]] = 0. if name == "skip" else .5
        order, _ = shrink_bids(context.proposed_mw, context.limit_eur_mwh, weights)
        cut = np.abs(offered - order[periods]) * .25
        kept = order[periods] * .25
        proposals[name] = weights
        features.append({"action": name, **common,
                         "retained_buy_mwh": float(-kept.clip(max=0).sum()), "retained_sell_mwh": float(kept.clip(min=0).sum()),
                         "removed_mwh": float(cut.sum()), "removed_filled_mwh": float(cut @ accepts),
                         "removed_expected_edge_eur": float(cut @ expected_cash),
                         "removed_late_mwh": float(cut[hour >= 20].sum()),
                         "removed_offset_mwh": float(cut[side * position < 0].sum()),
                         "removed_uncertainty_eur": float(cut @ forecast_width),
                         "removed_relative_depth": float(cut @ (np.abs(offered) / np.maximum(depth, .1)))})
    return proposals, pd.DataFrame(features)


def design(rows, actions=ACTIONS):
    values = rows.drop(columns=["action", "date", "market", "gain_eur"], errors="ignore").copy()
    for action in actions:
        values[f"action_{action}"] = rows["action"].eq(action).astype(float)
    return values


def fit_estimators(rows, leaves, actions=ACTIONS):
    matrix = design(rows, actions)
    outcomes = rows["gain_eur"].to_numpy()
    lower, upper = np.quantile(outcomes, [.02, .98])
    weights = 1. / rows.groupby("date")["date"].transform("size")
    parameters = {"learning_rate": .045, "num_leaves": leaves, "max_depth": 5,
                  "min_data_in_leaf": 25, "lambda_l2": 4., "seed": 1931,
                  "num_threads": 1, "verbosity": -1, "deterministic": True, "force_col_wise": True}
    mean = lgb.train({**parameters, "objective": "regression"},
                     lgb.Dataset(matrix, label=outcomes.clip(lower, upper), weight=weights), num_boost_round=110)
    downside = lgb.train({**parameters, "objective": "quantile", "alpha": .2},
                         lgb.Dataset(matrix, label=outcomes, weight=weights), num_boost_round=110)
    return mean, downside


def estimate(rows, estimators, downside_weight, actions=ACTIONS):
    mean, downside = estimators
    matrix = design(rows, actions)
    value = mean.predict(matrix, num_threads=1) + downside_weight * np.minimum(downside.predict(matrix, num_threads=1), 0.)
    return np.where(rows["action"].eq(KEEP) | rows["removed_mwh"].le(1e-8), 0., value)


def chosen_indices(rows, values, hurdle):
    ranked = rows.assign(selection_score=np.where(values > hurdle, values, -np.inf))
    ranked.loc[rows["action"].eq(KEEP), "selection_score"] = 0.
    return ranked.groupby("date", sort=False)["selection_score"].idxmax()


def calibrate_market(rows, actions=ACTIONS):
    dates = sorted(rows["date"].unique())
    first_validation = dates[int(.7 * len(dates))]
    cutoff = (pd.Timestamp(first_validation) - pd.Timedelta(days=CALIBRATION_LAG_DAYS)).strftime("%Y-%m-%d")
    train = rows.loc[rows["date"].le(cutoff)]
    valid = rows.loc[rows["date"].ge(first_validation)]
    if not len(train) or not len(valid):
        raise ValueError("Bid review needs distinct training and calibration dates")
    mean_by_action = train.groupby("action")["gain_eur"].mean()
    fixed_score = np.where(valid["removed_mwh"].le(1e-8), 0., valid["action"].map(mean_by_action))
    fixed_gain = float(valid.loc[chosen_indices(valid, fixed_score, 0.), "gain_eur"].sum())
    scored = []
    for leaves in (7, 15):
        models = fit_estimators(train, leaves, actions)
        for downside_weight in (0., .25, .5):
            values = estimate(valid, models, downside_weight, actions)
            for hurdle in (0., .5, 2., 5.):
                picked = valid.loc[chosen_indices(valid, values, hurdle), "gain_eur"]
                scored.append({"gain_eur": float(picked.sum()), "leaves": leaves, "downside_weight": downside_weight,
                               "hurdle_eur": hurdle, "negative_days": int(picked.lt(-.01).sum())})
    best = max(scored, key=lambda result: (result["gain_eur"], -result["negative_days"], result["hurdle_eur"]))
    models = fit_estimators(rows, best["leaves"], actions)
    return {**best, "simple_gain_eur": fixed_gain, "simple_values": rows.groupby("action")["gain_eur"].mean().to_dict(),
            "training_days": len(dates), "first_validation": first_validation, "training_cutoff": cutoff,
            "validated_choices": scored, "boosters": [model.model_to_string() for model in models]}


def review_action(features, model, estimators, actions=ACTIONS):
    if estimators is None:
        values = np.where(features["removed_mwh"].le(1e-8), 0., features["action"].map(model["simple_values"]))
        hurdle = 0.
    else:
        values = estimate(features, estimators, model["downside_weight"], actions)
        hurdle = model["hurdle_eur"]
    selected = int(np.argmax(values))
    return features["action"].iat[selected] if values[selected] > hurdle else KEEP


def review_policy(config, assumptions, *, simple=False, observe=None):
    models = {market: tuple(lgb.Booster(model_str=model) for model in item["boosters"])
              for market, item in config.items()} if not simple else {}

    def review(context):
        options, features = bid_candidates(context, assumptions)
        item = config.get(context.market)
        if item is None:
            return options[KEEP]
        action = review_action(features, item, models.get(context.market))
        if observe is not None:
            observe(context.market, action)
        return options[action]

    return review
