"""Review protected alternative orders when the first intraday auction has sparse bids."""

from dataclasses import replace

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_bid_review import KEEP, proposal_features, review_action
from .auction_lsmc import recovery_index
from .auction_stack import AuctionBidReview, auction_order
from .ida1_fill_guard import charge_risks, guarded_action, resize_portfolios
from .market import Market
from .overnight_target_study import TOLERANCE_MWH

IDA1_ACTIONS = (KEEP, "ida1_narrow_paths", "ida1_lower_repair_cost", "ida1_narrow_and_lower")


def ida1_candidates(study, day, timeline, position, battery, proposed, limits):
    market = Market.IDA1
    rows, estimates, (volume, premium, paths) = study.stages[market][day]
    eligible = timeline.get_indexer(rows.index)
    anchor = rows["da_price"].to_numpy()
    gate = rows["gate"].iat[0]
    base = AuctionBidReview(market, gate, timeline, eligible, position, anchor, {}, estimates, volume, premium,
                            paths, battery, proposed, limits)
    context = {"original_bid_mwh": float(np.abs(proposed).sum() / 4.), "forecast_price_level": float(np.median(anchor)),
               "forecast_spread": float(np.quantile(anchor, .9) - np.quantile(anchor, .1)),
               "ida1_mean_spread": float(np.mean(estimates[:, 4] - anchor)),
               "ida1_mean_width": float(np.mean(estimates[:, 6] - estimates[:, 2])),
               "closing_target": battery.target_soc_mwh / battery.usable_mwh,
               "opening_charge": battery.initial_soc_mwh / battery.usable_mwh,
               "deficit_premium": float(premium[0]), "surplus_premium": float(premium[1])}
    center = estimates[:, 4]
    narrower = center + .5 * (paths - center)

    def repair_cost(_market, economics, risk):
        return replace(economics, deficit_eur_per_soc_mwh=.7 * economics.deficit_eur_per_soc_mwh,
                       surplus_eur_per_soc_mwh=.7 * economics.surplus_eur_per_soc_mwh), risk

    alternatives = {KEEP: (proposed, limits)}
    for action, prices, policy in zip(IDA1_ACTIONS[1:], (narrower, paths, narrower),
                                      (None, repair_cost, repair_cost), strict=True):
        alternatives[action] = auction_order((rows, estimates, (volume, premium, prices)), timeline, position, battery,
                                             study.costs, study.auction, study.solver, study.settings["risk_weight"],
                                             TOLERANCE_MWH, recovery_start=recovery_index(timeline), market=market,
                                             economics_policy=policy)
    records = []
    for action, (offered, quote) in alternatives.items():
        candidate = replace(base, proposed_mw=offered, limit_eur_mwh=quote)
        bid, side, net, hour, soc, marginal, clears, accepts, depth = proposal_features(candidate, study.auction)
        price_edge = (clears * side[:, None] * (marginal - anchor[:, None])).mean(axis=1)
        records.append({"action": action, **context, "removed_mwh": float(np.abs(offered - proposed).sum() / 4.),
                        "buy_mwh": float(-bid.clip(max=0.).sum() / 4.), "sell_mwh": float(bid.clip(min=0.).sum() / 4.),
                        "offset_mwh": float(np.abs(bid[side * net < 0.]).sum() / 4.),
                        "late_bid_mwh": float(np.abs(bid[hour >= 20]).sum() / 4.),
                        "fill_mwh": float((np.abs(bid) / 4.) @ accepts),
                        "expected_price_edge": float((np.abs(bid) / 4.) @ price_edge),
                        "min_soc": float(soc.min() / battery.usable_mwh),
                        "relative_depth": float((np.abs(bid) / np.maximum(depth, 1.)).sum())})
    return alternatives, pd.DataFrame(records), base


def ida1_reviewer(model, observe=None, *, simple=False, guard_mode=None):
    estimators = None if simple or guard_mode else tuple(lgb.Booster(model_str=value) for value in model["boosters"])

    def policy(study, day, battery):
        def review(_market, timeline, position, offered, limits):
            alternatives, features, context = ida1_candidates(study, day, timeline, position, battery, offered, limits)
            if guard_mode == "resize":
                orders, action = resize_portfolios(context, alternatives, model, study.costs, study.auction)
            elif guard_mode == "screen":
                risk = charge_risks(context, alternatives, study.costs, study.auction)
                action = guarded_action(features.join(risk, on="action"), model)
                orders = alternatives[action]
            else:
                action = review_action(features, model, estimators, IDA1_ACTIONS)
                orders = alternatives[action]
            if observe is not None:
                observe(Market.IDA1, action)
            return orders

        return {Market.IDA1: review}

    return policy
