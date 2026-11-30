"""Screen IDA2 portfolios against joint IDA2 and IDA3 outcomes before bidding."""

from dataclasses import replace

import numpy as np
import pandas as pd

from bess_optimizer.auction_lsmc import TRAIN_PATHS, POOL_PATHS, draw_paths, next_information, next_payoff, recovery_index, settled_position_value
from bess_optimizer.auction_scenario_paths import collect_history, project_joint_fills
from bess_optimizer.auction_stack import auction_order, make_auction_stages, prepare_auction_forecast
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import AuctionScenarios
from bess_optimizer.market import Market
from bess_optimizer.overnight_target_study import TOLERANCE_MWH, auction_paths


RECOURSE_RULES = ("joint_recourse",)


def recourse_inputs(study):
    root, later = Market.IDA2, Market.IDA3
    settings = {**study.settings,
                "test_start": (study.dates[0] - pd.Timedelta(days=70)).strftime("%Y-%m-%d"),
                "test_end": study.dates[-1].strftime("%Y-%m-%d")}
    prepared = {}
    audits = {}
    for market in (root, later):
        forecasts = prepare_auction_forecast(*study.market_inputs, market, study.imbalance, settings, as_of=root)
        prepared[market] = make_auction_stages(forecasts, 1)
        audits[market.value] = forecasts[-1]["published_history"]
    dates, history = collect_history(root, prepared)
    return history, prepared[later], {**audits, "scenario_reference_days": len(dates)}


def candidate_orders(study, timeline, position, battery, original, root_stage):
    rows, estimates, (depth, premium, prices) = root_stage
    median = estimates[:, 4]
    recovery = recovery_index(timeline)
    result = {"current": original, "skip": (np.zeros(len(timeline)), np.full(len(timeline), np.nan))}
    for name, scale, reserve in (("fill_risk", .25, 1.), ("lower_repair_expectation", .25, .6), ("protect_charge", 0., 1.4)):
        scenarios = median + scale * (prices - median) if scale else median[None, :]

        def revalue(market, economics, risk):
            return replace(economics, deficit_eur_per_soc_mwh=reserve * economics.deficit_eur_per_soc_mwh,
                           surplus_eur_per_soc_mwh=reserve * economics.surplus_eur_per_soc_mwh), risk

        stage = rows, estimates, (depth, premium, scenarios)
        result[name] = auction_order(stage, timeline, position, battery, study.costs, study.auction, study.solver,
                                     study.settings["risk_weight"], TOLERANCE_MWH, market=Market.IDA2,
                                     recovery_start=recovery, economics_policy=revalue)
    return result


def simulated_rewards(study, timeline, position, battery, stages, history, orders):
    root, later = Market.IDA2, Market.IDA3
    root_rows = stages[root][0]
    gate = root_rows["gate"].iat[0]
    known = history.available_at < gate
    if known.sum() < 12:
        return None, None
    use = known & (history.available_at >= gate - pd.Timedelta(days=70))
    if use.sum() < 12:
        return None, None
    history = replace(history, available_at=history.available_at[use], signals=history.signals[use],
                      ranks={key: values[use] for key, values in history.ranks.items()},
                      opposing_volume_ratios={key: values[use] for key, values in history.opposing_volume_ratios.items()})
    locations = timeline.get_indexer(root_rows.index)
    anchor = root_rows["da_price"].reindex(timeline).to_numpy()
    recovery = recovery_index(timeline)
    rewards = {key: [] for key in orders}
    for seed in (337, 523):
        draws = draw_paths(history, stages, root, TRAIN_PATHS + POOL_PATHS, seed_offset=seed)
        fills = {name: project_joint_fills(root, locations, *portfolio, draws[root], study.costs, study.auction)
                 for name, portfolio in orders.items()}
        for scenario in range(TRAIN_PATHS):
            projected, _ = next_information(root, later, scenario, draws, stages)
            later_rows, _, (depth, premiums, path) = projected
            estimates = np.quantile(path.prices, QUANTILES, axis=0).T
            stage = later_rows, estimates, (depth, premiums, path)
            realized = AuctionScenarios(draws[later].prices[scenario:scenario + 1], draws[later].opposing_volume_mw[scenario:scenario + 1])
            cached = {}
            for name, (mwh, cash) in fills.items():
                key = mwh[scenario].tobytes()
                if key not in cached:
                    net = position + mwh[scenario]
                    settle = settled_position_value(net, study, battery, recovery, anchor, premiums)
                    after = next_payoff(study, later, timeline, net, battery, stage, realized, anchor, None, recovery, None, None)
                    cached[key] = settle + after
                rewards[name].append(float(cash[scenario]) + cached[key])
    return rewards, history.available_at.max().isoformat()


def recourse_hooks(study, day, battery, inputs, audit):
    history, next_auction, _ = inputs
    root_stage = study.stages[Market.IDA2][day]
    future = next_auction[day]

    def select(market, timeline, position, offered, limits):
        if future[2] is None:
            return offered, limits
        gate = root_stage[0]["gate"].iat[0]
        if not future[0]["gate"].eq(gate).all() or "ida2_known_spread" in future[0]:
            raise ValueError("The simulation must start with the information available at IDA2")
        portfolios = candidate_orders(study, timeline, position, battery, (offered, limits), root_stage)
        rewards, issue = simulated_rewards(study, timeline, position, battery, {Market.IDA2: root_stage, Market.IDA3: future},
                                           history, portfolios)
        if rewards is None:
            return offered, limits
        gains = {key: np.asarray(cash) - rewards["current"] for key, cash in rewards.items()}
        value = {key: float(.8 * gain.mean() + .2 * np.sort(gain)[:2].mean()) for key, gain in gains.items()}
        selected = max(value, key=value.get)
        if value[selected] < 1.5:
            selected = "current"
        audit.update(action=selected, latest_price_issue_utc=issue, estimated_gain_eur=value[selected])
        return portfolios[selected]

    return {"auction_scenario_policy": auction_paths, "auction_order_policies": {Market.IDA2: select}}
