"""Learn which individual IDA2 bids to trim from their after-cost replay effects."""

import argparse
from dataclasses import replace
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_bid_review import proposal_features
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS, shrink_bids
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan


TRIM_RULES = ("trim_expected_gain", "trim_downside_guard")
LABEL_FIELDS = ("date", "last_auction_issue_utc", "gain_eur")


def bid_reductions(context, assumptions):
    offered, side, position, hour, soc, draws, accepted, probability, depth = proposal_features(context, assumptions)
    selected = np.flatnonzero(offered)
    scenarios = accepted * side[:, None] * (draws - context.da_prices[:, None])
    expected_spread = scenarios.mean(axis=1)
    battery = context.battery
    before_terminal = soc[-1] - battery.target_soc_mwh
    global_cash = (np.abs(offered) * expected_spread).sum() / 4.
    portfolios, rows = [], []
    for retain in (0., .5):
        for local in selected:
            i = context.eligible[local]
            weight = np.ones(len(context.timeline))
            weight[i] = retain
            proposed, limits = shrink_bids(context.proposed_mw, context.limit_eur_mwh, weight)
            removed = (offered[local] - proposed[i]) / 4.
            if abs(removed) <= 1e-8:
                continue
            quote_exposure = offered[local] * probability[local] / 4.
            change = charge_change(np.array([position[local] + quote_exposure]), battery)[0]
            change -= charge_change(np.array([position[local] + quote_exposure - removed * probability[local]]), battery)[0]
            rows.append({"retain": retain, "direction": side[local], "hour": hour[local], "current_mw": abs(offered[local]),
                         "removed_mwh": abs(removed), "acceptance": probability[local], "expected_spread": expected_spread[local],
                         "forecast_portfolio_edge": global_cash, "book_depth_mw": depth[local],
                         "price_width": context.price_quantiles[local, 6] - context.price_quantiles[local, 2],
                         "current_position_mwh": position[local], "projected_soc_fraction": soc[i] / battery.usable_mwh,
                         "forecast_end_error": before_terminal, "expected_soc_removed_mwh": change,
                         "deficit_risk": float(context.recovery_premiums[0]), "surplus_risk": float(context.recovery_premiums[1]),
                         "weekday": context.gate.day_of_week, "opening_soc_fraction": battery.initial_soc_mwh / battery.usable_mwh,
                         "last_day_ahead_price": context.da_prices[-4:].mean()})
            portfolios.append((weight, (proposed, limits)))
    return pd.DataFrame(rows), portfolios


def collect(args):
    if not args.start <= args.end <= DESIGN_END:
        raise ValueError("Collect examples only from the development period and its warm-up")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    reference = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    all_records = []
    for day in study.dates:
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        saved = {}

        def remember(context):
            if context.market == Market.IDA2:
                saved["context"] = context
            return np.ones(len(context.timeline))

        current = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_bid_reviewer=remember)
        label = day.strftime("%Y-%m-%d")
        money = float(current.net_eur.sum())
        if abs(money - reference.at[label, "net_eur"]) > .02:
            raise ValueError(f"{label}: different settlement for the original bids")
        releases = [study.stages[market][day][0]["ida_published_at"] for market in AUCTIONS]
        if "context" not in saved or any(release.isna().any() for release in releases):
            continue
        issue = max(release.max() for release in releases)
        context = saved["context"]
        rows, portfolios = bid_reductions(context, study.auction)
        cache = {}
        opportunities = market_opportunities(study, day, schedule, battery)
        expected = counterfactual(study, day, schedule, context, current, (context.proposed_mw, context.limit_eur_mwh), opportunities, cache)
        if abs(expected - money) > .02:
            raise ValueError(f"{label}: removing no bids must reproduce the original settlement")
        gains = [counterfactual(study, day, schedule, context, current, orders, opportunities, cache) - money
                 for _, orders in portfolios]
        all_records.append(rows.assign(date=label, last_auction_issue_utc=issue, gain_eur=gains))
        if (day - study.dates[0]).days % 7 == 0:
            print(f"Traced actual effects of proposed IDA2 bids through {label}", flush=True)
    data = pd.concat(all_records, ignore_index=True)
    atomic_write(args.output / "trim_examples.csv", data.to_csv(index=False).encode())
    write_json(args.output / "trim_collection.json", {**study.contract, "dates": [args.start, args.end],
               "training_days": int(data.date.nunique()), "examples": len(data), "source_sha256": fingerprint(args.control_replay / "daily.csv")})


def trim_models(study, paths):
    examples = pd.concat([pd.read_csv(path, parse_dates=["date"]) for path in paths], ignore_index=True)
    issued = pd.to_datetime(examples["last_auction_issue_utc"], utc=True, format="mixed")
    features = [name for name in examples if name not in LABEL_FIELDS]
    fitted, audit = {}, []
    for first in study.dates.to_period("M").start_time.unique():
        gate = pd.Timestamp(Market.IDA2.auction_gate(first.date()))
        known = examples.loc[issued.lt(gate) & examples.date.le(first - pd.Timedelta(days=5))]
        if known.date.nunique() < 25:
            continue
        risk = known.gain_eur.to_numpy()
        weight = np.exp(-(first - known.date).dt.days.to_numpy() / 75.)
        models = []
        for objective in ("regression", "quantile"):
            train = lgb.Dataset(known[features], label=np.clip(risk, -120., 120.), weight=weight)
            model = lgb.train({"objective": objective, "alpha": .25, "num_leaves": 6, "learning_rate": .05,
                               "min_data_in_leaf": 22, "lambda_l2": 14., "verbosity": -1, "num_threads": 2,
                               "seed": 2026, "deterministic": True, "force_col_wise": True}, train, num_boost_round=65)
            models.append(model)
        fitted[first.to_period("M")] = models
        audit.append({"month": first.strftime("%Y-%m"), "training_days": int(known.date.nunique()),
                      "gate_utc": gate.isoformat(), "latest_issue_utc": issued.loc[known.index].max().isoformat(),
                      "latest_date": known.date.max().strftime("%Y-%m-%d")})
    return fitted, features, audit


def trim_hooks(policy, study, day, trained, audit):
    models, features, _ = trained
    pair = models.get(day.to_period("M"))

    def review(context):
        keep = np.ones(len(context.timeline))
        if context.market != Market.IDA2 or pair is None:
            return keep
        proposals, weights = bid_reductions(context, study.auction)
        if not len(proposals):
            return keep
        average, low = [model.predict(proposals[features], num_threads=2) for model in pair]
        score = average if policy == "trim_expected_gain" else average - .35 * np.maximum(0., -low)
        index = int(np.argmax(score))
        if score[index] < 2.:
            return keep
        audit.update(expected_gain_eur=float(average[index]), lower_quartile_eur=float(low[index]),
                     retained_fraction=float(proposals["retain"].iloc[index]))
        return weights[index][0]

    return {"auction_scenario_policy": auction_paths, "auction_bid_reviewer": review}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    collect(parser.parse_args())


if __name__ == "__main__":
    main()
