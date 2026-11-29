"""Learn the value of feasible auction decisions from chronological market replays."""

import argparse
import itertools
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction, prepare_auction_forecast
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import available_batches
from .five_market_revenue_tax import verify_cash
from .ida1 import AuctionAssumptions
from .intraday_rule_study import MARKETS
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .reserve_commitment import charge_change
from .rolling_continuous import replay_day

ACTIONS = ("median", "scenarios", "skip")
BASE = {Market.IDA2: "median", Market.IDA3: "scenarios"}
ACTION_PAIRS = [("/".join(pair), pair) for pair in itertools.product(ACTIONS, repeat=2)]
EVALUATION_VARIANTS = [("incumbent", ()), ("learn-ida2", (Market.IDA2,)),
                       ("learn-ida3", (Market.IDA3,)), ("learn-both", MARKETS)]
FEATURES = ("forecast_level", "forecast_range", "spread_from_da", "expected_depth",
            "terminal_soc_error", "min_soc", "max_soc", "forward_ida3_price_difference")
SETTLEMENT_LAG_DAYS = 3


def gate_features(market, timeline, schedule, anchor, estimates, volume, battery, forward):
    median = estimates[:, 4]
    positions = timeline.get_indexer(anchor.index)
    if (positions < 0).any():
        raise ValueError("Auction forecast is outside the delivery calendar")
    soc = (battery.initial_soc_mwh + np.cumsum(charge_change(schedule, battery))) / battery.usable_mwh
    forward_spread = np.nan
    if market == Market.IDA2 and forward is not None:
        comparable = forward.join(pd.Series(median, index=anchor.index, name="ida2")).dropna()
        if len(comparable):
            forward_spread = float(np.mean(np.abs(comparable["ida3"] - comparable["ida2"])))
    return [float(np.median(median)), float(np.mean(estimates[:, 6] - estimates[:, 2])),
            float(np.mean(np.abs(median - anchor.to_numpy()))),
            float(np.median(volume) / max(battery.import_mw, battery.export_mw)),
            float(soc[-1] - battery.target_soc_mwh / battery.usable_mwh),
            float(soc[positions].min()), float(soc[positions].max()), forward_spread]


def replay_options(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    requested = pd.date_range(args.start, args.end)
    if not len(requested) or not metadata["test_start"] <= args.start <= args.end <= metadata["test_end"]:
        raise ValueError("Choose dates within the saved day-ahead run")
    evaluation = args.model is not None
    model_info = None if not evaluation else json.loads(args.model.read_text(encoding="utf-8"))
    first_gate = Market.IDA2.auction_gate(requested[0].date()).date()
    settlement_cutoff = pd.Timestamp(first_gate) - pd.Timedelta(days=SETTLEMENT_LAG_DAYS)
    if evaluation and (pd.Timestamp(model_info["last"]) > settlement_cutoff or model_info["features"] != list(FEATURES)):
        raise ValueError("Use an action model trained before these delivery dates")
    inputs, hashes = read_market_inputs(**market_input_paths(args), expected=metadata["day_ahead_market_inputs_sha256"],
                                       reference="day-ahead run")
    if evaluation and model_info["market_inputs_sha256"] != hashes:
        raise ValueError("This comparison requires the action model's frozen market archives")
    auctions, esios, gas = inputs
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    settings = {**metadata, "test_start": args.start, "test_end": args.end}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    _, early, forecasts, *_ = prepare_auction_forecast(auctions, esios, gas, Market.IDA3, imbalance, settings, as_of=Market.IDA2)
    early = early.assign(ida3=forecasts[:, 4])
    forward = {day: rows.set_index("delivery_utc")[["ida3"]] for day, rows in early.groupby("date", sort=False)}
    schedule = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    schedule = schedule.loc[schedule["strategy"].eq("Median forecast") & schedule["date"].isin(requested)].copy()
    schedule["delivery_utc"] = pd.to_datetime(schedule["delivery_utc"], utc=True, format="mixed")
    schedule = schedule.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    reference = pd.read_csv(args.reference, parse_dates=["date"]).query("case == 7").set_index("date")
    incumbent = pd.read_csv(args.incumbent, parse_dates=["date"]).set_index("date")["net_eur"] if evaluation else None
    if not pd.DatetimeIndex(schedule["date"].unique()).equals(requested) or not requested.isin(reference.index).all():
        raise ValueError("The opening schedule and saved benchmark must cover the requested dates")
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**metadata["auction_assumptions"])
    solver = make_solver(args.solver)
    models = ({Market(market): {action: lgb.Booster(model_str=value) for action, value in records.items()}
               for market, records in model_info["models"].items()} if evaluation else {})
    policies = EVALUATION_VARIANTS if evaluation else ACTION_PAIRS
    data = []
    for day, rows in schedule.groupby("date", sort=True):
        rows = rows.reset_index(drop=True)
        asset = battery_for_delivery(battery, rows)
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        price = rows["price_eur_mwh"].to_numpy()
        opportunities = {(batch.market, item.period): item
                         for batch in available_batches(day, timeline, stages, {}, price, asset, auction, auction, 0.)
                         for item in batch.orders}
        fixed = reference.loc[day]
        for name, options in policies:
            actions = dict(BASE) if evaluation else dict(zip(MARKETS, options, strict=True))
            seen = {}

            def choose(market, times, open_position, anchor, estimates, depth, paths):
                values = gate_features(market, times, open_position, anchor, estimates, depth, asset, forward.get(day))
                if evaluation and market in options:
                    predicted = {action: float(model.predict(np.asarray([values]), num_threads=1)[0])
                                 for action, model in models[market].items()}
                    actions[market] = max((BASE[market], *predicted), key=lambda action: predicted.get(action, 0.))
                seen[market] = values
                if actions[market] == "skip":
                    return None
                return estimates[:, 4][None, :] if actions[market] == "median" else paths

            result, _ = replay_day(rows, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], 2., None, 0., eligible_auctions=MARKETS,
                                   auction_scenario_policy=choose)
            for market in AUCTIONS:
                tag = market.lower()
                for field in ("trade_eur", "fee_eur", "revenue_tax_eur"):
                    if f"{tag}_{field}" not in result:
                        result[f"{tag}_{field}"] = 0.
                if f"{tag}_filled_mwh" in result:
                    for period, value in enumerate(result[f"{tag}_filled_mwh"]):
                        if abs(value) <= 1e-8:
                            continue
                        cap = opportunities.get((market, period))
                        if cap is None or not -cap.buy_mwh - 1e-8 <= value <= cap.sell_mwh + 1e-8:
                            raise RuntimeError("The benchmark cannot reproduce an auction fill")
            verify_cash(result)
            assert_limits(result, asset)
            profit = float(result["net_eur"].sum())
            if profit > fixed["foresight_upper_eur"] + .02:
                raise RuntimeError(f"{day:%Y-%m-%d}: profit exceeds its saved ceiling")
            expected = incumbent.at[day] if evaluation and name == "incumbent" else (
                fixed["strategy_eur"] if not evaluation and name == "scenarios/scenarios" else profit)
            if abs(profit - expected) >= .02:
                raise RuntimeError(f"{day:%Y-%m-%d}: the saved control differs from the replay")
            record = {"date": day.date().isoformat(), "policy": name, "net_eur": profit,
                      "foresight_feasible_eur": float(fixed["foresight_feasible_eur"]),
                      "foresight_upper_eur": float(fixed["foresight_upper_eur"])}
            for market in MARKETS:
                tag = market.lower()
                record[f"{tag}_action"] = actions[market]
                record[f"{tag}_ready"] = market in seen
                record.update({f"{tag}_{key}": value for key, value in zip(
                    FEATURES, seen.get(market, [np.nan] * len(FEATURES)), strict=True)})
            data.append(record)
        atomic_write(args.output / "daily.csv", pd.DataFrame(data).to_csv(index=False).encode())
        print(f"Replayed {len(policies)} intraday decisions on {day:%Y-%m-%d}", flush=True)
    report = {"first": args.start, "last": args.end, "dates": requested.strftime("%Y-%m-%d").tolist(),
              "market_inputs_sha256": hashes, "solver": solver[0], "evaluation": evaluation}
    atomic_write(args.output / "study.json", json.dumps(report, indent=2).encode())


def fit_action_models(data, market):
    tag = market.lower()
    # IDA2 is scored with the incumbent IDA3 response. IDA3 is scored
    # within each earlier action's actual, published pre-IDA3 position.
    if market == Market.IDA2:
        data = data.loc[data["ida3_action"].eq(BASE[Market.IDA3])]
        keys = ["date"]
    else:
        keys = ["date", "ida2_action"]
    data = data.loc[data[f"{tag}_ready"]]
    features = [f"{tag}_{feature}" for feature in FEATURES]
    control = data.loc[data[f"{tag}_action"].eq(BASE[market]), [*keys, "net_eur"]].rename(columns={"net_eur": "baseline_eur"})
    models = {}
    params = {"objective": "regression", "max_depth": 2, "num_leaves": 3, "min_data_in_leaf": 20,
              "learning_rate": .08, "lambda_l2": 1., "verbosity": -1, "num_threads": 1,
              "force_col_wise": True, "deterministic": True, "seed": 2026}
    for action in ACTIONS:
        if action == BASE[market]:
            continue
        matched = data.loc[data[f"{tag}_action"].eq(action)].merge(control, on=keys, validate="one_to_one")
        target = matched["net_eur"] - matched["baseline_eur"]
        if len(matched) < 40:
            raise ValueError(f"{market} has too few verified decision dates for action-value training")
        frame = matched[features].set_axis(FEATURES, axis=1)
        model = lgb.train(params, lgb.Dataset(frame, label=target), num_boost_round=35)
        models[action] = model.model_to_string()
    return models


def load_replays(paths, *, evaluation):
    expected = [policy for policy, _ in (EVALUATION_VARIANTS if evaluation else ACTION_PAIRS)]
    specs = [json.loads((path / "study.json").read_text(encoding="utf-8")) for path in paths]
    common = ("solver", "market_inputs_sha256", "evaluation")
    settings = {key: specs[0][key] for key in common}
    if settings["evaluation"] != evaluation or any({key: spec[key] for key in common} != settings for spec in specs):
        raise ValueError("The saved batches require matching market archives and solver settings")
    dates = pd.date_range(specs[0]["first"], specs[-1]["last"]).strftime("%Y-%m-%d").tolist()
    if [day for spec in specs for day in spec["dates"]] != dates:
        raise ValueError("List consecutive replay batches in ascending order")
    data = pd.concat([pd.read_csv(path / "daily.csv") for path in paths], ignore_index=True)
    cash = data[["net_eur", "foresight_feasible_eur", "foresight_upper_eur"]]
    if (data["date"].unique().tolist() != dates or not np.isfinite(cash).all().all()
            or not data.groupby("date")["policy"].agg(list).map(lambda values: values == expected).all()
            or not data.groupby("date")[cash.columns[1:].tolist()].nunique().eq(1).all().all()):
        raise ValueError("A replay date is missing a comparable policy result or benchmark")
    return data, settings


def save_action_models(paths, output, fit_end):
    data, settings = load_replays(paths, evaluation=False)
    if fit_end is not None:
        if fit_end not in set(data["date"]):
            raise ValueError("The fitting end date must be covered by the saved replays")
        data = data.loc[data["date"] <= fit_end]
    artifact = {"first": data["date"].iat[0], "last": data["date"].iat[-1], "features": list(FEATURES),
                "market_inputs_sha256": settings["market_inputs_sha256"],
                "models": {market: fit_action_models(data, market) for market in MARKETS}}
    atomic_write(output / "model.json", json.dumps(artifact, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-from", type=Path, nargs="+", help="consecutive training replay directories")
    parser.add_argument("--fit-end", help="last delivery date used for fitting, YYYY-MM-DD")
    for key in (*MARKET_INPUT_DEFAULTS, "baseline", "reference", "model", "incumbent"):
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    args = parser.parse_args()
    if args.fit_from:
        save_action_models(args.fit_from, args.output, args.fit_end)
        return
    if not all((args.baseline, args.reference, args.start, args.end)):
        parser.error("Specify --baseline, --reference, --start and --end for an auction replay")
    if bool(args.incumbent) != bool(args.model):
        parser.error("A learned policy replay needs its frozen model and saved incumbent result")
    replay_options(args)


if __name__ == "__main__":
    main()
