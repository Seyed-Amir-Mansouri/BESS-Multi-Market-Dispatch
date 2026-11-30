"""Reprice each quarter's auction bids from gate-time forecasts with fixed quotes."""

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, make_auction_stages, prepare_auction_forecast, recalibrate_auction
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import auction_opportunities
from .five_market_revenue_tax import verify_cash
from .forecast import Forecast, QUANTILES, calibrate_paths
from .ida1 import AuctionAssumptions, auction_quote_limits, price_fill_fraction
from .intraday_rule_study import MARKETS
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import replay_day

CURRENT = "current"
METHODS = (CURRENT, "recent", "learned", "blend", "learned-median")
FEATURES = ("quarter", "weekday", "da_price", "da_vs_daily_mean", "net_demand",
            "ida_spread_lag_1d", "ida_spread_lag_7d", "ida1_known_spread", "ida2_known_spread",
            "forecast_median", "forecast_downside", "forecast_upside")


def features(rows, estimates):
    # Earlier spreads in the prepared frame have already been masked by publication time.
    observable = rows.reindex(columns=list(FEATURES[:-3])).copy()
    return observable.assign(forecast_median=estimates[:, 4], forecast_downside=estimates[:, 4] - estimates[:, 2],
                             forecast_upside=estimates[:, 6] - estimates[:, 4])


def fit_quarter_forecast(history, estimates, market, train_end, calibration_end):
    """Fit a correction on one period and calibrate price uncertainty on the next."""
    fit_cut = pd.Timestamp(market.auction_gate((train_end + pd.Timedelta(days=1)).date()))
    cal_cut = pd.Timestamp(market.auction_gate((calibration_end + pd.Timedelta(days=1)).date()))
    known = history["da_known"] & history["ida_status"].eq("cleared") & np.isfinite(estimates).all(axis=1)
    train = known & history["date"].le(train_end) & history["ida_published_at"].lt(fit_cut)
    calibration = (known & history["date"].gt(train_end) & history["date"].le(calibration_end)
                   & history["ida_published_at"].lt(cal_cut))
    if history.loc[train, "date"].nunique() < 30 or history.loc[calibration, "date"].nunique() < 15:
        raise ValueError(f"{market} needs more confirmed quarter-hour price history")
    predictors = features(history, estimates)
    median = estimates[:, 4]
    target = history["ida_price"].to_numpy() - median
    dataset = lgb.Dataset(predictors.loc[train], label=target[train])
    models = [lgb.train({"objective": "quantile", "alpha": alpha, "verbosity": -1, "learning_rate": .045,
                         "num_leaves": 15, "min_data_in_leaf": 150, "lambda_l2": 1., "num_threads": 1,
                         "deterministic": True, "force_col_wise": True, "seed": 2026},
                        dataset, num_boost_round=100) for alpha in QUANTILES]
    forecast = Forecast(models, list(FEATURES), np.zeros(len(QUANTILES)), np.empty((0, 96)), False)
    raw = forecast.raw_quantiles(predictors.loc[calibration]) + median[calibration, None]
    target_prices = history.loc[calibration].assign(price_eur_mwh=history.loc[calibration, "ida_price"])
    quarters = range(48 if market == Market.IDA3 else 0, 96)
    forecast.offsets, forecast.residual_paths, forecast.residual_dates = calibrate_paths(raw, target_prices, quarters)
    audit = {"training_days": int(history.loc[train, "date"].nunique()),
             "calibration_days": int(history.loc[calibration, "date"].nunique()),
             "complete_calibration_days": len(forecast.residual_paths),
             "latest_training_report": history.loc[train, "ida_published_at"].max().isoformat(),
             "latest_calibration_report": history.loc[calibration, "ida_published_at"].max().isoformat()}
    return forecast, audit


def prepare_paths(inputs, imbalance, settings, first, train_end, calibration_end, count):
    stages, candidates, audits = {}, {}, {}
    for market in AUCTIONS:
        base = prepare_auction_forecast(*inputs, market, imbalance, settings)
        stages[market] = make_auction_stages(base, count)
        if market not in MARKETS:
            continue
        _, history, estimates, archive_model, _ = base
        model, audit = fit_quarter_forecast(history, estimates, market, train_end, calibration_end)
        raw = model.raw_quantiles(features(history, estimates)) + estimates[:, 4, None]
        learned = np.sort(raw + model.offsets, axis=1)
        _, _, recent, _, _ = recalibrate_auction(base, market, settings["train_end"])
        audits[market] = audit
        paths_by_day = {}
        for day, indices in history.groupby("date", sort=True).indices.items():
            if day < first or stages[market][day][2] is None:
                continue
            q = history.iloc[indices]["quarter"].to_numpy()
            seed = int(day.strftime("%Y%m%d"))
            original, corrected = estimates[indices], learned[indices]
            paths_by_day[day] = {
                CURRENT: original[:, 4][None, :] if market == Market.IDA2 else stages[market][day][2][2],
                "recent": archive_model.scenarios(recent[indices], q, count, seed),
                "learned": model.scenarios(corrected, q, count, seed),
                "blend": model.scenarios(.5 * (original + corrected), q, count, seed),
                "learned-median": corrected[:, 4][None, :],
            }
        candidates[market] = paths_by_day
    return stages, candidates, audits


def fill_forecast_scores(stage, paths, assumptions):
    rows, estimates, _ = stage
    clearing = rows["ida_price"].where(rows["ida_status"].eq("cleared")).to_numpy()
    valid = np.isfinite(clearing)
    buy, sell = auction_quote_limits(estimates, assumptions)
    marginal = assumptions.marginal_fill
    predicted_fill = (price_fill_fraction(buy - paths, marginal).mean(axis=0),
                      price_fill_fraction(paths - sell, marginal).mean(axis=0))
    realized_fill = (price_fill_fraction(buy - clearing, marginal), price_fill_fraction(clearing - sell, marginal))
    errors = [float(np.square(predicted[valid] - realized[valid]).sum())
              for predicted, realized in zip(predicted_fill, realized_fill, strict=True)]
    return {"priced_quarters": int(valid.sum()), "buy_fill_squared_error": errors[0],
            "sell_fill_squared_error": errors[1]}


def verify_dispatch(plan, day, opportunities, battery, *, eligible_auctions=MARKETS):
    for market in AUCTIONS:
        tag = market.lower()
        if market not in eligible_auctions:
            for field in ("trade_eur", "fee_eur", "revenue_tax_eur"):
                plan[f"{tag}_{field}"] = 0.
            continue
        limits = opportunities[market]
        for period, value in enumerate(plan[f"{tag}_filled_mwh"]):
            if abs(value) <= 1e-8:
                continue
            cap = limits.get(period)
            if cap is None or not -cap.buy_mwh - 1e-8 <= value <= cap.sell_mwh + 1e-8:
                raise RuntimeError(f"{day:%Y-%m-%d}: {market} fill exceeds the shared opportunity")
    verify_cash(plan)
    assert_limits(plan, battery)


def run(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    first, last = pd.Timestamp(args.start), pd.Timestamp(args.end)
    train_end, calibration_end = pd.Timestamp(args.train_end), pd.Timestamp(args.calibration_end)
    if not (pd.Timestamp(metadata["test_start"]) < train_end < calibration_end < first <= last
            <= pd.Timestamp(metadata["test_end"])):
        raise ValueError("Fit, calibrate and evaluate on consecutive, nonoverlapping dates of the saved replay")
    inputs, hashes = read_market_inputs(**market_input_paths(args), expected=metadata["day_ahead_market_inputs_sha256"],
                                       reference="day-ahead run")
    for frame in inputs[:2]:
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = inputs[1].set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    count = metadata["scenarios"]
    settings = {**metadata, "test_end": args.end}
    stages, candidates, audits = prepare_paths(inputs, imbalance, settings, first, train_end, calibration_end, count)
    schedule = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    schedule = schedule.loc[schedule["strategy"].eq("Median forecast") & schedule["date"].between(first, last)].copy()
    schedule["delivery_utc"] = pd.to_datetime(schedule["delivery_utc"], utc=True, format="mixed")
    schedule = schedule.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    reference = pd.read_csv(args.reference, parse_dates=["date"]).query("case == 7").set_index("date")
    incumbent = pd.read_csv(args.incumbent, parse_dates=["date"]).set_index("date")["net_eur"]
    dates = pd.date_range(first, last)
    if not (pd.DatetimeIndex(schedule["date"].unique()).equals(dates)
            and dates.isin(reference.index).all() and dates.isin(incumbent.index).all()):
        raise ValueError("The opening schedule, current strategy and hindsight must cover every evaluated day")
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**metadata["auction_assumptions"])
    solver = make_solver(args.solver)
    daily, diagnostics = [], []
    for day, rows in schedule.groupby("date", sort=True):
        rows = rows.reset_index(drop=True)
        asset = battery_for_delivery(battery, rows)
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        bounds = reference.loc[day]
        opportunities = {market: {order.period: order for order in auction_opportunities(
            stages[market][day], timeline, asset, auction)} for market in MARKETS}
        for market, by_day in candidates.items():
            for method, paths in by_day.get(day, {}).items():
                diagnostics.append({"date": day.date().isoformat(), "market": market, "method": method,
                                    **fill_forecast_scores(stages[market][day], paths, auction)})
        for variant in args.variants:
            methods = dict(zip(MARKETS, variant.split("/"), strict=True))

            def select(market, times, open_position, anchor, estimates, depth, paths):
                return candidates[market][day][methods[market]]

            plan, _ = replay_day(rows, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                 metadata["risk_weight"], 2., None, 0., eligible_auctions=MARKETS,
                                 auction_scenario_policy=select)
            verify_dispatch(plan, day, opportunities, asset)
            profit = float(plan["net_eur"].sum())
            if profit > bounds["foresight_upper_eur"] + .02:
                raise RuntimeError(f"{day:%Y-%m-%d}: replay exceeds the saved hindsight ceiling")
            if variant == "current/current" and abs(profit - incumbent.at[day]) >= .02:
                raise RuntimeError(f"{day:%Y-%m-%d}: the saved current strategy differs from the replay")
            record = {"date": day.date().isoformat(), "policy": variant, "net_eur": profit,
                      "foresight_feasible_eur": bounds["foresight_feasible_eur"],
                      "foresight_upper_eur": bounds["foresight_upper_eur"],
                      "imbalance_eur": float(plan["imbalance_eur"].sum())}
            for market in MARKETS:
                tag = market.lower()
                record.update({f"{tag}_bids": int(plan[f"{tag}_bid_mw"].abs().gt(1e-8).sum()),
                               f"{tag}_fills": int(plan[f"{tag}_filled_mwh"].abs().gt(1e-8).sum()),
                               f"{tag}_filled_mwh": float(plan[f"{tag}_filled_mwh"].abs().sum())})
            daily.append(record)
        print(f"{day:%Y-%m-%d}: replayed {len(args.variants)} auction policies", flush=True)
    atomic_write(args.output / "daily.csv", pd.DataFrame(daily).to_csv(index=False).encode())
    atomic_write(args.output / "forecast_scores.csv", pd.DataFrame(diagnostics).to_csv(index=False).encode())
    report = {"dates": dates.strftime("%Y-%m-%d").tolist(), "solver": solver[0], "training_end": args.train_end,
              "calibration_end": args.calibration_end, "market_inputs_sha256": hashes, "variants": args.variants,
              "scenario_count": count, "forecast_history": audits}
    atomic_write(args.output / "study.json", json.dumps(report, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "reference", "incumbent", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("train-end", "calibration-end", "start", "end"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--variants", nargs="+", default=["current/current", "learned/current", "current/learned",
                                                        "learned/learned"])
    args = parser.parse_args()
    valid = {f"{first}/{second}" for first in METHODS for second in METHODS}
    if ("current/current" not in args.variants or not set(args.variants) <= valid
            or len(args.variants) != len(set(args.variants))):
        parser.error(f"Include current/current and distinct IDA2/IDA3 combinations from {', '.join(METHODS)}")
    run(args)


if __name__ == "__main__":
    main()
