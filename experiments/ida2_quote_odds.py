"""Calibrate IDA2 sizing around the existing buy and sell quotes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.forecast import QUANTILES
from bess_optimizer.ida1 import PRICE_CEILING, PRICE_FLOOR, auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_curve_replay import START, code_fingerprint as replay_fingerprint, replay_cases
from experiments.ida2_round_prices import BUFFER, get_rounds
from experiments.ida2_round_replay import code_fingerprint as round_fingerprint, recent_shift


POLICIES = ("quote_odds", "quote_odds_centered")
ROUND_POLICIES = ("round_quote_odds", "round_quote_odds_centered")
EARLIEST = "2026-01-01"
BLEND = .75
CENTERING = .50


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + replay_fingerprint().encode() + round_fingerprint().encode()).hexdigest()


def quote_distribution(estimates, lower, upper):
    """Keep the calibrated quantiles with finite support on either side of the quotes."""
    width = np.maximum(5., estimates[:, 6] - estimates[:, 2])
    floor = np.minimum(estimates[:, 0], lower) - .25 * width
    ceiling = np.maximum(estimates[:, -1], upper) + .25 * width
    support = np.column_stack((floor, estimates, ceiling))
    levels = np.r_[0., QUANTILES, 1.]
    cuts = np.array([[np.interp(lo, prices, levels), np.interp(hi, prices, levels)]
                     for lo, hi, prices in zip(lower, upper, support, strict=True)])
    return support, levels, cuts


def distribution_features(rows, estimates, volume, assumptions):
    buy, sell = auction_quote_limits(estimates, assumptions)
    support, levels, cuts = quote_distribution(estimates, sell, buy)
    anchor = rows["da_price"].to_numpy()
    quarter = rows["quarter"].to_numpy()
    features = np.column_stack((quarter, quarter >= 80, rows["weekday"], anchor,
                                rows["da_vs_daily_mean"], rows["ida1_known_spread"],
                                rows["ida_spread_lag_1d"], rows["ida_spread_lag_7d"],
                                estimates[:, 4] - anchor, estimates[:, 6] - estimates[:, 2],
                                estimates[:, 4] - estimates[:, 3], estimates[:, 5] - estimates[:, 4],
                                np.log1p(volume), cuts))
    return features, (support, levels, cuts, sell, buy)


def calibration_labels(price, lower, upper, marginal):
    """Weight quote touches by the common partial fill at the limit."""
    at_lower = np.isclose(price, lower, atol=1e-8, rtol=0.)
    at_upper = np.isclose(price, upper, atol=1e-8, rtol=0.)
    labels = np.where((price < lower) & ~at_lower, 0, np.where((price > upper) & ~at_upper, 2, 1))
    touch = np.flatnonzero(at_lower | at_upper)
    weight = np.ones(len(price))
    weight[touch] = marginal
    rejected = np.where(at_lower[touch], 0, 2)
    indices = np.r_[np.arange(len(price)), touch]
    return indices, np.r_[labels, rejected], np.r_[weight, np.full(len(touch), 1. - marginal)]


def round_contexts(first, last, caches, download):
    dates = pd.date_range(first, last)
    load = partial(get_rounds, cache=caches, download=download)
    output = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for day, (rows, _) in zip(dates, pool.map(load, dates - pd.Timedelta(days=1)), strict=True):
            if rows is None:
                continue
            cut = pd.Timestamp(Market.IDA2.auction_gate(day.date())).tz_convert("UTC") - BUFFER
            age = (cut - rows["round_end_utc"]).dt.total_seconds() / 3600.
            short = rows.loc[age.lt(2.)].assign(age=age).sort_values("round_end_utc")
            newest = short.drop_duplicates("delivery_utc", keep="last").set_index("delivery_utc")
            weight = np.exp(-age / 2.)
            totals = rows.assign(weight=weight, weighted=weight * rows["price_eur_mwh"]).groupby("delivery_utc")[["weighted", "weight"]].sum()
            wide = totals["weighted"] / totals["weight"]
            output[day] = newest[["price_eur_mwh", "age"]].join(wide.rename("wide"), how="outer"), rows["source_sha256"].iat[0]
    return output


def round_features(index, estimates, context):
    values = np.full((len(index), 3), np.nan) if context is None else context[0].reindex(index).to_numpy(dtype=float, copy=True)
    values[:, [0, 2]] -= estimates[:, 4, None]
    return values


def training_material(study, rounds=None):
    settings = {**study.settings, "test_start": EARLIEST, "test_end": DESIGN_END}
    prepared = prepare_auction_forecast(*study.market_inputs, Market.IDA2, study.imbalance, settings)
    stages = make_auction_stages(prepared, 1)
    material = []
    for day, (rows, estimates, inputs) in stages.items():
        if inputs is None:
            continue
        published = rows["ida_published_at"]
        price = rows["ida_price"].to_numpy()
        features, (_, _, _, sell, buy) = distribution_features(rows, estimates, inputs[0], study.auction)
        if rounds is not None:
            features = np.column_stack((features, round_features(rows.index, estimates, rounds.get(day))))
        valid = rows["ida_status"].eq("cleared").to_numpy() & published.notna().to_numpy() & (sell < buy) & np.isfinite(price)
        if not valid.any():
            continue
        indices, labels, weight = calibration_labels(price[valid], sell[valid], buy[valid], study.auction.marginal_fill)
        chosen = np.flatnonzero(valid)[indices]
        late = np.where(rows["quarter"].to_numpy()[chosen] >= 80, 3., 1.)
        material.append((day, pd.DatetimeIndex(published.iloc[chosen]), features[chosen], labels, late * weight))
    return material, prepared[-1]["published_history"]


def fit(material, as_of):
    gate = pd.Timestamp(Market.IDA2.auction_gate(as_of.date()))
    available = [(issue, x, y, w) for day, issue, x, y, w in material if day < as_of and (issue < gate).any()]
    if len(available) < 12:
        raise ValueError("Quote calibration requires at least twelve previously published delivery days")
    slices = [(issue < gate) for issue, _, _, _ in available]
    x = np.concatenate([row[1][use] for row, use in zip(available, slices, strict=True)])
    y = np.concatenate([row[2][use] for row, use in zip(available, slices, strict=True)])
    w = np.concatenate([row[3][use] for row, use in zip(available, slices, strict=True)])
    raw = lgb.Dataset(x, label=y, weight=w)
    model = lgb.train({"objective": "multiclass", "num_class": 3, "learning_rate": .045, "num_leaves": 9,
                       "min_data_in_leaf": 120, "lambda_l2": 14., "num_threads": 2, "seed": 2026,
                       "deterministic": True, "force_col_wise": True, "verbosity": -1}, raw, num_boost_round=65)
    return model, {"training_days": len(available), "as_of": as_of.strftime("%Y-%m-%d"),
                   "latest_release_utc": max(row[0][use].max() for row, use in zip(available, slices, strict=True)).isoformat()}


def calibrated_paths(issued, estimates, distribution, probabilities, *, center=False):
    """Remap price ranks at the quotes, retaining the relative rank of joint draws."""
    support, levels, original_cuts, sell, buy = distribution
    learned = np.cumsum(probabilities, axis=1)[:, :2]
    cuts = (1. - BLEND) * original_cuts + BLEND * learned
    ordered = np.argsort(issued, axis=0, kind="stable")
    ranks = (np.argsort(ordered, axis=0) + .5) / len(issued)
    result = issued.copy()
    for i, (low, high) in enumerate(zip(sell, buy, strict=True)):
        if low >= high or low <= PRICE_FLOOR or high >= PRICE_CEILING or estimates[i, -1] - estimates[i, 0] <= 1e-8:
            continue
        scaled = np.interp(ranks[:, i], np.r_[0., cuts[i], 1.], np.r_[0., original_cuts[i], 1.])
        price = np.interp(scaled, levels, support[i])
        lower = ranks[:, i] < cuts[i, 0]
        upper = ranks[:, i] > cuts[i, 1]
        # A clipped price quantile can span the quoted price. The classification still determines the fill band.
        price = np.where(lower, np.minimum(price, low - 1e-5),
                         np.where(upper, np.maximum(price, high + 1e-5), np.clip(price, low + 1e-5, high - 1e-5)))
        if center:
            offset = min(3., max(.1, .10 * (estimates[i, 6] - estimates[i, 2])))
            pivot = np.where(lower, low - offset, np.where(upper, high + offset, (low + high) / 2.))
            price = price + CENTERING * (pivot - price)
        result[:, i] = np.clip(price, PRICE_FLOOR, PRICE_CEILING)
    return result


def hooks(policy, stage, model, assumptions, context=None):
    rows = stage[0]
    use_rounds = policy in ROUND_POLICIES
    if stage[2] is None or (use_rounds and context is None):
        return {"auction_scenario_policy": auction_paths}

    def paths(market, timeline, position, anchor, estimates, volume, issued):
        if market != Market.IDA2:
            return auction_paths(market, timeline, position, anchor, estimates, volume, issued)
        features, distribution = distribution_features(rows, estimates, volume, assumptions)
        if use_rounds:
            signals = round_features(rows.index, estimates, context)
            features = np.column_stack((features, signals))
            median = estimates[:, 4]
            short, age, wide = signals.T
            adjustment = recent_shift(median, median + short, age)
            supported = np.isfinite(short) | np.isfinite(wide) | (adjustment != 0.)
            shift = np.where(np.isfinite(short) | (adjustment != 0.), adjustment, .66 * np.nan_to_num(np.clip(wide, -35., 35.)))
            sell, buy = distribution[-2:]
            distribution = (*quote_distribution(estimates + shift[:, None], sell, buy), sell, buy)
        probabilities = model.predict(features, num_threads=2)
        prices = calibrated_paths(issued, estimates, distribution, probabilities, center=policy.endswith("centered"))
        return np.where(supported, prices, estimates[:, 4]) if use_rounds else prices

    return {"auction_scenario_policy": paths}


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    policies = ROUND_POLICIES if args.round_cache else POLICIES
    settings = {"development_dates": [START, DESIGN_END], "warmup_start": EARLIEST,
                "code_sha256": code_fingerprint(), "policies": list(policies), "blend": BLEND, "centering": CENTERING}
    if not development:
        if not DESIGN_END < args.start <= args.end <= HISTORICAL_END or args.selection is None or args.benchmark is None:
            raise ValueError("Historical evaluation requires a frozen fit and matched benchmark")
        selection = read_json(args.selection)
        if any(selection.get(key) != value for key, value in settings.items()):
            raise ValueError("Settings must match the development fit")
        model_path = args.selection.with_name("quote_odds_model.txt")
        if fingerprint(model_path) != selection["model_sha256"]:
            raise ValueError("The archived model differs from the frozen fit")
        model = lgb.Booster(model_file=str(model_path))
    study = load_study(args)
    known = read_control(study, args.control_replay)
    rounds = round_contexts(EARLIEST if development else args.start, args.end, args.round_cache, args.download) if args.round_cache else None
    if development:
        material, pricing_fit_audit = training_material(study, rounds)
        fitted = {first.to_period("M"): fit(material, first) for first in study.dates.to_period("M").start_time.unique()}
        final, final_audit = fit(material, pd.Timestamp(DESIGN_END) + pd.Timedelta(days=1))

    def options_for_day(policy, day, index, stage):
        learned = fitted[day.to_period("M")][0] if development else model
        return hooks(policy, stage, learned, study.auction, rounds.get(day) if rounds is not None else None)

    daily, audit = replay_cases(study, known, policies, options_for_day)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    if development:
        model_path = args.output / "quote_odds_model.txt"
        atomic_write(model_path, final.model_to_string().encode())
        selection = {**settings, "model_sha256": fingerprint(model_path), "fit": final_audit}
        write_json(args.output / "development_settings.json", selection)
        audit["fixed_quantiles"] = pricing_fit_audit
        audit["quote_calibrations"] = [item[1] for item in fitted.values()]
    if rounds is not None:
        audit["round_sources"] = {day.strftime("%Y-%m-%d"): sha for day, (_, sha) in rounds.items()}
        audit["historical_live_receipt_verified"] = False
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": selection,
               "targets": {p: target_checks(metrics[p]) for p in policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", audit)
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    for policy in policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark"):
        parser.add_argument(f"--{field}", type=Path)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--round-cache", type=Path, nargs="+")
    parser.add_argument("--download", action="store_true", help="Download missing OMIE round price archives")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
