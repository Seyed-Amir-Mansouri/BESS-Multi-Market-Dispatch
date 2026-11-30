"""Replay fixed, market-specific rules for IDA2 paired trades and IDA3 charge recovery."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import auction_opportunities
from .ida1 import AuctionAssumptions
from .intraday_quarter_study import verify_dispatch
from .intraday_rule_study import MARKETS, directional_rates
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import recovery_history, replay_day

CONTROL = "current"
DEVELOPMENT_RULES = {
    "ida2-pair": {"ida2": {"ida1_weight": 0., "margin_eur_mwh": 0.}},
    "ida2-pair-mild": {"ida2": {"ida1_weight": .25, "margin_eur_mwh": 1.}},
    "ida2-pair-strong": {"ida2": {"ida1_weight": .50, "margin_eur_mwh": 3.}},
    "ida3-recovery-10": {"ida3": {"cheap_eur_soc_mwh": 10., "expensive_buffer_eur_soc_mwh": 5.}},
    "ida3-recovery-25": {"ida3": {"cheap_eur_soc_mwh": 25., "expensive_buffer_eur_soc_mwh": 10.}},
    "ida3-recovery-50": {"ida3": {"cheap_eur_soc_mwh": 50., "expensive_buffer_eur_soc_mwh": 15.}},
}


def ida1_surprise(stages, day):
    rows, estimates, _ = stages[Market.IDA1][day]
    ida2 = stages[Market.IDA2][day][0]
    earlier_forecast = pd.Series(estimates[:, 4], index=rows.index)
    # The observed spread in the pre-IDA2 inputs is masked until IDA1 publishes.
    return ida2["da_price"] + ida2["ida1_known_spread"] - earlier_forecast.reindex(ida2.index)


def price_pair(estimates, surprise, weight):
    # Bound the signal so an exceptional earlier result cannot dominate the current forecast.
    return (estimates[:, 4] + weight * np.clip(np.nan_to_num(surprise, nan=0.), -30., 30.))[None, :]


def recovery_rate(predicted, conservative, cheap_threshold, expensive_buffer):
    return predicted if predicted <= cheap_threshold else max(conservative, predicted + expensive_buffer)


def economics_rule(rules, rates):
    def adjust(market, economics, risk):
        if market == Market.IDA2 and "ida2" in rules:
            return replace(economics, balance_expected_soc=True,
                           minimum_margin_eur_mwh=rules["ida2"]["margin_eur_mwh"]), risk
        if market == Market.IDA3 and "ida3" in rules and rates is not None:
            settings = rules["ida3"]
            cheap, buffer = settings["cheap_eur_soc_mwh"], settings["expensive_buffer_eur_soc_mwh"]
            return replace(economics,
                           deficit_eur_per_soc_mwh=recovery_rate(rates[0], economics.deficit_eur_per_soc_mwh, cheap, buffer),
                           surplus_eur_per_soc_mwh=recovery_rate(rates[1], economics.surplus_eur_per_soc_mwh, cheap, buffer)), risk
        return economics, risk
    return adjust


def check_rules(rules):
    fields = {"ida2": {"ida1_weight", "margin_eur_mwh"}, "ida3": {"cheap_eur_soc_mwh", "expensive_buffer_eur_soc_mwh"}}
    for name, config in rules.items():
        if name == CONTROL or not config or not config.keys() <= fields.keys():
            raise ValueError("Name the candidate rules and configure IDA2, IDA3 or both")
        for market, values in config.items():
            if values.keys() != fields[market] or not all(np.isfinite(value) and value >= 0 for value in values.values()):
                raise ValueError(f"{name} needs finite, nonnegative {market} settings")
            if market == "ida2" and values["ida1_weight"] > 1:
                raise ValueError(f"{name} needs an IDA1 signal weight between zero and one")


def run(args):
    variants = DEVELOPMENT_RULES if args.rules is None else json.loads(args.rules.read_text(encoding="utf-8"))
    check_rules(variants)
    variants = {CONTROL: {}, **variants}
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    if not metadata["test_start"] <= args.start <= args.end <= metadata["test_end"]:
        raise ValueError("Choose dates within the saved day-ahead period")
    days = pd.date_range(args.start, args.end)
    inputs, hashes = read_market_inputs(**market_input_paths(args), expected=metadata["day_ahead_market_inputs_sha256"],
                                       reference="day-ahead replay")
    auctions, esios, gas = inputs
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    history = recovery_history(imbalance, auctions)
    settings = {**metadata, "test_start": args.start, "test_end": args.end}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    opening = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    opening = opening.loc[opening["strategy"].eq("Median forecast") & opening["date"].isin(days)].copy()
    opening["delivery_utc"] = pd.to_datetime(opening["delivery_utc"], utc=True, format="mixed")
    opening = opening.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    reference = pd.read_csv(args.reference, parse_dates=["date"]).query("case == 7").set_index("date")
    incumbent = pd.read_csv(args.incumbent, parse_dates=["date"]).set_index("date")["net_eur"]
    if (not pd.DatetimeIndex(opening["date"].unique()).equals(days)
            or not reference.index.is_unique or not incumbent.index.is_unique
            or not days.isin(reference.index).all() or not days.isin(incumbent.index).all()):
        raise ValueError("Every replay date requires a day-ahead schedule, a current result and a shared benchmark")
    battery = Battery(**metadata["battery"])
    costs = TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**metadata["auction_assumptions"])
    solver = make_solver(args.solver)
    daily, signal = [], []
    for day, rows in opening.groupby("date", sort=True):
        rows = rows.reset_index(drop=True)
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        asset = battery_for_delivery(battery, rows)
        prices = rows["price_eur_mwh"].to_numpy()
        rates = directional_rates(history, day, timeline, prices, asset, costs)
        surprise = ida1_surprise(stages, day).to_numpy()
        ida2, estimates, _ = stages[Market.IDA2][day]
        error = ida2["ida_price"].where(ida2["ida_status"].eq("cleared")).to_numpy() - estimates[:, 4]
        valid = np.isfinite(surprise) & np.isfinite(error)
        x, y = surprise[valid], error[valid]
        signal.append({"date": day.date().isoformat(), "quarters": len(x), "sum_surprise": x.sum(), "sum_error": y.sum(),
                       "sum_product": x @ y, "sum_surprise_squared": x @ x, "sum_error_squared": y @ y})
        opportunities = {market: {bid.period: bid for bid in auction_opportunities(
            stages[market][day], timeline, asset, auction)} for market in MARKETS}
        bound = reference.loc[day]
        for name, policy in variants.items():
            def select(market, times, schedule, anchor, quantiles, depth, paths):
                if market == Market.IDA2:
                    return price_pair(quantiles, surprise, policy.get("ida2", {}).get("ida1_weight", 0.))
                return paths

            traded, _ = replay_day(rows, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], 2., None, 0., eligible_auctions=MARKETS,
                                   auction_economics_policy=economics_rule(policy, rates) if policy else None,
                                   auction_scenario_policy=select)
            verify_dispatch(traded, day, opportunities, asset)
            profit = float(traded["net_eur"].sum())
            if (profit > bound["foresight_upper_eur"] + .02
                    or (name == CONTROL and abs(profit - incumbent.at[day]) >= .02)):
                raise RuntimeError(f"{day:%Y-%m-%d}: {name} is inconsistent with the saved comparison")
            record = {"date": day.date().isoformat(), "policy": name, "net_eur": profit,
                      "foresight_feasible_eur": bound["foresight_feasible_eur"],
                      "foresight_upper_eur": bound["foresight_upper_eur"],
                      "imbalance_eur": float(traded["imbalance_eur"].sum()),
                      "recovery_mwh": float(traded["deviation_mwh"].abs().sum())}
            for market in MARKETS:
                tag = market.lower()
                offer = traded[f"{tag}_bid_mw"]
                record.update({f"{tag}_buy_offers": int(offer.lt(-1e-8).sum()),
                               f"{tag}_sell_offers": int(offer.gt(1e-8).sum()),
                               f"{tag}_filled_mwh": float(traded[f"{tag}_filled_mwh"].abs().sum())})
            daily.append(record)
        print(f"{day:%Y-%m-%d}: compared {len(variants)} policies", flush=True)
    atomic_write(args.output / "daily.csv", pd.DataFrame(daily).to_csv(index=False).encode())
    atomic_write(args.output / "ida1_signal.csv", pd.DataFrame(signal).to_csv(index=False).encode())
    audit = {"dates": days.strftime("%Y-%m-%d").tolist(), "solver": solver[0], "rules": variants,
             "market_inputs_sha256": hashes, "risk_weight": metadata["risk_weight"]}
    atomic_write(args.output / "study.json", json.dumps(audit, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "reference", "incumbent", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in (*MARKET_INPUT_DEFAULTS, "rules"):
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
