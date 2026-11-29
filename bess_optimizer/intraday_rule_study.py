"""Replay market-specific bid sizing rules against the saved intraday strategy."""

import argparse
import json
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .five_market_benchmark import available_batches
from .five_market_revenue_tax import verify_cash
from .ida1 import AuctionAssumptions
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import forecast_recovery_prices, recovery_history, replay_day

MARKETS = (Market.IDA2, Market.IDA3)
CONTROL = "current"
RULES = {
    CONTROL: (),
    "ida2-half-recovery": ((Market.IDA2, "half"),),
    "ida3-half-recovery": ((Market.IDA3, "half"),),
    "ida2-directional-recovery": ((Market.IDA2, "directional"),),
    "ida3-directional-recovery": ((Market.IDA3, "directional"),),
    "both-directional-recovery": ((Market.IDA2, "directional"), (Market.IDA3, "directional")),
    "ida2-lower-tail-weight": ((Market.IDA2, "low-risk-weight"),),
    "ida3-lower-tail-weight": ((Market.IDA3, "low-risk-weight"),),
}
SCENARIO_RULES = {
    "ida2-median": ((Market.IDA2, 1),),
    "ida3-median": ((Market.IDA3, 1),),
    "both-median": ((Market.IDA2, 1), (Market.IDA3, 1)),
    "ida2-eight-paths": ((Market.IDA2, 8),),
    "ida3-eight-paths": ((Market.IDA3, 8),),
    "both-eight-paths": ((Market.IDA2, 8), (Market.IDA3, 8)),
}
SWITCH_FEATURES = ("day_ahead_spread_eur_mwh", "day_ahead_discharge_mwh", "recover_deficit_eur_mwh", "recover_surplus_eur_mwh")


def directional_rates(history, day, timeline, prices, battery, costs):
    recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
    estimates = forecast_recovery_prices(history, day, timeline, prices, recovery)[recovery:]
    if not len(estimates) or not np.isfinite(estimates).all():
        return None
    up, down = np.median(estimates, axis=0)
    deficit = max(0., down + costs.marginal_import_eur_mwh) / battery.charge_efficiency
    surplus = max(0., costs.recovery_export_cost(battery.export_mw) - up) * battery.discharge_efficiency
    return deficit, surplus


def sizing_policy(name, rates):
    changes = dict(RULES.get(name, ()))

    def adjust(market, economics, risk_weight):
        rule = changes.get(market)
        if rule == "low-risk-weight":
            return economics, risk_weight / 4
        if rule == "directional" and rates is not None:
            deficit, surplus = rates
        elif rule == "half":
            deficit, surplus = economics.deficit_eur_per_soc_mwh / 2, economics.surplus_eur_per_soc_mwh / 2
        else:
            return economics, risk_weight
        return replace(economics, deficit_eur_per_soc_mwh=deficit, surplus_eur_per_soc_mwh=surplus), risk_weight

    return adjust if changes else None


def scenario_stages(name, stages, day):
    adjusted = dict(stages)
    for market, count in SCENARIO_RULES.get(name, ()):
        rows, quantiles, inputs = stages[market][day]
        if inputs is None:
            continue
        volume, premium, paths = inputs
        if count > len(paths):
            raise ValueError(f"{market} needs at least {count} saved scenarios")
        if count == 1:
            selected = quantiles[:, 4].reshape(1, -1)
        else:
            selected = paths[np.linspace(0, len(paths) - 1, count, dtype=int)]
        adjusted[market] = {day: (rows, quantiles, (volume, premium, selected))}
    return adjusted


def switch_values(rows, rates):
    low, high = np.quantile(rows["price_eur_mwh"], (.1, .9))
    deficit, surplus = (np.nan, np.nan) if rates is None else rates
    return dict(zip(SWITCH_FEATURES, (float(high - low), float(rows["exported_mwh"].sum()), deficit, surplus), strict=True))


def run(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    if not metadata["test_start"] <= args.start <= args.end <= metadata["test_end"]:
        raise ValueError("Choose dates within the saved day-ahead replay")
    control = pd.read_csv(args.reference, parse_dates=["date"])
    control = control.loc[control["case"].eq(7) & control["date"].between(args.start, args.end)].set_index("date")
    expected = pd.date_range(args.start, args.end)
    if not control.index.equals(expected):
        raise ValueError("The reference must contain the IDA2 plus IDA3 comparison for each date")
    inputs, hashes = read_market_inputs(**market_input_paths(args), expected=metadata["day_ahead_market_inputs_sha256"],
                                       reference="day-ahead replay")
    auctions, esios, gas = inputs
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    history = recovery_history(imbalance, auctions)
    settings = {**metadata, "test_start": args.start, "test_end": args.end}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    original = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    original = original.loc[original["strategy"].eq("Median forecast") & original["date"].isin(expected)].copy()
    original["delivery_utc"] = pd.to_datetime(original["delivery_utc"], utc=True, format="mixed")
    original = original.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    if not pd.DatetimeIndex(original["date"].unique()).equals(expected):
        raise ValueError("The day-ahead replay is missing a delivery date")
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**metadata["auction_assumptions"])
    solver = make_solver(args.solver)
    switch = None if args.policy_switch is None else json.loads(args.policy_switch.read_text(encoding="utf-8"))
    if switch is not None and (
        args.policies != [CONTROL, switch["policy"]] or switch["policy"] == CONTROL
        or switch["feature"] not in SWITCH_FEATURES or switch["side"] not in ("above", "below")
        or not np.isfinite(switch["threshold"])
    ):
        raise ValueError("The frozen switch must name the candidate, an available feature, a threshold and a side")
    daily = []
    for day, rows in original.groupby("date", sort=True):
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        asset = battery_for_delivery(battery, rows)
        rows = rows.reset_index(drop=True)
        prices = rows["price_eur_mwh"].to_numpy()
        rates = directional_rates(history, day, timeline, prices, asset, costs)
        batches = available_batches(day, timeline, stages, {}, prices, asset, auction, auction, 0.)
        opportunities = {(batch.market, order.period): order for batch in batches for order in batch.orders}
        saved = control.loc[day]
        active = True
        if switch is not None:
            value = switch_values(rows, rates)[switch["feature"]]
            active = value > switch["threshold"] if switch["side"] == "above" else value <= switch["threshold"]
        for name in args.policies:
            applied = name if active else CONTROL
            decision_stages = scenario_stages(applied, stages, day) if applied in SCENARIO_RULES else stages
            traded, _ = replay_day(rows, day, decision_stages, {}, np.zeros(2), asset, costs, auction, auction,
                                   solver, metadata["risk_weight"], 2., None, 0., eligible_auctions=MARKETS,
                                   auction_economics_policy=sizing_policy(applied, rates))
            for field in ("trade_eur", "fee_eur", "revenue_tax_eur"):
                traded[f"ida1_{field}"] = 0.
            verify_cash(traded)
            assert_limits(traded, asset)
            profit = float(traded["net_eur"].sum())
            if profit > saved["foresight_upper_eur"] + .02 or (
                applied == CONTROL and abs(profit - saved["strategy_eur"]) >= .02
            ):
                raise RuntimeError(f"{day:%Y-%m-%d}: {name} is inconsistent with the saved comparison")
            fills = {}
            for market in MARKETS:
                signed = traded[f"{market.lower()}_filled_mwh"].to_numpy()
                for period in np.flatnonzero(np.abs(signed) > 1e-8):
                    offer = opportunities.get((market, period))
                    if offer is None or not -offer.buy_mwh - 1e-8 <= signed[period] <= offer.sell_mwh + 1e-8:
                        raise RuntimeError(f"{day:%Y-%m-%d}: the saved benchmark cannot match a fill")
                fills[f"{market.lower()}_filled_mwh"] = float(np.abs(signed).sum())
            daily.append({"date": day.date().isoformat(), "policy": name, "applied_policy": applied, "net_eur": profit,
                          "foresight_feasible_eur": float(saved["foresight_feasible_eur"]),
                          "foresight_upper_eur": float(saved["foresight_upper_eur"]),
                          "imbalance_eur": float(traded["imbalance_eur"].sum()), **fills})
        atomic_write(args.output / "daily.csv", pd.DataFrame(daily).to_csv(index=False).encode())
        print(f"Compared {len(args.policies)} rules on {day:%Y-%m-%d}", flush=True)
    report = {"first": args.start, "last": args.end, "days": len(expected), "solver": solver[0],
              "policy_names": args.policies, "market_inputs_sha256": hashes,
              "risk_weight": metadata["risk_weight"], "scenario_count": metadata["scenarios"]}
    if switch is not None:
        report["policy_switch"] = switch
    atomic_write(args.output / "study.json", json.dumps(report, indent=2).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "reference", "output"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", required=True, type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--policies", choices=tuple(RULES | SCENARIO_RULES), nargs="+", default=list(RULES))
    parser.add_argument("--policy-switch", type=Path, help="Apply the candidate only when its frozen threshold is met")
    args = parser.parse_args()
    if CONTROL not in args.policies or len(set(args.policies)) != len(args.policies):
        parser.error("Include the current control once with the candidate policies")
    run(args)


if __name__ == "__main__":
    main()
