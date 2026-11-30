"""Compare late-evening price rules on the current two-day auction strategy."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .auction_gate_diagnosis import control_day_plan, load_control
from .day_ahead_horizon import forward_forecast
from .dispatch import make_solver
from .five_market_benchmark import auction_opportunities
from .intraday_quarter_study import verify_dispatch
from .intraday_rule_study import MARKETS
from .market import MADRID, Market
from .market_inputs import MARKET_INPUT_DEFAULTS
from .omie import atomic_write
from .overnight_target_study import TOLERANCE_MWH, asset_settings, auction_paths, baseline_rows, stages_for_days
from .rolling_continuous import replay_day

CONTROL = "current"
LOOKBACK = pd.Timedelta(days=21)
MINIMUM_DAYS = 7
EVENING = 20
MAX_LOCATION_SHIFT = 10.
DEVELOPMENT_RULES = {
    "ida2-recent-half": {"IDA2": {"width": 1., "bias": .5, "hourly": False}},
    "ida2-recent-full": {"IDA2": {"width": 1., "bias": 1., "hourly": False}},
    "ida3-narrow": {"IDA3": {"width": .5, "bias": 0., "hourly": False}},
    "ida3-evening-median": {"IDA3": {"width": 0., "bias": 0., "hourly": False}},
    "ida3-recent": {"IDA3": {"width": 1., "bias": 1., "hourly": False}},
    "ida3-narrow-recent": {"IDA3": {"width": .5, "bias": 1., "hourly": False}},
    "ida3-narrow-hourly": {"IDA3": {"width": .5, "bias": 1., "hourly": True}},
}


def evening_history(stages):
    records = []
    for day, (rows, estimates, inputs) in stages.items():
        if inputs is None:
            continue
        local_hour = rows.index.tz_convert(MADRID).hour
        include = local_hour >= EVENING
        selected = rows.loc[include]
        issued = selected["ida_published_at"]
        actual = selected["ida_price"].to_numpy()
        if (len(selected) != 16 or not selected["ida_status"].eq("cleared").all()
                or issued.isna().any() or not np.isfinite(actual).all()):
            continue
        records.append(pd.DataFrame({"date": day, "published": issued.max(), "hour": local_hour[include],
                                     "error": actual - estimates[include, 4]}))
    return pd.concat(records, ignore_index=True) if records else pd.DataFrame(columns=["date", "published", "hour", "error"])


def evening_bias(history, day, gate, hours, *, hourly):
    if history.empty:
        return np.zeros(len(hours))
    available = history.loc[history["date"].between(day - LOOKBACK, day - pd.Timedelta(days=1))
                            & history["published"].lt(gate)]
    if available["date"].nunique() < MINIMUM_DAYS:
        return np.zeros(len(hours))
    median = available["error"].median()
    if not hourly:
        return np.full(len(hours), np.clip(median, -MAX_LOCATION_SHIFT, MAX_LOCATION_SHIFT))
    hourwise = available.groupby("hour")["error"].median().reindex(hours).fillna(median).to_numpy()
    return np.clip(.5 * (median + hourwise), -MAX_LOCATION_SHIFT, MAX_LOCATION_SHIFT)


def adjust_paths(issued_paths, estimates, hours, recent, config):
    revised = issued_paths.copy()
    late = hours >= EVENING
    center = estimates[late, 4]
    revised[:, late] = center + config["width"] * (issued_paths[:, late] - center) + config["bias"] * recent[late]
    return revised


def load_rules(path):
    result = DEVELOPMENT_RULES if path is None else json.loads(path.read_text(encoding="utf-8"))
    for name, markets in result.items():
        if name == CONTROL or not markets or not set(markets).issubset(MARKETS):
            raise ValueError("Each named rule must configure IDA2, IDA3 or both")
        for config in markets.values():
            if (config.keys() != {"width", "bias", "hourly"} or not isinstance(config["hourly"], bool)
                    or any(not isinstance(config[key], (int, float)) or not 0 <= config[key] <= 1
                           for key in ("width", "bias"))):
                raise ValueError("Each rule requires width and bias weights between zero and one, plus an hourly flag")
    return {CONTROL: {}, **result}


def fixed_target_rule_replay(args, rules, prepare, lookback):
    control, dates = load_control(args.control)
    options = SimpleNamespace(**vars(args), reference=None,
                              replay_window=(dates[0].date().isoformat(), dates[-1].date().isoformat()))
    metadata, _, inputs, hashes, imbalance, rows = baseline_rows(options)
    battery, costs, auction, bounds = asset_settings(metadata, None)
    da_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + auction.final_import_fee_eur_mwh)
    solver = make_solver(args.solver)
    first, last = (pd.Timestamp(args.start or dates[0]), pd.Timestamp(args.end or dates[-1]))
    if not dates[0] <= first <= last <= dates[-1]:
        raise ValueError("Choose dates within the two-day control")
    wanted = pd.date_range(first, last)
    warmup = max(pd.Timestamp(metadata["test_start"]), first - lookback)
    stages = stages_for_days(inputs, imbalance, metadata, warmup, last)
    policies = prepare(stages, imbalance, inputs)
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    prices, actual, _ = forward_forecast(inputs, metadata, timeline)
    np.testing.assert_allclose(actual, rows["price_eur_mwh"], atol=1e-8, rtol=0)
    forward = pd.Series(prices, index=timeline)
    sessions = dict(tuple(rows.groupby("date", sort=True)))
    data = []
    for day in wanted:
        stored = control.loc[day]
        scheduled, asset = control_day_plan(day, sessions, forward, dates[-1], stored, battery, da_costs, bounds, solver)
        timeline = pd.DatetimeIndex(scheduled["delivery_utc"])
        opportunities = {market: {item.period: item for item in auction_opportunities(
            stages[market][day], timeline, asset, auction)} for market in MARKETS}
        for name, ruleset in rules.items():
            hooks = policies(day, timeline, scheduled["price_eur_mwh"].to_numpy(), asset, costs, ruleset)
            traded, _ = replay_day(scheduled, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], TOLERANCE_MWH, None, 0., eligible_auctions=MARKETS,
                                   **hooks)
            verify_dispatch(traded, day, opportunities, asset)
            net = float(traded["net_eur"].sum())
            if name == CONTROL and abs(net - stored["net_eur"]) >= .02:
                raise ValueError(f"{day:%Y-%m-%d}: fixed two-day cash differs from the saved run")
            record = {"date": day.date().isoformat(), "policy": name, "net_eur": net,
                      "net_with_inventory_eur": net + stored["inventory_value_change_eur"],
                      "recovery_mwh": float(traded["deviation_mwh"].abs().sum())}
            for market in MARKETS:
                tag = market.lower()
                record[f"{tag}_filled_mwh"] = float(traded[f"{tag}_filled_mwh"].abs().sum())
            data.append(record)
        print(f"{day:%Y-%m-%d}: compared {len(rules)} auction policies", flush=True)
    report = {"dates": wanted.strftime("%Y-%m-%d").tolist(), "rules": rules, "market_inputs_sha256": hashes,
              "solver": solver[0], "markets": ["DA", *MARKETS], "overnight_bounds_mwh": bounds}
    atomic_write(args.output / "daily.csv", pd.DataFrame(data).to_csv(index=False).encode())
    atomic_write(args.output / "study.json", json.dumps(report, indent=2, allow_nan=False).encode())


def prepare_evening(stages, imbalance, inputs):
    history = {market: evening_history(stages[market]) for market in MARKETS}

    def policy(day, timeline, prices, asset, costs, ruleset):
        def paths(market, times, position, anchor, estimates, depth, scenarios):
            original = auction_paths(market, times, position, anchor, estimates, depth, scenarios)
            if market not in ruleset:
                return original
            config = ruleset[market]
            local_hour = anchor.index.tz_convert(MADRID).hour.to_numpy()
            gate = pd.Timestamp(market.intraday_gate(day.date()))
            recent = evening_bias(history[market], day, gate, local_hour, hourly=config["hourly"]) if config["bias"] else 0.
            correction = np.broadcast_to(recent, len(local_hour))
            return adjust_paths(original, estimates, local_hour, correction, config)

        return {"auction_scenario_policy": paths}

    return policy


def study_parser(description):
    parser = argparse.ArgumentParser(description=description)
    for key in ("baseline", "control", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in (*MARKET_INPUT_DEFAULTS, "rules"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    return parser


def main():
    args = study_parser(__doc__).parse_args()
    fixed_target_rule_replay(args, load_rules(args.rules), prepare_evening, LOOKBACK)


if __name__ == "__main__":
    main()
