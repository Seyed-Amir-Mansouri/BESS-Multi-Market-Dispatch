"""Compare linked overnight policies across the day-ahead and intraday auctions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .auction_inventory import check_inventory_rules, inventory_policy
from .auction_stack import AUCTIONS, fit_auction
from .day_ahead_horizon import OVERNIGHT_MARGIN_FRACTION, forward_forecast
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .five_market_benchmark import TradingBatch, auction_opportunities
from .ida1 import AuctionAssumptions, AuctionContinuation
from .intraday_quarter_study import verify_dispatch
from .intraday_rule_study import MARKETS, directional_rates
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .overnight_hindsight import DeliveryDay, compare
from .overnight_replay import value_overnight_inventory
from .rolling_continuous import recovery_history, replay_day

FIXED = "fixed_target"
UPDATED = "updated_target"
SELECTIVE = "selective_target"
THREE_DAY = "three_day_target"
INVENTORY_RULE = "inventory_rule"
TOLERANCE_MWH = 2.
CONTROL_SETTINGS = ("battery", "costs", "auction_assumptions", "train_end", "calibration_end", "forecast_mode",
                    "auction_calibration", "risk_weight", "scenarios")


def baseline_rows(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    replay_control = getattr(args, "replay_control", None)
    reference = None
    if replay_control is not None:
        reference = pd.read_csv(replay_control / "daily.csv", parse_dates=["date"])
        reference = reference.loc[reference["strategy"].eq(FIXED)].set_index("date").rename(
            columns={"opening_soc_mwh": "opening_mwh", "closing_soc_mwh": "closing_mwh"})
    elif args.reference is not None:
        reference = pd.read_csv(args.reference, parse_dates=["date"])
        reference = reference.loc[reference["policy"].eq("two_day")].set_index("date")

    if reference is not None:
        if (len(reference) < 2
                or not reference.index.equals(pd.date_range(reference.index[0], reference.index[-1], name="date"))
                or not np.allclose(reference["opening_mwh"].to_numpy()[1:], reference["closing_mwh"].to_numpy()[:-1],
                                   atol=1e-6, rtol=0)):
            raise ValueError("Use a saved, contiguous two-day replay with linked charge")
        dates = reference.index
    else:
        dates = pd.date_range(*args.replay_window)
        if (len(dates) < 2 or dates[0] < pd.Timestamp(metadata["test_start"])
                or dates[-1] > pd.Timestamp(metadata["test_end"])):
            raise ValueError("Choose at least two contiguous dates within the saved day-ahead forecasts")
    inputs, hashes = read_market_inputs(**market_input_paths(args), expected=metadata["day_ahead_market_inputs_sha256"],
                                       reference="day-ahead run")
    for frame in inputs[:2]:
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = inputs[1].set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    rows = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    rows = rows.loc[rows["strategy"].eq("Median forecast") & rows["date"].isin(dates)].copy()
    rows["delivery_utc"] = pd.to_datetime(rows["delivery_utc"], utc=True, format="mixed")
    rows = rows.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    if not pd.DatetimeIndex(rows["date"].unique()).equals(dates):
        raise ValueError("The day-ahead forecast must cover every requested delivery day")
    return metadata, reference, inputs, hashes, imbalance, rows


def stages_for_days(inputs, imbalance, metadata, first, last):
    settings = {**metadata, "test_start": first.strftime("%Y-%m-%d"), "test_end": last.strftime("%Y-%m-%d")}
    return {market: fit_auction(*inputs, market, imbalance, settings)[0] for market in AUCTIONS}


def asset_settings(metadata, reference):
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    auction = AuctionAssumptions(**metadata["auction_assumptions"])
    margin = battery.usable_mwh * OVERNIGHT_MARGIN_FRACTION
    bounds = (max(0., battery.initial_soc_mwh - margin), min(battery.usable_mwh, battery.initial_soc_mwh + margin))
    if reference is not None and (
            not np.isclose(reference["opening_mwh"].iat[0], battery.initial_soc_mwh, atol=1e-6, rtol=0)
            or not np.isclose(reference["closing_mwh"].iat[-1], battery.target_soc_mwh, atol=1e-6, rtol=0)
            or not reference["closing_mwh"].between(bounds[0] - 1e-6, bounds[1] + 1e-6).all()):
        raise ValueError("Match the reference overnight range and opening and final charge")
    return battery, costs, auction, bounds


def auction_paths(market, timeline, schedule, anchor, estimates, depth, paths):
    return estimates[:, 4][None, :] if market == Market.IDA2 else paths


def replay_contract(metadata, hashes, bounds, markets):
    return {"markets": [Market.DAY_AHEAD, *markets], "overnight_bounds_mwh": list(bounds),
            "market_inputs_sha256": hashes, "control_settings": {key: metadata.get(key) for key in CONTROL_SETTINGS}}


def verify_reference(replay_control, reference, contract):
    source = json.loads((replay_control / "replay.json").read_text(encoding="utf-8"))
    expected_days = reference.index.strftime("%Y-%m-%d").tolist()
    if (source.get("dates") != expected_days or FIXED not in source.get("strategies", ())
            or any(source.get(key) != value for key, value in contract.items())):
        raise ValueError("The linked control must match the benchmark's dates, market and asset settings, and archived inputs")


def run_replay(args, metadata, reference, inputs, hashes, imbalance, rows, battery, costs, auction, bounds, solver):
    started = perf_counter()
    markets = args.markets
    dates = pd.DatetimeIndex(rows["date"].unique())
    stages = stages_for_days(inputs, imbalance, metadata, dates[0], dates[-1])
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    forecasts, audits = {}, {}
    gates = (Market.DAY_AHEAD, *markets) if any(name in (UPDATED, SELECTIVE) for name in args.strategies) else (Market.DAY_AHEAD,)
    for market in gates:
        estimates, actual, audit = forward_forecast(inputs, metadata, timeline, as_of=market)
        if not np.isfinite(estimates).all() or not np.allclose(rows["price_eur_mwh"], actual, atol=1e-8, rtol=0):
            raise ValueError("Forward forecasts must match the archived delivery days")
        forecasts[market] = pd.Series(estimates, index=timeline)
        audits[market] = audit
    longer = None
    if THREE_DAY in args.strategies:
        estimates, actual, audit = forward_forecast(inputs, metadata, timeline, lead_days=2)
        if not np.isfinite(estimates).all() or not np.allclose(rows["price_eur_mwh"], actual, atol=1e-8, rtol=0):
            raise ValueError("Third-day forecasts must match the archived delivery days")
        longer = pd.Series(estimates, index=timeline)
        audits["third_delivery_day"] = audit
    print("Prepared price forecasts for the requested delivery days", flush=True)
    da_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + auction.final_import_fee_eur_mwh)
    history = recovery_history(imbalance, inputs[0]) if args.inventory_rules else None
    closing = dict.fromkeys(args.strategies, battery.initial_soc_mwh)
    days = list(rows.groupby("date", sort=True))
    data, marks = [], []
    for i, (day, opening) in enumerate(days):
        opening = opening.reset_index(drop=True)
        timeline = pd.DatetimeIndex(opening["delivery_utc"])
        hours = opening["duration_minutes"].to_numpy() / 60.
        current = opening["q50"].to_numpy()
        day_duration, day_prices, overnight_bound = hours, current, None
        third_day_plan = None
        continuations = {}
        shift = 0.
        if i + 1 < len(days):
            following = days[i + 1][1]
            following_times = pd.DatetimeIndex(following["delivery_utc"])
            following_hours = following["duration_minutes"].to_numpy() / 60.
            shift = float(np.median(current) - np.median(forecasts[Market.DAY_AHEAD].loc[timeline]))
            prices = forecasts[Market.DAY_AHEAD].loc[following_times].to_numpy() + shift
            day_duration, day_prices = np.r_[hours, following_hours], np.r_[current, prices]
            overnight_bound = (len(hours) - 1, *bounds)
            continuations = {market: AuctionContinuation(bounds, following_hours,
                                                        forecasts[market].loc[following_times].to_numpy(),
                                                        battery.target_soc_mwh) for market in markets if market in forecasts}
            if longer is not None and i + 2 < len(days):
                third = days[i + 2][1]
                # Keep both nearer forecasts and align the long-lead forecast to day two.
                third_shift = float(np.median(prices) - np.median(longer.loc[following_times]))
                third_prices = longer.loc[third["delivery_utc"]].to_numpy() + third_shift
                third_hours = third["duration_minutes"].to_numpy() / 60.
                third_day_plan = (np.r_[day_prices, third_prices], np.r_[day_duration, third_hours],
                                  (overnight_bound, (len(day_duration) - 1, *bounds)))
        marks.append({"date": day, "strategy": FIXED,
                      "forward_price_eur_mwh": float(forecasts[Market.DAY_AHEAD].loc[timeline].median()),
                      "second_day_level_correction_eur_mwh": shift})
        opportunities = {market: {item.period: item for item in auction_opportunities(
            stages[market][day], timeline, battery, auction)} for market in markets}
        for name in closing:
            revisions = continuations if name in (UPDATED, SELECTIVE) else None
            if name == SELECTIVE:
                revisions = {market: replace(forecast, revision_buffer_eur=args.revision_buffer_eur)
                             for market, forecast in continuations.items()}
            pre_auction = replace(battery, initial_soc_mwh=closing[name], terminal_soc_mwh=battery.target_soc_mwh)
            horizon = third_day_plan if name == THREE_DAY and third_day_plan is not None else (day_prices, day_duration, overnight_bound)
            prices, durations, midnights = horizon
            plan = solve_dispatch(prices, durations, pre_auction, da_costs, solver, interim_soc_bounds=midnights)
            target = float(np.clip(plan.soc_mwh[len(hours) - 1], *bounds))
            asset = replace(pre_auction, terminal_soc_mwh=target)
            scheduled = opening.assign(imported_mwh=plan.imported_mwh[:len(hours)], exported_mwh=plan.exported_mwh[:len(hours)])
            economics = None
            if name == INVENTORY_RULE:
                rates = directional_rates(history, day, timeline, scheduled["price_eur_mwh"].to_numpy(), asset, costs)
                economics = inventory_policy(timeline, args.inventory_rules, rates)
            replay, _ = replay_day(scheduled, day, stages, {}, np.zeros(2), asset, costs, auction, auction, solver,
                                   metadata["risk_weight"], TOLERANCE_MWH, None, 0., eligible_auctions=markets,
                                   auction_scenario_policy=auction_paths, auction_economics_policy=economics,
                                   auction_continuations=revisions)
            final_target = float(replay["closing_target_mwh"].iat[0]) if revisions is not None else target
            closing[name] = float(replay["soc_mwh"].iat[-1])
            verify_dispatch(replay, day, opportunities, replace(asset, terminal_soc_mwh=final_target), eligible_auctions=markets)
            recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            if not np.isclose(closing[name], final_target, atol=1e-6, rtol=0) or replay["deviation_mwh"].iloc[:recovery].abs().gt(1e-7).any():
                raise RuntimeError(f"{day:%Y-%m-%d}: unable to reach the approved overnight target")
            pnl = float(replay["net_eur"].sum())
            if name == FIXED and reference is not None and (abs(pnl - reference.at[day, "net_eur"]) >= .02
                                  or abs(target - reference.at[day, "closing_mwh"]) >= 1e-6):
                raise RuntimeError(f"{day:%Y-%m-%d}: the fixed-target strategy differs from the saved replay")
            data.append({"date": day.date().isoformat(), "strategy": name, "net_eur": pnl,
                         "opening_soc_mwh": pre_auction.initial_soc_mwh, "closing_soc_mwh": closing[name],
                         "da_target_mwh": target,
                         "ida2_target_mwh": replay["ida2_target_soc_mwh"].iat[0] if "ida2_target_soc_mwh" in replay else target,
                         "ida3_target_mwh": final_target,
                         "recovery_mwh": float(replay["deviation_mwh"].abs().sum()),
                         "imbalance_eur": float(replay["imbalance_eur"].sum()),
                         **{f"{market.lower()}_filled_mwh": float(replay[f"{market.lower()}_filled_mwh"].abs().sum())
                            for market in markets}})
        if (i + 1) % 10 == 0 or i + 1 == len(days):
            print(f"Replayed {i + 1}/{len(days)} delivery days through {day:%Y-%m-%d}", flush=True)
    if any(abs(value - battery.target_soc_mwh) >= 1e-6 for value in closing.values()):
        raise RuntimeError("All strategies must finish at the same battery charge")
    daily = value_overnight_inventory(pd.DataFrame(data), pd.DataFrame(marks), battery, costs, carry_policy=FIXED)
    report = {**replay_contract(metadata, hashes, bounds, markets), "dates": dates.strftime("%Y-%m-%d").tolist(),
              "forward_forecasts": audits, "solver": solver[0], "strategies": args.strategies,
              "revision_buffer_eur": args.revision_buffer_eur, "runtime_seconds": perf_counter() - started}
    if args.inventory_rules:
        report["inventory_rule"] = {"name": args.auction_inventory_rule[1], "markets": args.inventory_rules}
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "replay.json", json.dumps(report, indent=2, allow_nan=False).encode())


def run_benchmark(args, metadata, reference, inputs, hashes, imbalance, rows, battery, costs, auction, bounds, solver):
    started = perf_counter()
    contract = replay_contract(metadata, hashes, bounds, args.markets)
    if args.replay_control is not None:
        verify_reference(args.replay_control, reference, contract)
    first, last = (pd.Timestamp(day) for day in args.benchmark)
    if not reference.index[0] <= first <= last <= reference.index[-1]:
        raise ValueError("The benchmark block must fall within the saved replay")
    stages = stages_for_days(inputs, imbalance, metadata, first, last)
    days = []
    for day, schedule in rows.loc[rows["date"].between(first, last)].groupby("date", sort=True):
        timeline = pd.DatetimeIndex(schedule["delivery_utc"])
        prices, up, down = schedule[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
        batches = []
        can_revise = args.replay_control is None and day < reference.index[-1]
        for market in args.markets:
            stage = stages[market][day]
            if stage[2] is None:
                continue
            offers = auction_opportunities(stage, timeline, battery, auction)
            if offers or can_revise:
                issued = stage[0]["ida_published_at"]
                batches.append(TradingBatch(stage[0]["gate"].iat[0], offers, market.value,
                                            issued.max() if issued.notna().all() else pd.NaT))
        recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
        known = reference.loc[day]
        days.append(DeliveryDay(day, prices, up, down, tuple(batches), recovery,
                                known["opening_mwh"], known["closing_mwh"], known["net_eur"],
                                bounds if can_revise else None))
    shift = pd.Timedelta(days=1)
    first_mark = None
    last_mark = None
    if first > reference.index[0]:
        first_mark = float(np.median(days[0].prices[:16])) * battery.discharge_efficiency
    if last < reference.index[-1]:
        next_prices = rows.loc[rows["date"].eq(last + shift), "price_eur_mwh"].to_numpy()
        last_mark = float(np.median(next_prices[:16])) * battery.discharge_efficiency
    solver[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.time_limit
    blocks = compare(days, args.block_days, bounds, battery, costs, auction.final_import_fee_eur_mwh, TOLERANCE_MWH, solver,
                     opening_mark=first_mark, closing_mark=last_mark)
    report = {**contract, "first": days[0].date.date().isoformat(), "last": days[-1].date.date().isoformat(),
              "bounds_mwh": bounds, "block_days": args.block_days, "fixed_overnight_target": args.replay_control is not None,
              "time_limit_seconds": args.time_limit, "solver": solver[0], "runtime_seconds": perf_counter() - started}
    atomic_write(args.output / "blocks.csv", blocks.to_csv(index=False).encode())
    atomic_write(args.output / "benchmark.json", json.dumps(report, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    timeline = parser.add_mutually_exclusive_group(required=True)
    timeline.add_argument("--reference", type=Path)
    timeline.add_argument("--replay-control", type=Path)
    timeline.add_argument("--replay-window", nargs=2, metavar=("FIRST", "LAST"))
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--benchmark", nargs=2, metavar=("FIRST", "LAST"))
    parser.add_argument("--block-days", type=int, default=2)
    parser.add_argument("--time-limit", type=float, default=4.)
    parser.add_argument("--strategies", choices=(FIXED, UPDATED, SELECTIVE, THREE_DAY), nargs="+")
    parser.add_argument("--revision-buffer-eur", type=float)
    parser.add_argument("--auction-inventory-rule", nargs=2, metavar=("FILE", "NAME"))
    parser.add_argument("--include-ida1", action="store_true")
    args = parser.parse_args()
    if args.block_days < 1 or not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("Use a positive block size and time limit")
    if args.benchmark and ((args.reference is None and args.replay_control is None) or args.strategies or args.revision_buffer_eur is not None
                           or args.auction_inventory_rule):
        parser.error("The benchmark requires a saved control and a replay-free configuration")
    if args.replay_control is not None and not args.benchmark:
        parser.error("Use --replay-control with --benchmark")
    if args.include_ida1 and args.benchmark and args.replay_control is None:
        parser.error("Use a four-market --replay-control with --include-ida1 for benchmarking")
    args.markets = AUCTIONS if args.include_ida1 else MARKETS
    if args.strategies is None:
        args.strategies = [FIXED, UPDATED] if args.revision_buffer_eur is None else [FIXED, UPDATED, SELECTIVE]
    if len(args.strategies) != len(set(args.strategies)):
        parser.error("Choose distinct replay strategies")
    buffer = args.revision_buffer_eur
    if ((SELECTIVE in args.strategies) != (buffer is not None)
            or (buffer is not None and (not np.isfinite(buffer) or buffer <= 0))):
        parser.error("Supply a positive --revision-buffer-eur for selective target updates")
    args.inventory_rules = None
    if args.auction_inventory_rule:
        path, name = args.auction_inventory_rule
        try:
            rules = json.loads(Path(path).read_text(encoding="utf-8"))
            args.inventory_rules = rules[name]
            check_inventory_rules(args.inventory_rules)
        except (OSError, KeyError, ValueError, TypeError, AttributeError) as error:
            parser.error(f"Cannot load inventory rule {name!r}: {error}")
        args.strategies.append(INVENTORY_RULE)
    metadata, reference, inputs, hashes, imbalance, rows = baseline_rows(args)
    battery, costs, auction, bounds = asset_settings(metadata, reference)
    run = run_benchmark if args.benchmark else run_replay
    run(args, metadata, reference, inputs, hashes, imbalance, rows, battery, costs, auction, bounds, make_solver(args.solver))


if __name__ == "__main__":
    main()
