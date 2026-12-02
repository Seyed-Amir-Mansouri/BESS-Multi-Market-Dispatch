"""Test adding a charge-matched buy and sale to the ordinary IDA3 orders."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import collect_history
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import PRIMARY_DATES, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_charge_sale_holdout import DEVELOPMENT, STRESS_WINDOWS
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_early_additions import spare_caps
from experiments.ida2_paired_cycles import candidate_pairs
from experiments.ida2_recovery_risk import risk_adjusted_gain, spread_library
from experiments.ida2_recovery_signal import published_context
from experiments.ida3_charge_recovery import LOOKBACK_DAYS, MARKET, MIN_GAIN_EUR, frozen_settings, historical_paths, scenario_cash


POLICY = "ida3_paired_trades"


def settings_for(solver):
    source = Path(__file__)
    inherited = frozen_settings(solver)
    code = "\0".join([inherited["code_sha256"], source.read_text(encoding="utf-8"),
                      source.with_name("ida2_early_additions.py").read_text(encoding="utf-8")])
    return {**inherited, "policy": POLICY, "pair_sizes": [.5, 1.], "code_sha256": sha256(code.encode()).hexdigest()}


def paired_orders(position, offered, locations, capacities, battery, recovery):
    submitted = np.zeros((2, len(position)))
    submitted[:, locations] = capacities
    room = spare_caps(position, offered, submitted, battery, recovery)
    buy, sell, volume = candidate_pairs(position, room, battery, recovery)
    offers = np.column_stack((buy, sell, np.rint(volume / LOT_MWH).astype(int)))
    return np.unique(offers, axis=0)


def review_pair(study, day, timeline, position, battery, stage, history, spreads, offered, limits):
    rows, quantiles, (volume, _, _) = stage
    locations = timeline.get_indexer(rows.index)
    recovery = recovery_index(timeline)
    recovery_rows = rows.index.get_indexer(timeline[recovery:])
    if (locations < 0).any() or not len(recovery_rows) or (recovery_rows < 0).any():
        raise ValueError("IDA3 must cover the approved recovery quarters")
    quarters = rows["quarter"].to_numpy()[recovery_rows]
    anchor = rows["da_price"].to_numpy()[recovery_rows]
    scenarios = historical_paths(day, stage, *history, spreads, quarters, anchor)
    best = offered, limits
    if scenarios is None:
        return best, {"choice": "insufficient_history"}
    draws, imbalance, weights, days = scenarios
    audit = {"choice": "keep", "paths": len(days), "latest_history": days[-1].date().isoformat(),
             "feasible_pairs": 0, "scored_pairs": 0}
    capacities = submitted_caps(volume, battery, study.auction) / 4.
    pairs = paired_orders(position, offered, locations, capacities, battery, recovery)
    if not len(pairs):
        return best, audit
    buy, sell, buy_lots, sell_lots = pairs.T
    buy_slots, sell_slots = timeline[locations].get_indexer(timeline[buy]), timeline[locations].get_indexer(timeline[sell])
    if (buy_slots < 0).any() or (sell_slots < 0).any():
        raise ValueError("A paired order is outside IDA3")
    quotes = auction_quote_limits(quantiles, study.auction)
    accepted = []
    for sign, slots, lots, quote in ((-1, buy_slots, buy_lots, quotes[0]), (1, sell_slots, sell_lots, quotes[1])):
        depth = draws.opposing_volume_mw[:, slots]
        fits = clear_bids(sign * lots / 10., quote[slots], draws.prices[:, slots], depth[..., 1], depth[..., 0], .25, study.auction)
        accepted.append(fits != 0.)
    both = accepted[0] & accepted[1]
    single = accepted[0] ^ accepted[1]
    audit["feasible_pairs"] = len(pairs)
    base, base_recovery = scenario_cash(study, position, battery, recovery, locations, draws, imbalance, offered, limits)
    value = MIN_GAIN_EUR
    for i in np.flatnonzero(both.any(axis=0)):
        proposal, price = offered.copy(), limits.copy()
        proposal[[buy[i], sell[i]]] = np.array([-buy_lots[i], sell_lots[i]]) / 10.
        price[[buy[i], sell[i]]] = quotes[0][buy_slots[i]], quotes[1][sell_slots[i]]
        if not robust_portfolio(position, proposal, battery, recovery):
            continue
        audit["scored_pairs"] += 1
        cash, remaining = scenario_cash(study, position, battery, recovery, locations, draws, imbalance, proposal, price)
        gain = cash - base
        utility = risk_adjusted_gain(gain[None, :], weights, study.settings["risk_weight"])
        if utility > value:
            best, value = (proposal, price), utility
            one_leg = single[:, i]
            audit.update(choice="pair", buy_index=int(buy[i]), sell_index=int(sell[i]),
                         buy_delivery_utc=timeline[buy[i]].isoformat(), sell_delivery_utc=timeline[sell[i]].isoformat(),
                         buy_mw=-float(proposal[buy[i]]), sell_mw=float(proposal[sell[i]]),
                         probability_both=float(both[:, i] @ weights), probability_one=float(one_leg @ weights),
                         expected_gain_eur=float(gain @ weights), risk_adjusted_gain_eur=utility,
                         worst_one_leg_gain_eur=float(gain[one_leg].min()) if one_leg.any() else None,
                         added_recovery_mwh=float((remaining - base_recovery) @ weights))
    return best, audit


def run(args):
    window = args.start, args.end
    settings = settings_for(args.solver)
    if window == DEVELOPMENT:
        if args.benchmark is not None:
            raise ValueError("Run development separately")
    elif (window not in (PRIMARY_DATES, *STRESS_WINDOWS) or args.benchmark is None or args.selection is None
          or read_json(args.selection)["settings"] != settings):
        raise ValueError("Use a frozen development selection and the matched benchmark")

    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date")
    history_settings = {**study.settings, "test_start": (study.dates[0] - pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat(),
                        "test_end": args.end}
    prepared = prepare_auction_forecast(*study.market_inputs, MARKET, study.imbalance, history_settings)
    dates, blocks = collect_history(MARKET, {MARKET: make_auction_stages(prepared, 1)})
    history = pd.DatetimeIndex(dates), blocks
    _, panel = published_context(study.market_inputs[0], args.end)
    spreads = spread_library(panel, study.market_inputs[1])
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records, decisions = [], []
    earlier = [f"{m.lower()}_{field}" for m in (Market.IDA1, Market.IDA2)
               for field in ("bid_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur", "revenue_tax_eur")]
    for i, day in enumerate(study.dates):
        date = day.date().isoformat()
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        stage = study.stages[MARKET][day]
        decision = {"date": date, "choice": "gate_unavailable", "realized_pair_fills": 0}

        def review(_market, delivery, position, offered, limits):
            bids, audit = review_pair(study, day, delivery, position, battery, stage, history, spreads, offered, limits)
            decision.update(audit)
            return bids

        result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={MARKET: review})
        opportunity = market_opportunities(study, day, schedule, battery)
        execution = verify_auction_execution(study, day, schedule, result, battery, opportunity)
        reference = result
        if decision["choice"] == "pair":
            reference = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
            np.testing.assert_allclose(reference[["da_trade_eur", *earlier]], result[["da_trade_eur", *earlier]],
                                       atol=1e-7, rtol=0., equal_nan=True)
            locations = [decision["buy_index"], decision["sell_index"]]
            unchanged = ~np.isin(np.arange(len(result)), locations)
            fields = ["ida3_bid_mw", "ida3_limit_eur_mwh", "ida3_filled_mwh"]
            np.testing.assert_allclose(reference.loc[unchanged, fields], result.loc[unchanged, fields],
                                       atol=1e-7, rtol=0., equal_nan=True)
            buy, sell = result["ida3_filled_mwh"].iloc[locations]
            decision.update(realized_pair_fills=int(buy != 0.) + int(sell != 0.), realized_buy_mwh=float(-buy),
                            realized_sell_mwh=float(sell))
        np.testing.assert_allclose(reference["net_eur"].sum(), fixed.at[date, "net_eur"], atol=.02, rtol=0.)
        profit = float(result["net_eur"].sum())
        decisions.append({**decision, "realized_gain_eur": profit - float(reference["net_eur"].sum())})
        records.append({"date": date, "policy": POLICY, "net_eur": profit, **execution,
                        "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                        "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": result["soc_mwh"].iat[-1],
                        "recovery_mwh": result["deviation_mwh"].abs().sum(),
                        "ida2_filled_mwh": result["ida2_filled_mwh"].abs().sum(), "ida3_filled_mwh": result["ida3_filled_mwh"].abs().sum()})
        if i % 14 == 0 or day == study.dates[-1]:
            print(f"Checked IDA3 pairs through {date}", flush=True)

    daily = pd.concat([control, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    result = metrics[POLICY]
    passing = result["positive_months_vs_fixed"] == 2 and result["worst_days_change_vs_fixed_eur"] >= -1e-8
    write_json(args.output / "summary.json", {**study.contract, "dates": list(window), "days": len(study.dates),
               "settings": settings, "perfect_foresight_eur": bounds, "results": metrics,
               "development_passes": passing if window == DEVELOPMENT else None,
               "targets": target_checks(result) if window == PRIMARY_DATES else {},
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"),
               "forecast_audit": {**audits, "ida3_history": prepared[-1]["published_history"]}})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    if passing and window == DEVELOPMENT and args.selection is not None:
        write_json(args.selection, {"settings": settings, "development": result})
    print(f"Net gain {result['gain_vs_fixed_eur']:+.2f} EUR, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("selection", "benchmark", *MARKET_INPUT_DEFAULTS):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--start", default=DEVELOPMENT[0])
    parser.add_argument("--end", default=DEVELOPMENT[1])
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
