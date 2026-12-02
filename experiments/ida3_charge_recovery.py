"""Review final-auction bids against the modeled cost of ordinary recovery."""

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
from bess_optimizer.auction_scenario_paths import collect_history, gate_market_forecast, project_joint_fills
from bess_optimizer.auction_stack import make_auction_stages, prepare_auction_forecast
from bess_optimizer.auction_validation import policy_fingerprint, write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import LOT_MWH, submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from bess_optimizer.reserve_commitment import charge_change
from experiments.auction_timing_carry import PRIMARY_DATES, linked_benchmark, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control, score, target_checks
from experiments.ida2_charge_sale_holdout import DEVELOPMENT, STRESS_WINDOWS
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_paired_cycles import net_for_charge, physical_cost, safe_leg_caps
from experiments.ida2_recovery_risk import risk_adjusted_gain, spread_library
from experiments.ida2_recovery_search import ordinary_delivery
from experiments.ida2_recovery_signal import SETTLEMENT, published_context


MARKET = Market.IDA3
POLICY = "ida3_recovery_cost_review"
LOOKBACK_DAYS, LABEL_DELAY_DAYS, MIN_DAYS = 56, 7, 15
DECAY_DAYS = 28.
FRACTIONS = (.5, 1.)
MIN_GAIN_EUR = 2.


def frozen_settings(solver):
    source = Path(__file__)
    dependencies = (source, *(source.with_name(name) for name in (
        "ida2_recovery_search.py", "ida2_recovery_risk.py", "ida2_recovery_signal.py", "ida2_paired_cycles.py",
        "ida2_dispatch_study.py", "auction_timing_carry.py", "auction_timing_confidence.py",
    )))
    content = "\0".join([policy_fingerprint(), *(path.read_text(encoding="utf-8") for path in dependencies)])
    return {"market": MARKET.value, "policy": POLICY, "development_dates": list(DEVELOPMENT), "solver": solver,
            "max_history_days": LOOKBACK_DAYS, "minimum_history_days": MIN_DAYS, "label_delay_days": LABEL_DELAY_DAYS,
            "recency_decay_days": DECAY_DAYS, "recovery_fractions": list(FRACTIONS), "minimum_gain_eur": MIN_GAIN_EUR,
            "code_sha256": sha256(content.encode()).hexdigest()}


def historical_paths(day, stage, dates, history, spreads, quarters, anchor):
    gate = stage[0]["gate"].iat[0]
    eligible = ((dates >= day - pd.Timedelta(days=LOOKBACK_DAYS)) & (dates < day - pd.Timedelta(days=LABEL_DELAY_DAYS))
                & (history.available_at < gate) & dates.isin(spreads.index))
    days = dates[eligible]
    if len(days) < MIN_DAYS:
        return None
    keys = pd.MultiIndex.from_product([SETTLEMENT, quarters])
    prices = spreads.reindex(index=days, columns=keys).to_numpy().reshape(len(days), len(SETTLEMENT), len(quarters))
    if not np.isfinite(prices).all():
        raise ValueError("a historical price path is missing a recovery quarter")
    weights = np.exp(-(day - days).days.to_numpy() / DECAY_DAYS)
    market = gate_market_forecast(stage)
    ranks = history.ranks[MARKET][eligible][:, market.quarter]
    projected = np.column_stack([np.interp(rank, market.probabilities, quantiles)
                                 for rank, quantiles in zip(ranks.T, market.prices, strict=True)])
    depth = history.opposing_volume_ratios[MARKET][eligible][:, market.quarter, :] * market.opposing_volume_mw
    if not np.isfinite(projected).all() or not np.isfinite(depth).all():
        raise ValueError("a historical path is missing a forecast price or depth")
    return AuctionScenarios(projected, depth), prices + anchor, weights / weights.sum(), days


def recovery_candidates(position, offered, locations, cap, battery, recovery):
    yield "skip", np.zeros_like(offered)
    yield "trim_half", np.trunc(offered * 5. + np.sign(offered) * 1e-8) / 10.
    increments = charge_change(position, battery)
    gap = battery.target_soc_mwh - battery.initial_soc_mwh - increments.sum()
    buy = gap > 0.
    room = safe_leg_caps(position, cap, battery, recovery)[0 if buy else 1]
    change = np.abs(net_for_charge(increments + gap, battery) - position)
    for level in FRACTIONS:
        for t in locations:
            magnitude = min(room[t], level * change[t])
            lots = int(np.floor(magnitude / LOT_MWH + 1e-8))
            if lots > 0:
                proposal = np.zeros_like(offered)
                proposal[t] = (-4. if buy else 4.) * LOT_MWH * lots
                yield "restore_charge" if buy else "release_surplus", proposal


def scenario_cash(study, position, battery, recovery, locations, draws, imbalance, offered, limits):
    fills, auction_cash = project_joint_fills(MARKET, locations, offered, limits, draws, study.costs, study.auction)
    scheduled = position + fills
    delivered = ordinary_delivery(scheduled, battery, recovery)
    adjustment = delivered[:, recovery:] - scheduled[:, recovery:]
    mark = np.where(adjustment > 0., imbalance[:, 0], imbalance[:, 1])
    fees = physical_cost(delivered, study.costs, 0.)
    fees += study.auction.final_import_fee_eur_mwh * np.maximum(0., -scheduled)
    cash = auction_cash + (adjustment * mark).sum(axis=1) - fees.sum(axis=1)
    return cash, np.abs(adjustment).sum(axis=1)


def review_orders(study, day, timeline, position, battery, stage, history, spreads, offered, limits):
    rows, quantiles, (volume, _, _) = stage
    locations = timeline.get_indexer(rows.index)
    if (locations < 0).any():
        raise ValueError("IDA3 must use quarters in the confirmed charge plan")
    recovery = recovery_index(timeline)
    recovery_rows = rows.index.get_indexer(timeline[recovery:])
    if not len(recovery_rows) or (recovery_rows < 0).any():
        raise ValueError("IDA3 forecasts must cover the approved recovery quarters")
    quarters = rows["quarter"].to_numpy()[recovery_rows]
    anchor = rows["da_price"].to_numpy()[recovery_rows]
    scenarios = historical_paths(day, stage, *history, spreads, quarters, anchor)
    if scenarios is None:
        return (offered, limits), {"choice": "insufficient_history"}
    draws, imbalance, weights, days = scenarios
    quote_buy, quote_sell = auction_quote_limits(quantiles, study.auction)
    quotes = np.full((2, len(timeline)), np.nan)
    quotes[:, locations] = quote_buy, quote_sell
    capacity = np.zeros((2, len(timeline)))
    capacity[:, locations] = submitted_caps(volume, battery, study.auction) / 4.

    base, base_recovery = scenario_cash(study, position, battery, recovery, locations, draws, imbalance, offered, limits)
    audit = {"choice": "keep", "paths": len(days), "latest_history": days[-1].date().isoformat(),
             "expected_gain_eur": 0., "expected_recovery_before_mwh": float(base_recovery @ weights),
             "expected_recovery_after_mwh": float(base_recovery @ weights)}
    best = offered, limits
    best_score = MIN_GAIN_EUR
    seen = {tuple(np.rint(offered * 10.).astype(int))}
    for choice, proposal in recovery_candidates(position, offered, locations, capacity, battery, recovery):
        key = tuple(np.rint(proposal * 10.).astype(int))
        if key in seen or not robust_portfolio(position, proposal, battery, recovery):
            continue
        seen.add(key)
        prices = np.where(proposal > 0., quotes[1], np.where(proposal < 0., quotes[0], np.nan))
        cash, remaining = scenario_cash(study, position, battery, recovery, locations, draws, imbalance, proposal, prices)
        gain = cash - base
        value = risk_adjusted_gain(gain[None, :], weights, study.settings["risk_weight"])
        if value > best_score:
            best, best_score = (proposal, prices), value
            audit.update(choice=choice, expected_gain_eur=float(gain @ weights), risk_adjusted_gain_eur=value,
                         expected_recovery_after_mwh=float(remaining @ weights))
    return best, {**audit, "candidates": len(seen) - 1}


def run(args):
    window = args.start, args.end
    settings = frozen_settings(args.solver)
    if window == DEVELOPMENT:
        if args.benchmark is not None:
            raise ValueError("Use the development replay to freeze the initial rule")
    elif (window not in (PRIMARY_DATES, *STRESS_WINDOWS) or args.benchmark is None or args.selection is None
          or read_json(args.selection)["settings"] != settings):
        raise ValueError("Supply the frozen development rule and the matched benchmark for the registered window")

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
        decision = {"date": date, "choice": "gate_unavailable"}

        def review(_market, delivery, position, offered, limits):
            proposals, audit = review_orders(study, day, delivery, position, battery, stage, history, spreads, offered, limits)
            decision.update(audit)
            decision["changed_quarters"] = int(np.count_nonzero(proposals[0] != offered))
            return proposals

        result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={MARKET: review})
        opportunity = market_opportunities(study, day, schedule, battery)
        execution = verify_auction_execution(study, day, schedule, result, battery, opportunity)
        reference = result
        if decision.get("changed_quarters", 0):
            reference = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
            np.testing.assert_allclose(reference[["da_trade_eur", *earlier]], result[["da_trade_eur", *earlier]],
                                       atol=1e-7, rtol=0., equal_nan=True)
        np.testing.assert_allclose(reference["net_eur"].sum(), fixed.at[date, "net_eur"], atol=.02, rtol=0.)
        profit = float(result["net_eur"].sum())
        decisions.append({**decision, "realized_gain_eur": profit - float(reference["net_eur"].sum())})
        records.append({"date": date, "policy": POLICY, "net_eur": profit, **execution,
                        "net_with_inventory_eur": profit + study.control.at[day, "inventory_value_change_eur"],
                        "opening_soc_mwh": battery.initial_soc_mwh, "closing_soc_mwh": result["soc_mwh"].iat[-1],
                        "recovery_mwh": result["deviation_mwh"].abs().sum(),
                        "ida2_filled_mwh": result["ida2_filled_mwh"].abs().sum(), "ida3_filled_mwh": result["ida3_filled_mwh"].abs().sum()})
        if i % 14 == 0 or day == study.dates[-1]:
            print(f"Checked the final auction through {date}", flush=True)

    daily = pd.concat([control, pd.DataFrame(records)], ignore_index=True).sort_values(["date", "policy"])
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": list(window), "days": len(study.dates),
               "settings": settings, "perfect_foresight_eur": bounds, "results": metrics,
               "targets": target_checks(metrics[POLICY]) if window == PRIMARY_DATES else {},
               "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"),
               "forecast_audit": {**audits, "ida3_history": prepared[-1]["published_history"]}})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    if window == DEVELOPMENT and args.selection is not None:
        write_json(args.selection, {"settings": settings, "development": metrics[POLICY]})
    row = metrics[POLICY]
    print(f"Net gain {row['gain_vs_fixed_eur']:+.2f} EUR, weakest days {row['worst_days_change_vs_fixed_eur']:+.2f} EUR")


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
