"""Test adding early IDA2 cycles while retaining all or half of the existing bids."""

import argparse
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study
from bess_optimizer.auction_lsmc import recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import shrink_bids
from bess_optimizer.auction_validation import write_json
from bess_optimizer.five_market_benchmark import submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits, clear_bids
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, HISTORICAL_END, PRIMARY_DATES, linked_benchmark
from experiments.auction_timing_confidence import read_control, score, target_checks
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START, replay_cases
from experiments.ida2_market_prints import earlier_prints
from experiments.ida2_move_execution import HISTORY_START, prepare_paths
from experiments.ida2_paired_cycles import candidate_pairs, known_paths, pair_shortlist, safe_leg_caps
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import cash_under_prices, code_fingerprint as risk_fingerprint, risk_adjusted_gain, settlement_exposure


FORECAST, PROBE = "early_pair_additions", "early_pair_additions_with_known_ida2"
POLICIES = (FORECAST, PROBE)
EARLY_CUTOFF = 80
RETAIN = (.5, 1.)


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + risk_fingerprint().encode()).hexdigest()


def spare_caps(position, offered, submitted, battery, recovery):
    """Find space for another order while protecting every fill of bids we keep."""
    buys_only = position + np.minimum(offered, 0.) / 4.
    sells_only = position + np.maximum(offered, 0.) / 4.
    buy, _ = safe_leg_caps(buys_only, submitted, battery, recovery)
    _, sell = safe_leg_caps(sells_only, submitted, battery, recovery)
    return np.where(offered == 0., np.stack((buy, sell)), 0.)


def diagnostic_room(study, examples, teacher):
    fixed = pd.read_csv(examples, parse_dates=["date", "delivery_utc"])
    labels = pd.read_csv(teacher, usecols=["date", "delivery_utc", "target_ida2_mwh"], parse_dates=["date", "delivery_utc"])
    if not labels["date"].between(START, DESIGN_END).all():
        raise ValueError("Compare only March–April hindsight examples")
    aligned = fixed.merge(labels, on=["date", "delivery_utc"], validate="one_to_one")
    records = []
    for day, rows in aligned.groupby("date", sort=True):
        stage, _, (depth, _, _) = study.stages[ROOT][day]
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        if not timeline.equals(stage.index):
            raise ValueError("The IDA2 schedule and hindsight examples must cover the same chronological quarters")
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])
        existing, position = rows["current_bid_mw"].to_numpy(), rows["pre_gate_position_mwh"].to_numpy()
        room = spare_caps(position, existing, np.asarray(submitted_caps(depth, battery, study.auction)) / 4.,
                          battery, recovery_index(timeline))
        hindsight = rows["target_ida2_mwh"].to_numpy()
        wanted = (stage["quarter"].to_numpy() < EARLY_CUTOFF) & (existing == 0.) & (hindsight != 0.)
        side = np.sign(hindsight[wanted])
        caps = np.where(side > 0., room[1, wanted], room[0, wanted])
        quote = np.where(side > 0., rows["bid_sell_limit_eur_mwh"].to_numpy()[wanted], rows["bid_buy_limit_eur_mwh"].to_numpy()[wanted])
        outcome = stage.loc[wanted]
        price = outcome["ida_price"].where(outcome["ida_status"].eq("cleared") & outcome["ida_published_at"].notna()).to_numpy()
        supported = clear_bids(side * caps * 4., quote, price, outcome["ida_buy_volume"].to_numpy(),
                               outcome["ida_sell_volume"].to_numpy(), .25, study.auction)
        observed = np.minimum(np.abs(hindsight[wanted]), np.abs(supported))
        records.extend({"date": day.strftime("%Y-%m-%d"), "delivery_utc": time, "hindsight_mwh": float(signed),
                        "individually_supported_mwh": float(mwh)}
                       for time, signed, mwh in zip(timeline[wanted], hindsight[wanted], observed, strict=True))
    return pd.DataFrame(records)


def early_pairs(study, delivery, position, battery, stage, paths, offered, limits):
    rows, quantiles, (depth, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    quarters = rows["quarter"].to_numpy()
    recovery = recovery_index(delivery)
    caps = np.asarray(submitted_caps(depth, battery, study.auction)) / 4.
    quotes = auction_quote_limits(quantiles, study.auction)
    seen = set()
    for fraction in RETAIN:
        base, prices = shrink_bids(offered, limits, np.full(len(offered), fraction))
        room = spare_caps(position, base, caps, battery, recovery)
        buy, sell, amounts = candidate_pairs(position, room, battery, recovery)
        keep = (quarters[buy] < EARLY_CUTOFF) | (quarters[sell] < EARLY_CUTOFF)
        buy, sell, amounts = buy[keep], sell[keep], amounts[keep]
        if not len(buy):
            continue
        fills, _ = project_joint_fills(ROOT, np.arange(len(delivery)), base, prices, paths, study.costs, study.auction)
        expected = position + fills.mean(axis=0)
        shortlist = pair_shortlist(study, expected, battery, (buy, sell, amounts), quotes, paths, anchor, premium)
        for i in shortlist:
            proposed, limit = base.copy(), prices.copy()
            proposed[[buy[i], sell[i]]] = np.array([-4., 4.]) * amounts[i]
            limit[[buy[i], sell[i]]] = quotes[0][buy[i]], quotes[1][sell[i]]
            key = proposed.tobytes()
            if key not in seen and robust_portfolio(position, proposed, battery, recovery):
                seen.add(key)
                yield proposed, limit, fraction, int(quarters[buy[i]]), int(quarters[sell[i]])


def choose_pair(study, delivery, position, battery, stage, future, paths, pool, offered, limits):
    if not delivery.equals(stage[0].index):
        raise ValueError("IDA2 orders must align with the fixed charge plan")
    recovery = recovery_index(delivery)
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()[recovery:]
    up, down = anchor[None, :] - premium[1], anchor[None, :] + premium[0]
    inputs = study, position, battery, recovery, stage, future, paths, pool
    cache = {}
    base_cash, base_adjust = settlement_exposure(*inputs, offered, limits, cache)
    baseline = cash_under_prices(base_cash, base_adjust, up, down)
    base_recovery = float(np.abs(base_adjust).sum(axis=1).mean())
    best, choice = MIN_GAIN_EUR, (offered, limits)
    audit = {"choice": "current", "scored_pairs": 0, "forecast_gain_eur": 0.,
             "reference_recovery_mwh": base_recovery, "selected_recovery_mwh": base_recovery}
    for proposed, quote, retained, buy, sell in early_pairs(study, delivery, position, battery, stage, paths[ROOT], offered, limits):
        cash, adjust = settlement_exposure(*inputs, proposed, quote, cache)
        recovery_mwh = float(np.abs(adjust).sum(axis=1).mean())
        audit["scored_pairs"] += 1
        gain = cash_under_prices(cash, adjust, up, down) - baseline
        value = risk_adjusted_gain(gain, np.ones(1), study.settings["risk_weight"])
        if value > best and recovery_mwh <= base_recovery + MAX_EXTRA_RECOVERY_MWH:
            best, choice = value, (proposed, quote)
            audit.update(choice="add_pair", retained_original_fraction=retained, buy_quarter=buy, sell_quarter=sell,
                         forecast_gain_eur=value, selected_recovery_mwh=recovery_mwh)
    return choice, audit


def run(args):
    development = (args.start, args.end) == (START, DESIGN_END)
    settings = {"development_dates": [START, DESIGN_END], "policies": list(args.policies), "paths": PATHS,
                "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH, "minimum_gain_eur": MIN_GAIN_EUR,
                "scenario_history_start": HISTORY_START, "early_cutoff_quarter": EARLY_CUTOFF,
                "retained_bid_fractions": list(RETAIN), "code_sha256": code_fingerprint(),
                "print_archive_sha256": [fingerprint(p) for p in args.print_archives]}
    if not development:
        if not (DESIGN_END < args.start <= args.end <= HISTORICAL_END and args.selection and args.benchmark
                and PROBE not in args.policies and args.teacher is None and args.examples is None
                and read_json(args.selection) == settings):
            raise ValueError("Later replays require a frozen forecast rule and the linked historical benchmark")
    if bool(args.teacher) != bool(args.examples):
        raise ValueError("Supply both matched ledgers for the early opportunity diagnostic")
    study = load_study(args)
    known = read_control(study, args.control_replay)
    scenario_study = replace(study, dates=pd.date_range(START, study.dates[-1]))
    history, forwards, history_audit = recourse_inputs(scenario_study)
    tape, tape_audit = earlier_prints(study, args.print_archives)
    room_audit = None
    if args.teacher:
        room = diagnostic_room(study, args.examples, args.teacher)
        atomic_write(args.output / "early_quote_room.csv", room.to_csv(index=False).encode())
        room_audit = {"quarters": len(room), "days": int(room["date"].nunique()),
                      "hindsight_mwh": float(room["hindsight_mwh"].abs().sum()),
                      "individually_supported_mwh": float(room["individually_supported_mwh"].sum()),
                      "examples_sha256": fingerprint(args.examples), "teacher_sha256": fingerprint(args.teacher)}
        print(room_audit, flush=True)
    decisions, prepared = [], {}

    def options(policy, day, _i, stage):
        future, snapshot = forwards.get(day), tape.get(day, {}).get("wide")
        if stage[2] is None or future is None or future[2] is None or snapshot is None:
            return {"auction_scenario_policy": auction_paths}
        gate = stage[0]["gate"].iat[0]
        if "ida2_known_spread" in future[0] or not future[0]["gate"].eq(gate).all():
            raise ValueError("Both forecasts must be available before IDA2")
        if day not in prepared:
            prepared[day] = prepare_paths(history, stage, future, snapshot)
        joint = prepared[day]
        if joint is None:
            return {"auction_scenario_policy": auction_paths}
        paths, pool, _, _ = joint
        if policy == PROBE:
            observed = known_paths(stage)
            if observed is None or stage[0]["ida_published_at"].isna().any():
                return {"auction_scenario_policy": auction_paths}
            paths = {**paths, ROOT: AuctionScenarios(np.repeat(observed.prices, PATHS, axis=0),
                                                      np.repeat(observed.opposing_volume_mw, PATHS, axis=0))}
        target = study.control.loc[day]
        battery = replace(study.battery, initial_soc_mwh=target["opening_soc_mwh"], terminal_soc_mwh=target["closing_soc_mwh"])

        def review(_market, delivery, position, offered, limits):
            revised, audit = choose_pair(study, delivery, position, battery, stage, future, paths, pool, offered, limits)
            decisions.append({"date": day.strftime("%Y-%m-%d"), "policy": policy, **audit})
            return revised

        return {"auction_scenario_policy": auction_paths, "auction_order_policies": {ROOT: review}}

    daily, audit = replay_cases(study, known, args.policies, options)
    bounds = linked_benchmark(args.benchmark, study, daily) if args.benchmark else None
    metrics = score(daily, bounds)
    write_json(args.output / "summary.json", {**study.contract, "dates": [args.start, args.end], "days": len(study.dates),
               "perfect_foresight_eur": bounds, "results": metrics, "selection": settings, "early_quote_room": room_audit,
               "uses_unavailable_ida2_results": PROBE in args.policies,
               "targets": {p: target_checks(metrics[p]) for p in args.policies} if (args.start, args.end) == PRIMARY_DATES else {}})
    write_json(args.output / "forecasts.json", {**audit, "joint_history": history_audit, "earlier_trade_cutoffs": tape_audit})
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "decisions.csv", pd.DataFrame(decisions).to_csv(index=False).encode())
    for policy in args.policies:
        result = metrics[policy]
        print(f"{policy}: {result['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {result['worst_days_change_vs_fixed_eur']:+.2f} EUR")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in (*MARKET_INPUT_DEFAULTS, "selection", "benchmark", "examples", "teacher"):
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--start", default=START)
    parser.add_argument("--end", default=DESIGN_END)
    parser.add_argument("--print-archives", type=Path, nargs="+", required=True)
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=list(POLICIES))
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
