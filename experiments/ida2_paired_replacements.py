"""Move an existing IDA2 buy and sale together while keeping the other bids."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_lsmc import draw_paths, recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import submitted_caps
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_early_additions import spare_caps
from experiments.ida2_fill_balance import NEARBY_QUARTERS
from experiments.ida2_paired_cycles import candidate_pairs, known_paths, pair_shortlist
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain, settlement_exposure
from experiments.ida2_value_waterfall import describe_changes


FORECAST, KNOWN_CLEARING = SOURCES = ("paired_replacement", "paired_replacement_with_known_ida2")


def replacement_room(timeline, position, battery, offered, limits, caps, old_buy, old_sale, *, max_shift=NEARBY_QUARTERS):
    retained, retained_limits = offered.copy(), limits.copy()
    retained[[old_buy, old_sale]] = 0.
    retained_limits[[old_buy, old_sale]] = np.nan
    room = spare_caps(position, retained, caps, battery, recovery_index(timeline))
    periods = np.arange(len(timeline))
    clocks = np.array([old_buy, old_sale])[:, None]
    usable = offered == 0.
    if max_shift is not None:
        usable = usable & (np.abs(periods - clocks) <= max_shift)
    original_size = np.abs(offered[[old_buy, old_sale]])[:, None] / 4.
    allowed = np.where(usable, np.minimum(room, original_size), 0.)
    return retained, retained_limits, allowed


def replacement_orders(study, timeline, position, battery, stage, paths, offered, limits, *, all_day=False):
    rows, quantiles, (depth, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    if not timeline.equals(rows.index):
        raise ValueError("IDA2 orders must match the fixed charge plan")
    recovery = recovery_index(timeline)
    caps = np.asarray(submitted_caps(depth, battery, study.auction)) / 4.
    quotes = auction_quote_limits(quantiles, study.auction)
    seen = set()
    idx = np.arange(len(timeline))
    for old_buy in np.flatnonzero(offered < 0.):
        for old_sale in np.flatnonzero(offered > 0.):
            max_shift = None if all_day else NEARBY_QUARTERS
            retained, retained_limits, room = replacement_room(timeline, position, battery, offered, limits, caps,
                                                               old_buy, old_sale, max_shift=max_shift)
            buy, sale, size = candidate_pairs(position, room, battery, recovery)
            if all_day:
                distant = (np.abs(buy - old_buy) > NEARBY_QUARTERS) | (np.abs(sale - old_sale) > NEARBY_QUARTERS)
                buy, sale, size = buy[distant], sale[distant], size[distant]
            if not len(buy):
                continue
            other, _ = project_joint_fills(ROOT, idx, retained, retained_limits, paths, study.costs, study.auction)
            shortlist = pair_shortlist(study, position + other.mean(axis=0), battery, (buy, sale, size), quotes, paths, anchor, premium)
            for i in shortlist:
                proposed, limit = retained.copy(), retained_limits.copy()
                proposed[[buy[i], sale[i]]] = np.array([-4., 4.]) * size[i]
                limit[[buy[i], sale[i]]] = quotes[0][buy[i]], quotes[1][sale[i]]
                key = proposed.tobytes()
                if key in seen:
                    continue
                if not robust_portfolio(position, proposed, battery, recovery):
                    raise ValueError("A paired replacement violates independent partial-fill limits")
                seen.add(key)
                yield proposed, limit


def rank_pairs(study, context, stage, later, paths, pool, *, all_day=False):
    timeline, position, battery = context.timeline, context.committed_mwh, context.battery
    recovery = recovery_index(timeline)
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()[recovery:]
    up, down = anchor[None, :] - premium[1], anchor[None, :] + premium[0]
    original = context.offered, context.limits
    inputs = study, position, battery, recovery, stage, later, paths, pool
    cache = {}
    cash, adjustment = settlement_exposure(*inputs, *original, cache)
    baseline = cash_under_prices(cash, adjustment, up, down)
    permitted = float(np.abs(adjustment).sum(axis=1).mean()) + MAX_EXTRA_RECOVERY_MWH
    ranked = []
    for order, limit in replacement_orders(study, timeline, position, battery, stage, paths[ROOT], *original, all_day=all_day):
        cash, adjustment = settlement_exposure(*inputs, order, limit, cache)
        delta = cash_under_prices(cash, adjustment, up, down) - baseline
        gain = risk_adjusted_gain(delta, np.ones(1), study.settings["risk_weight"])
        expected_recovery = float(np.abs(adjustment).sum(axis=1).mean())
        ranked.append((order, limit, gain, expected_recovery <= permitted, expected_recovery))
    return ranked


def audit_day(study, day, schedule, battery, stage, later, paths, pool, expected, *, all_day=False):
    saved = {}

    def capture(_market, delivery, position, offered, limits):
        saved.update(timeline=delivery, committed_mwh=position.copy(), offered=offered, limits=limits)
        return offered, limits

    replay = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: capture})
    date = day.strftime("%Y-%m-%d")
    reference = float(replay["net_eur"].sum())
    if abs(reference - expected) > .02:
        raise ValueError(f"{date}: cannot reproduce the fixed four-auction settlement")
    if not saved or paths is None or not (saved["offered"].min() < 0. < saved["offered"].max()):
        return []
    context = SimpleNamespace(market=ROOT, battery=battery, eligible=np.arange(len(saved["timeline"])), **saved)
    opportunities = market_opportunities(study, day, schedule, battery)
    verify_auction_execution(study, day, schedule, replay, battery, opportunities)
    cache = {}
    base = counterfactual(study, day, schedule, context, replay, (context.offered, context.limits), opportunities, cache)
    if abs(base - reference) > .02:
        raise ValueError(f"{date}: replacing the original order with itself changes settlement")
    sources = {FORECAST: paths}
    observed = known_paths(stage)
    if observed is not None and stage[0]["ida_published_at"].notna().all():
        actual = AuctionScenarios(np.repeat(observed.prices, PATHS, axis=0), np.repeat(observed.opposing_volume_mw, PATHS, axis=0))
        sources[KNOWN_CLEARING] = {**paths, ROOT: actual}
    records = []
    for policy, scenarios in sources.items():
        ranked = rank_pairs(study, context, stage, later, scenarios, pool, all_day=all_day)
        approved = [i for i, (_, _, gain, fits, _) in enumerate(ranked) if fits and gain > MIN_GAIN_EUR]
        chosen = max(approved, default=-1, key=lambda i: ranked[i][2])
        for index, (order, limit, gain, fits, recovery) in enumerate(ranked):
            realized = counterfactual(study, day, schedule, context, replay, (order, limit), opportunities, cache)
            records.append({"date": date, "source": policy, "selected": index == chosen, "forecast_gain_eur": gain,
                            "within_recovery_limit": fits, "predicted_recovery_mwh": recovery,
                            "settled_gain_eur": realized - reference,
                            "changed_orders": describe_changes(context.timeline, context.offered, order)})
    return records


def summarize(outcomes, fixed, earlier):
    eligible = outcomes.loc[outcomes["within_recovery_limit"]]
    selected = outcomes.loc[outcomes["selected"]].pivot(index="date", columns="source", values="settled_gain_eur")
    gains = selected.reindex(index=fixed.index, columns=SOURCES).fillna(0.)
    best = eligible.groupby(["date", "source"])["settled_gain_eur"].max().unstack().clip(lower=0.)
    best = best.reindex(index=fixed.index, columns=SOURCES).fillna(0.)
    older = earlier.groupby("date")["settled_gain_eur"].max().clip(lower=0.).reindex(fixed.index, fill_value=0.)
    best_of_both = best.max(axis=1)
    weak_weights = np.clip(.10 * len(fixed) - np.arange(len(fixed)), 0., 1.)
    inventory = gains.add(fixed["net_with_inventory_eur"], axis=0)
    reference_weak = weak_weights @ np.sort(fixed["net_with_inventory_eur"]) / weak_weights.sum()
    weakest = pd.Series(weak_weights @ np.sort(inventory, axis=0) / weak_weights.sum(), index=inventory.columns)
    metrics = {"scored_options": outcomes.groupby("source").size().to_dict(), "eligible_options": eligible.groupby("source").size().to_dict(),
               "selected_options": selected.notna().sum().to_dict(), "gain_eur": gains.sum().to_dict(),
               "net_eur": gains.add(fixed["net_eur"], axis=0).sum().to_dict(),
               "monthly_gain_eur": gains.groupby(gains.index.str[:7]).sum().to_dict(),
               "weakest_days_change_eur": weakest.sub(reference_weak).to_dict(), "best_replacements_eur": best.sum().to_dict(),
               "earlier_menu_with_hindsight_eur": float(older.sum()),
               "extra_value_above_earlier_menu_eur": float(np.maximum(0., best_of_both - older).sum())}
    return gains, best, metrics


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date").sort_index()
    older = read_json(args.attribution / "summary.json")
    reference_hash = fingerprint(args.control_replay / "daily.csv")
    if (older["dates"] != [START, DESIGN_END] or older["fixed_replay_sha256"] != reference_hash
            or any(older[key] != value for key, value in study.contract.items())):
        raise ValueError("Use the same reference and physical assumptions for the earlier alternative menu")
    older_orders = args.attribution / "alternatives.csv"
    earlier = pd.read_csv(older_orders, usecols=["date", "settled_gain_eur"])
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    results = []
    for i, day in enumerate(study.dates):
        stage, later = study.stages[ROOT][day], forwards.get(day)
        paths = pool = None
        if stage[2] is not None and later is not None and later[2] is not None:
            if "ida2_known_spread" in later[0] or not later[0]["gate"].eq(stage[0]["gate"].iat[0]).all():
                raise ValueError("The IDA3 forecast must be known before IDA2")
            stages = {ROOT: stage, LATER: later}
            paths = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
            if paths is not None:
                pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)[LATER]
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        results.extend(audit_day(study, day, schedule, battery, stage, later, paths, pool,
                                 fixed.at[day.strftime("%Y-%m-%d"), "net_eur"], all_day=args.all_day))
        if i % 7 == 0 or i == len(study.dates) - 1:
            print(f"Audited simultaneous IDA2 replacements through {day:%Y-%m-%d}", flush=True)
    if not results:
        raise ValueError("No paired replacements can be tested on these dates")
    outcomes = pd.DataFrame(results)
    daily, hindsight, metrics = summarize(outcomes, fixed, earlier)
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": reference_hash,
               "earlier_menu_sha256": fingerprint(older_orders), "paths": PATHS, "nearby_quarters": NEARBY_QUARTERS, "all_day": args.all_day,
               "minimum_gain_eur": MIN_GAIN_EUR, "max_extra_recovery_mwh": MAX_EXTRA_RECOVERY_MWH, "results": metrics})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "daily_gain.csv", daily.to_csv().encode())
    atomic_write(args.output / "best_with_hindsight.csv", hindsight.to_csv().encode())
    print(metrics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "attribution", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--all-day", action="store_true", help="Test pairs with at least one leg moved more than two hours")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
