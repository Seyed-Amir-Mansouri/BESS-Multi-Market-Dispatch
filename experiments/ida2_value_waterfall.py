"""Attribute IDA2 replay errors to clearing, delivery and the ordinary IDA3 response."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import counterfactual, load_study, market_opportunities
from bess_optimizer.auction_lsmc import draw_paths, recovery_index, robust_portfolio
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import clear_auction_at_gate, settle
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.five_market_benchmark import submitted_caps
from bess_optimizer.ida1 import auction_quote_limits, clear_bids
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MIN_GAIN_EUR, MIN_RISK, PATHS, ROOT, buyback_orders
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_fill_balance import NEARBY_QUARTERS, order_menu
from experiments.ida2_paired_cycles import physical_cost, safe_leg_caps
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_recovery_search import ordinary_delivery


COMPONENTS = ("ida2_cash", "metered_and_import_cost", "imbalance_cash", "ida3_response")
PROBES = ("forecast_without_ida3", "forecast_all", "known_root_without_ida3", "known_root",
          "known_root_and_delivery", "all_known")
DELIVERY_COSTS = ("final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur")
SIZE_FRACTIONS = (.25, .75)
WINTER_DATES = ("2026-01-01", "2026-02-28")


def forecast_delivery(study, positions, battery, recovery, up, down):
    delivered = ordinary_delivery(positions, battery, recovery)
    deviation = delivered - positions
    charges = physical_cost(delivered, study.costs, 0.)
    charges += study.auction.final_import_fee_eur_mwh * np.maximum(0., -positions)
    return -charges.sum(axis=-1), (deviation * np.where(deviation > 0., up, down)).sum(axis=-1)


def repair_value(study, positions, battery, recovery, stage, later, draws, pool, base_value, cache):
    rows, _, (_, premium, _) = stage
    anchor = rows["da_price"].to_numpy()
    up, down = anchor - premium[1], anchor + premium[0]
    later_rows, estimates, (depth, _, _) = later
    products = rows.index.get_indexer(later_rows.index)
    if (products < 0).any():
        raise ValueError("IDA3 must use quarters in the linked IDA2 plan")
    quotes = auction_quote_limits(estimates, study.auction)[0]
    cash, revised = np.zeros(len(positions)), positions.copy()
    for i, current in enumerate(positions):
        key = current.tobytes()
        if key not in cache:
            cache[key] = buyback_orders(study, current, battery, recovery, products, quotes, depth[:, 0], pool, anchor, premium)
        order = cache[key]
        if order is not None:
            j, mwh = order
            price, (supply, demand) = draws.prices[i, j], draws.opposing_volume_mw[i, j]
            fill = float(clear_bids(-4. * mwh, quotes[j], price, demand, supply, .25, study.auction))
            cash[i] = fill * (price + study.auction.fee_eur_mwh)
            revised[i, products[j]] += fill
    return cash + sum(forecast_delivery(study, revised, battery, recovery, up, down)) - base_value


def compare_values(forecast, conditional, actual):
    """Use identical positions and changes when replacing a forecast with hindsight."""
    future = conditional[:, 3]
    known_delivery = actual[:3].sum()
    return np.column_stack((forecast[:, :3].sum(axis=1), forecast.sum(axis=1),
                            conditional[:, :3].sum(axis=1), conditional.sum(axis=1),
                            known_delivery + future, np.full(len(forecast), actual.sum())))


def describe_changes(timeline, offered, revised):
    return ", ".join(f"{timeline[i].isoformat()} {offered[i]:+.1f} -> {revised[i]:+.1f} MW"
                     for i in np.flatnonzero(offered != revised))


def portfolio_orders(study, stage, timeline, position, battery, offered, limits, *, allow_move, archived=None):
    rows, estimates, (depth, _, _) = stage
    if not timeline.equals(rows.index):
        raise ValueError("IDA2 and the fixed charge plan must share the same quarters")
    caps = np.floor(depth * study.auction.opposing_volume_share * 10. + 1e-7) / 10.
    quotes = np.column_stack(auction_quote_limits(estimates, study.auction))
    menu = list(order_menu(offered, limits, timeline, position, caps, quotes, battery, allow_move))
    if archived is None:
        for action, proposal, quote in menu:
            yield action, proposal, quote, 0. if action == "current" else None, describe_changes(timeline, offered, proposal)
        return
    if len(menu) != len(archived):
        raise ValueError(f"{timeline[0]}: replayed order menu does not match the archive")
    for (action, proposal, quote), previous in zip(menu, archived.itertuples(index=False), strict=True):
        changes = describe_changes(timeline, offered, proposal)
        if (previous.action, previous.order_changes) != (action, changes):
            raise ValueError(f"The archived IDA2 order differs from {action} at {timeline[0]}")
        yield action, proposal, quote, previous.gain_eur, changes


def resize_options(timeline, position, battery, offered, caps, seen, *, allow_increase=True):
    """Change sizes on active products while keeping their direction and quote."""
    active = np.flatnonzero(offered)
    if not len(active):
        return
    recovery = recovery_index(timeline)
    lots = np.rint(offered * 10).astype(int)
    for subset in (active, active[offered[active] > 0.], active[offered[active] < 0.], *([t] for t in active)):
        for fraction in SIZE_FRACTIONS:
            revised = lots.copy()
            revised[subset] = np.trunc(lots[subset] * fraction).astype(int)
            key = tuple(revised)
            if key not in seen and robust_portfolio(position, revised / 10., battery, recovery):
                seen.add(key)
                yield "resize_down", revised / 10.
    if not allow_increase:
        return
    for t in active:
        other = np.maximum(lots, 0) if lots[t] > 0 else np.minimum(lots, 0)
        other[t] = 0
        side = int(lots[t] > 0)
        available = safe_leg_caps(position + other / 40., caps / 4., battery, recovery)[side, t]
        maximum = int(round(40. * available))
        for amount in ((abs(lots[t]) + maximum) // 2, maximum):
            if amount <= abs(lots[t]):
                continue
            revised = lots.copy()
            revised[t] = np.sign(lots[t]) * amount
            key = tuple(revised)
            if key not in seen and robust_portfolio(position, revised / 10., battery, recovery):
                seen.add(key)
                yield "resize_up", revised / 10.


def order_values(study, day, schedule, battery, stage, later, history, archived, fixed, expand_sizes):
    saved = {}

    def capture(_market, delivery, position, offered, limits):
        saved.update(timeline=delivery, position=position.copy(), offered=offered, limits=limits)
        return offered, limits

    result = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: capture})
    date = day.strftime("%Y-%m-%d")
    reference = float(result["net_eur"].sum())
    if abs(reference - fixed) > .02:
        raise ValueError(f"{date}: cannot reproduce the fixed four-auction settlement")
    if not saved:
        if archived is not None and not archived.empty:
            raise ValueError(f"{date}: missing IDA2 gate for archived bids")
        return []
    if archived is None and (stage[2] is None or later is None or later[2] is None):
        return []
    rows, _, (_, premium, _) = stage
    gate = rows["gate"].iat[0]
    if "ida2_known_spread" in later[0] or not later[0]["gate"].eq(gate).all():
        raise ValueError("The IDA3 forecast must be available before IDA2 clears")
    stages = {ROOT: stage, LATER: later}
    draws = draw_paths(history, stages, ROOT, PATHS, seed_offset=173)
    if draws is None:
        if archived is None:
            return []
        raise ValueError(f"{date}: insufficient published history to reproduce the forecast")
    pool = draw_paths(history, stages, ROOT, PATHS, seed_offset=643)[LATER]
    timeline, position = saved["timeline"], saved["position"]
    recovery = recovery_index(timeline)
    eligible = np.arange(len(timeline))
    anchor = rows["da_price"].to_numpy()
    up, down = anchor - premium[1], anchor + premium[0]
    da = (schedule["exported_mwh"] - schedule["imported_mwh"]).to_numpy()
    ida1_cash = (result["ida1_trade_eur"] - result["ida1_fee_eur"] - result["ida1_revenue_tax_eur"]).to_numpy()
    ida1_issue = result["ida1_position_known_at"].iat[0]
    cache, actual_cache, settled_cache = {}, {}, {}
    entries = []
    initial, limits = saved["offered"], saved["limits"]
    from_archive = archived is not None
    menu = list(portfolio_orders(study, stage, timeline, position, battery, initial, limits, allow_move=from_archive, archived=archived))
    if expand_sizes:
        caps = submitted_caps(stage[2][0], battery, study.auction)
        seen = {tuple(np.rint(order * 10.).astype(int)) for _, order, _, _, _ in menu}
        additions = resize_options(timeline, position, battery, initial, np.asarray(caps), seen, allow_increase=from_archive)
        menu.extend((action, proposal, np.where(proposal != 0., limits, np.nan), None,
                     describe_changes(timeline, initial, proposal)) for action, proposal in additions)
    if any(gain is None for _, _, _, gain, _ in menu):
        context = SimpleNamespace(market=ROOT, battery=battery, timeline=timeline, committed_mwh=position, eligible=eligible)
        opportunities = market_opportunities(study, day, schedule, battery)
    for index, (action, offered, limits, observed_gain, changes) in enumerate(menu):
        fills, cash = project_joint_fills(ROOT, eligible, offered, limits, draws[ROOT], study.costs, study.auction)
        planned = position + fills
        costs, imbalance = forecast_delivery(study, planned, battery, recovery, up, down)
        future = repair_value(study, planned, battery, recovery, stage, later, draws[LATER], pool, costs + imbalance, cache)
        forecast = np.column_stack((cash, costs, imbalance, future))

        filled, _, trade, fee, tax, issue = clear_auction_at_gate(rows, eligible, offered, limits, ROOT,
                                                                 study.costs, study.auction, ida1_issue)
        actual_cash = trade - fee - tax
        key = (filled.tobytes(), str(issue))
        if observed_gain is None:
            total = counterfactual(study, day, schedule, context, result, (offered, limits), opportunities, settled_cache)
            observed_gain = total - reference
        settled_cache[key] = reference + observed_gain
        if key not in actual_cache:
            actual_position = position + filled
            without_ida3 = settle(schedule, da, actual_position, ida1_cash + actual_cash, battery,
                                  study.costs, study.auction, study.solver, recovery)
            actual_costs = -sum(without_ida3[name].sum() for name in DELIVERY_COSTS)
            actual_imbalance = without_ida3["imbalance_eur"].sum()
            actual_ida3 = reference + observed_gain - without_ida3["net_eur"].sum()
            actual = np.array([actual_cash.sum(), actual_costs, actual_imbalance, actual_ida3])
            same_fills = np.broadcast_to(actual_position, planned.shape)
            costs, imbalance = forecast_delivery(study, same_fills, battery, recovery, up, down)
            future = repair_value(study, same_fills, battery, recovery, stage, later, draws[LATER], pool, costs + imbalance, cache)
            conditional = np.column_stack((np.full(PATHS, actual[0]), costs, imbalance, future))
            # Physical costs change with the accepted volumes. Supplying known prices must not change those volumes.
            np.testing.assert_allclose(costs, actual_costs, atol=.002, rtol=0.)
            actual_cache[key] = conditional, actual, observed_gain
        conditional, actual, exact_gain = actual_cache[key]
        np.testing.assert_allclose(observed_gain, exact_gain, atol=.002, rtol=0.)
        probe = compare_values(forecast, conditional, actual)
        if action == "current":
            base_probe, base_forecast, base_conditional, base_actual = probe, forecast.mean(axis=0), conditional.mean(axis=0), actual
        gains = np.array([risk_adjusted_gain(gain[:, None], np.ones(1), MIN_RISK) for gain in (probe - base_probe).T])
        np.testing.assert_allclose(gains[-1], observed_gain, atol=.002, rtol=0.)
        components = {(prefix + "_" + name): float(value) for prefix, difference in (
            ("predicted", forecast.mean(axis=0) - base_forecast), ("conditional", conditional.mean(axis=0) - base_conditional),
            ("actual", actual - base_actual)) for name, value in zip(COMPONENTS, difference, strict=True)}
        entries.append({"date": date, "order": index, "action": action, "changes": changes, "settled_gain_eur": observed_gain,
                        **dict(zip(PROBES, gains, strict=True)), **components})
    return entries


def score_choices(outcomes):
    picks = []
    for date, rows in outcomes.groupby("date", sort=True):
        reference = rows.loc[rows["action"].eq("current")].iloc[0]
        for mode in PROBES:
            chosen = rows.loc[rows[mode].idxmax()]
            threshold = .02 if mode == "all_known" else MIN_GAIN_EUR
            if chosen[mode] <= threshold:
                chosen = reference
            picks.append({"date": date, "information": mode, "chosen_order": int(chosen["order"]), "action": chosen["action"],
                          "score_eur": float(chosen[mode]), "settled_gain_eur": float(chosen["settled_gain_eur"])})
    return pd.DataFrame(picks)


def run(args):
    args.start, args.end = WINTER_DATES if args.winter_trim_labels else (START, DESIGN_END)
    dates = [args.start, args.end]
    study = load_study(args)
    fixed_rows = read_control(study, args.control_replay)
    fixed = fixed_rows.loc[fixed_rows["policy"].eq(CONTROL)].set_index("date")["net_eur"]
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    archived, source, order_file = None, None, None
    if args.attribution is not None:
        source = read_json(args.attribution / "summary.json")
        if (any(source.get(key) != value for key, value in study.contract.items())
                or source["dates"] != dates or source["fixed_replay_sha256"] != fixed_hash
                or source["nearby_quarters"] != NEARBY_QUARTERS or not source["uses_settled_outcomes"]):
            raise ValueError("Use the settled development menu for this fixed four-auction replay")
        order_file = args.attribution / "counterfactuals.csv"
        archived = pd.read_csv(order_file, keep_default_na=False)
        if archived["action"].ne("current").sum() != source["scored_alternatives"]:
            raise ValueError("The archived alternatives must match the development menu summary")
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    if source is not None and audits != source["forecast_audit"]:
        raise ValueError("The gate plan must reproduce the archived day-ahead forecast")
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, day in enumerate(study.dates):
        date = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        matched = None if archived is None else archived.loc[archived["date"].eq(date)]
        records.extend(order_values(study, day, schedule, battery, study.stages[ROOT][day], forwards.get(day), history,
                                    matched, fixed.at[date], args.expand_sizes or args.winter_trim_labels))
        if i % 7 == 0 or i == len(study.dates) - 1:
            print(f"Attributed the projected and settled IDA2 alternatives through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    additions = outcomes["action"].isin(("resize_up", "resize_down"))
    if archived is not None and int((~additions).sum()) != len(archived):
        raise ValueError("The completed analysis must cover every archived order")
    daily = score_choices(outcomes)
    totals = daily.groupby("information", sort=False)["settled_gain_eur"].sum()
    monthly = daily.groupby(["information", daily["date"].str[:7]])["settled_gain_eur"].sum().unstack()
    material = outcomes.loc[outcomes["action"].ne("current")]
    conditional_error, forecast_error = {}, {}
    for name in COMPONENTS:
        conditional_error[name] = float(material[f"conditional_{name}"].sub(material[f"actual_{name}"]).abs().mean())
        forecast_error[name] = float(material[f"predicted_{name}"].sub(material[f"actual_{name}"]).abs().mean())
    fixed_inventory = fixed_rows.loc[fixed_rows["policy"].eq(CONTROL)].set_index("date")["net_with_inventory_eur"]
    gains = daily.pivot(index="date", columns="information", values="settled_gain_eur").reindex(fixed_inventory.index).fillna(0.)
    weakest = np.clip(.10 * len(fixed_inventory) - np.arange(len(fixed_inventory)), 0., 1.)
    inventories = gains.add(fixed_inventory, axis=0)
    weak_changes = (weakest @ np.sort(inventories, axis=0) - weakest @ np.sort(fixed_inventory)) / weakest.sum()
    write_json(args.output / "summary.json", {**study.contract, "dates": dates, "winter_trim_labels": args.winter_trim_labels,
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fixed_hash,
               "archived_orders_sha256": fingerprint(order_file) if order_file is not None else None, "paths": PATHS, "risk_weight": MIN_RISK,
               "minimum_gain_eur": MIN_GAIN_EUR, "scored_alternatives": len(material), "reference_eur": float(fixed.sum()),
               "additional_sizes": outcomes.loc[additions, "action"].value_counts().to_dict(), "size_fractions": SIZE_FRACTIONS,
               "settled_gain_eur": totals.to_dict(), "monthly_gain_eur": monthly.to_dict(orient="index"),
               "forecast_component_mae_eur": forecast_error, "conditional_component_mae_eur": conditional_error,
               "days_changed": daily["action"].ne("current").groupby(daily["information"]).sum().to_dict(),
               "weakest_days_change_eur": dict(zip(inventories.columns, weak_changes, strict=True))})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--attribution", type=Path)
    source.add_argument("--winter-trim-labels", action="store_true", help="Collect exact labels during the January–February warm-up")
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--expand-sizes", action="store_true", help="Settle additional sizes on the unchanged quotes")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
