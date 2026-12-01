"""Separate delivery-price error from IDA3-response error for paired replacements."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_lsmc import draw_paths, recovery_index
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_stack import clear_auction_at_gate
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import AuctionScenarios, auction_quote_limits
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MIN_GAIN_EUR, PATHS, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import check_earlier_auctions, day_plan
from experiments.ida2_move_execution import MOVE
from experiments.ida2_paired_cycles import known_paths
from experiments.ida2_paired_replacements import FORECAST, KNOWN_CLEARING
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import cash_under_prices, risk_adjusted_gain, settlement_exposure
from experiments.ida2_value_waterfall import describe_changes, forecast_delivery


PROJECTED, PRICES, RESPONSE, BOTH = CASES = ("conditional_forecast", "actual_delivery_prices", "actual_ida3_response", "both_known")
WINDOWS = ("nearby", "all_day")
FULL_RESPONSE, HALF_RESPONSE, NO_RESPONSE, ROBUST = RESPONSE_POLICIES = (
    "full_estimated_response", "half_estimated_response", "without_estimated_response", "require_profit_both_ways",
)


def bid_from_changes(context, changes, quotes):
    offered, limits = context.offered.copy(), context.limits.copy()
    for time, before, revised in MOVE.findall(changes):
        t = context.timeline.get_loc(pd.Timestamp(time))
        if abs(offered[t] - float(before)) > 1e-8:
            raise ValueError("An archived replacement starts from different original bids")
        offered[t] = float(revised)
        limits[t] = quotes[int(offered[t] > 0.)][t] if offered[t] != 0. else np.nan
    if describe_changes(context.timeline, context.offered, offered) != changes:
        raise ValueError("An archived replacement could not be reconstructed exactly")
    return offered, limits


def actual_values(result, recovery, projected_rates, actual_rates):
    deviation = result["deviation_mwh"].to_numpy()[recovery:]
    other_cash = float((result["net_eur"] - result["imbalance_eur"]).sum())
    forecast_mark = cash_under_prices(np.array([other_cash]), deviation[None, :], *projected_rates).item()
    actual_mark = cash_under_prices(np.array([other_cash]), deviation[None, :], *actual_rates).item()
    np.testing.assert_allclose(actual_mark, result["net_eur"].sum(), atol=.002, rtol=0.)
    return forecast_mark, actual_mark


def contributions(projected, prices, response, both):
    pricing = .5 * ((prices - projected) + (both - response))
    ordinary_ida3 = .5 * ((response - projected) + (both - prices))
    return pricing, ordinary_ida3


def reconstruct_gate(study, day, schedule, battery, stage, later, history, expected):
    saved = {}

    def capture(_market, delivery, position, offered, limits):
        saved.update(timeline=delivery, position=position.copy(), offered=offered, limits=limits)
        return offered, limits

    original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, auction_order_policies={ROOT: capture})
    if not saved or abs(float(original["net_eur"].sum()) - expected) > .02:
        raise ValueError(f"{day:%Y-%m-%d}: cannot reconstruct the archived IDA2 gate")
    rows, _, (_, premium, _) = stage
    gate = rows["gate"].iat[0]
    if not later[0]["gate"].eq(gate).all() or "ida2_known_spread" in later[0]:
        raise ValueError("The IDA3 estimate must come from the IDA2 gate")
    sources = {ROOT: stage, LATER: later}
    paths = draw_paths(history, sources, ROOT, PATHS, seed_offset=173)
    pool = draw_paths(history, sources, ROOT, PATHS, seed_offset=643)[LATER]
    context = SimpleNamespace(**saved)
    timeline = context.timeline
    if not rows.index.equals(timeline):
        raise ValueError("The archived orders must share the same delivery timeline")
    recovery = recovery_index(timeline)
    anchor = rows["da_price"].to_numpy()[recovery:]
    projected_rates = anchor[None, :] - premium[1], anchor[None, :] + premium[0]
    opportunities = market_opportunities(study, day, schedule, battery)
    verify_auction_execution(study, day, schedule, original, battery, opportunities)
    return original, context, paths, pool, recovery, projected_rates, opportunities


def day_attribution(study, day, schedule, battery, archived, stage, later, history, expected):
    sources = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    original, context, paths, pool, recovery, projected_rates, opportunities = sources
    rows, estimate, _ = stage
    observed = known_paths(stage)
    if observed is None or rows["ida_published_at"].isna().any():
        raise ValueError("The attribution requires verified IDA2 clearing information")
    paths[ROOT] = AuctionScenarios(np.repeat(observed.prices, PATHS, axis=0), np.repeat(observed.opposing_volume_mw, PATHS, axis=0))
    timeline, position = context.timeline, context.position
    actual_rates = tuple(schedule[column].to_numpy()[None, recovery:] for column in ("imbalance_up", "imbalance_down"))
    if not all(np.isfinite(price).all() for price in actual_rates):
        raise ValueError("Require both signed delivery prices throughout the matched recovery window")
    quotes = auction_quote_limits(estimate, study.auction)
    snapshot = None
    if study.costs.tax_fraction_for(Market.IDA1) == 0.:
        snapshot = original.assign(scheduled_mwh=position)
    prior = original["ida1_position_known_at"].iat[0]
    cache, simulated = {}, {}

    def cash_values(offered, limits, *, initial=False):
        fill, _, _, _, _, issue = clear_auction_at_gate(rows, np.arange(len(timeline)), offered, limits, ROOT,
                                                        study.costs, study.auction, prior)
        key = fill.tobytes(), str(issue)
        if key in cache:
            return cache[key]
        predicted, adjust = settlement_exposure(study, position, battery, recovery, stage, later, paths, pool, offered, limits, simulated)
        revised = original
        if not initial:
            def submit(_market, delivery, committed, current, current_limits):
                np.testing.assert_allclose(committed, position, atol=1e-8, rtol=0.)
                if not delivery.equals(timeline):
                    raise ValueError("A replacement changed the delivery calendar")
                return offered, limits

            revised = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths, ida1_snapshot=snapshot,
                                   auction_order_policies={ROOT: submit})
            check_earlier_auctions(original, revised)
            verify_auction_execution(study, day, schedule, revised, battery, opportunities)
            np.testing.assert_allclose(revised["ida2_filled_mwh"], fill, atol=1e-8, rtol=0.)
        response, exact = actual_values(revised, recovery, projected_rates, actual_rates)
        values = np.column_stack((cash_under_prices(predicted, adjust, *projected_rates).ravel(),
                                  cash_under_prices(predicted, adjust, *actual_rates).ravel(),
                                  np.full(PATHS, response), np.full(PATHS, exact)))
        cache[key] = values
        return values

    baseline = cash_values(context.offered, context.limits, initial=True)
    records = []
    for candidate in archived.itertuples(index=False):
        offers = bid_from_changes(context, candidate.changed_orders, quotes)
        delta = cash_values(*offers) - baseline
        euros = [risk_adjusted_gain(path[:, None], np.ones(1), study.settings["risk_weight"]) for path in delta.T]
        np.testing.assert_allclose([euros[0], euros[-1]], [candidate.forecast_gain_eur, candidate.settled_gain_eur], atol=.002, rtol=0.)
        price_effect, response_effect = contributions(*euros)
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "original_selection": candidate.selected, **dict(zip(CASES, euros, strict=True)),
                        "price_error_contribution_eur": price_effect, "ida3_error_contribution_eur": response_effect})
    return records


def gate_time_rankings(study, day, schedule, battery, archived, stage, later, history, expected):
    _, context, paths, pool, recovery, projected_rates, _ = reconstruct_gate(study, day, schedule, battery, stage, later, history, expected)
    rows, estimate, (_, premium, _) = stage
    quotes = auction_quote_limits(estimate, study.auction)
    anchor = rows["da_price"].to_numpy()
    indices = np.arange(len(context.timeline))
    cache = {}

    def values(offered, limits):
        fills, immediate = project_joint_fills(ROOT, indices, offered, limits, paths[ROOT], study.costs, study.auction)
        costs, charges = forecast_delivery(study, context.position + fills, battery, recovery, anchor - premium[1], anchor + premium[0])
        without_ida3 = immediate + costs + charges
        cash, adjust = settlement_exposure(study, context.position, battery, recovery, stage, later, paths, pool, offered, limits, cache)
        with_ida3 = cash_under_prices(cash, adjust, *projected_rates).ravel()
        return with_ida3, without_ida3

    original_full, original_none = values(context.offered, context.limits)
    records = []
    for candidate in archived.itertuples(index=False):
        revised_full, revised_none = values(*bid_from_changes(context, candidate.changed_orders, quotes))
        full, none = revised_full - original_full, revised_none - original_none
        gain, partial, neutral = (risk_adjusted_gain(path[:, None], np.ones(1), study.settings["risk_weight"])
                                  for path in (full, .5 * (full + none), none))
        np.testing.assert_allclose(gain, candidate.forecast_gain_eur, atol=.002, rtol=0.)
        records.append({"date": candidate.date, "window": candidate.window, "changed_orders": candidate.changed_orders,
                        "original_selection": candidate.selected, "settled_gain_eur": candidate.settled_gain_eur,
                        FULL_RESPONSE: gain, HALF_RESPONSE: partial, NO_RESPONSE: neutral, ROBUST: min(gain, neutral)})
    return records


def choices(outcomes, cases, outcome_column):
    records = []
    for (window, day), frame in outcomes.groupby(["window", "date"], sort=True):
        for case in cases:
            best = frame.loc[frame[case].idxmax()]
            picked = best[case] > MIN_GAIN_EUR
            settled = float(best[outcome_column]) if picked else 0.
            records.append({"date": day, "window": window, "information": case, "settled_gain_eur": settled,
                            "score_eur": float(best[case]) if picked else 0., "selected": picked,
                            "changed_orders": best["changed_orders"] if picked else ""})
    return pd.DataFrame(records)


def inventory_impact(daily, fixed):
    weights = np.clip(.10 * len(fixed) - np.arange(len(fixed)), 0., 1.)
    reference = weights @ np.sort(fixed) / weights.sum()
    risk = {}
    for (window, case), rows in daily.groupby(["window", "information"]):
        adjustment = rows.set_index("date")["settled_gain_eur"].reindex(fixed.index, fill_value=0.)
        level = weights @ np.sort(fixed + adjustment) / weights.sum()
        risk.setdefault(window, {})[case] = float(level - reference)
    return risk


def load_replacements(study, nearby, all_day, fixed_hash, source):
    tables, hashes = [], {}
    for window, path in zip(WINDOWS, (nearby, all_day), strict=True):
        report = read_json(path / "summary.json")
        if (report["fixed_replay_sha256"] != fixed_hash or report["dates"] != [START, DESIGN_END]
                or any(report[key] != value for key, value in study.contract.items())
                or report.get("all_day", False) != (window == "all_day")):
            raise ValueError("Replacement reports must match the fixed four-auction replay and search windows")
        file = path / "alternatives.csv"
        table = pd.read_csv(file).query("source == @source and within_recovery_limit").assign(window=window)
        if not table["date"].between(START, DESIGN_END).all() or len(table) != report["results"]["eligible_options"][source]:
            raise ValueError("The archived replacement shortlist is incomplete")
        tables.append(table)
        hashes[window] = fingerprint(file)
    return pd.concat(tables, ignore_index=True), hashes


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    fixed_rows = read_control(study, args.control_replay)
    fixed = fixed_rows.loc[fixed_rows["policy"].eq(CONTROL)].set_index("date")["net_eur"]
    fixed_hash = fingerprint(args.control_replay / "daily.csv")
    source = FORECAST if args.discount_response else KNOWN_CLEARING
    archived, hashes = load_replacements(study, args.nearby, args.all_day, fixed_hash, source)
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    collect = gate_time_rankings if args.discount_response else day_attribution
    records = []
    for i, (date, candidates) in enumerate(archived.groupby("date", sort=True)):
        day = pd.Timestamp(date)
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(collect(study, day, schedule, battery, candidates, study.stages[ROOT][day], forwards[day], history, fixed.at[date]))
        if i % 7 == 0:
            print(f"Audited IDA2 replacement scores through {date}", flush=True)
    outcomes = pd.DataFrame(records)
    cases = RESPONSE_POLICIES if args.discount_response else CASES
    outcome_column = "settled_gain_eur" if args.discount_response else BOTH
    daily = choices(outcomes, cases, outcome_column)
    selected = outcomes.loc[outcomes["original_selection"]]
    sums = daily.groupby(["window", "information"])["settled_gain_eur"].sum().unstack()
    prior = selected.groupby("window")[outcome_column].sum()
    np.testing.assert_allclose(sums[cases[0]], prior, atol=.002, rtol=0.)
    if args.discount_response:
        extras = {"monthly_gain_eur": {f"{window} {month}": rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                        for (window, month), rows in daily.groupby(["window", daily["date"].str[:7]])},
                  "weakest_days_change_eur": inventory_impact(daily, fixed_rows.loc[fixed_rows["policy"].eq(CONTROL)]
                                                               .set_index("date")["net_with_inventory_eur"])}
    else:
        errors = selected.groupby("window")[[PROJECTED, BOTH, "price_error_contribution_eur", "ida3_error_contribution_eur"]].sum()
        extras = {"selected_error_contributions_eur": errors.to_dict(orient="index")}
        print(errors.round(2).to_string())
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fixed_hash, "replacement_sha256": hashes,
               "alternatives": outcomes.groupby("window").size().to_dict(), "gain_eur": sums.to_dict(orient="index"), **extras})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(sums.round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "control", "control-replay", "nearby", "all-day", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--discount-response", action="store_true", help="Test using less of the gate-time estimate of IDA3")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
