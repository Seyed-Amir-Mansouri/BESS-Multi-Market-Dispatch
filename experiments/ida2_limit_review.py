"""Review existing IDA2 bids by tightening their limits or reducing their size."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_learning_study import counterfactual, load_study
from bess_optimizer.auction_lsmc import draw_paths
from bess_optimizer.auction_scenario_paths import project_joint_fills
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.ida1 import auction_quote_limits
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import DESIGN_END, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_buyback_guard import LATER, MAX_EXTRA_RECOVERY_MWH, PATHS, ROOT
from experiments.ida2_curve_replay import START
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_recourse import recourse_inputs
from experiments.ida2_recovery_risk import risk_adjusted_gain
from experiments.ida2_replacement_attribution import choices, inventory_impact, reconstruct_gate
from experiments.ida2_replacement_repricing import half_response_paths, half_response_states


PRICE, SIZE, EITHER, STRICT = POLICIES = "limit_only", "size_only", "limit_or_size", "agree_in_two_batches"
KEEP, HALF, LIKELY = PROTECTED_POLICIES = (
    "retain_late_sales_against_import", "retain_half_late_sales_against_import", "retain_likely_late_sales_against_import",
)
LEVELS = (.25, .10)
CONFIRM_SEED = 7919
PROTECT_FILL_PROBABILITY = .50
WINDOW = "ida2"


def bid_options(offers, limits, estimates, assumptions):
    active = np.flatnonzero(offers)
    groups = {tuple(group) for group in (active, active[offers[active] < 0], active[offers[active] > 0]) if len(group)}
    groups.update((int(i),) for i in active)
    stricter = [auction_quote_limits(estimates, assumptions, level) for level in LEVELS]
    price_keys = set()
    size_keys = set()
    for group in sorted(groups):
        idx = np.array(group)
        for level, (buy_quote, sell_quote) in zip(LEVELS, stricter, strict=True):
            quote = limits.copy()
            quote[idx] = np.where(offers[idx] < 0., np.minimum(limits[idx], buy_quote[idx]),
                                  np.maximum(limits[idx], sell_quote[idx]))
            key = quote.tobytes()
            if key not in price_keys and not np.array_equal(quote, limits, equal_nan=True):
                price_keys.add(key)
                yield PRICE, f"stricter_{level:.2f}", offers, quote
        for fraction in (.5, 0.):
            amount = offers.copy()
            amount[idx] = np.sign(offers[idx]) * (np.floor(10. * fraction * np.abs(offers[idx]) + 1e-8) / 10.)
            key = amount.tobytes()
            if key not in size_keys:
                size_keys.add(key)
                yield SIZE, f"retain_{fraction:.1f}", amount, np.where(amount != 0., limits, np.nan)


def charge_sales(offers, position, recovery):
    late = np.arange(len(offers)) >= recovery
    return late & (offers > 0.) & (offers / 4. <= -position + 1e-8)


def protected_size_scores(offers, original, protected, likely, score):
    half_lots = np.floor(5. * original[protected] + 1e-8) / 10.
    return {
        KEEP: score if np.all(offers[protected] >= original[protected] - 1e-8) else 0.,
        HALF: score if np.all(offers[protected] >= half_lots - 1e-8) else 0.,
        LIKELY: score if np.all(offers[likely] >= original[likely] - 1e-8) else 0.,
    }


def score_day(study, day, schedule, battery, stage, later, history, expected, *, protect_charge_sales=False):
    original, gate, draws, pool, recovery, rates, opportunities = reconstruct_gate(
        study, day, schedule, battery, stage, later, history, expected)
    if not np.any(gate.offered):
        return []
    confirm = draw_paths(history, {ROOT: stage, LATER: later}, ROOT, PATHS, seed_offset=CONFIRM_SEED)
    context = SimpleNamespace(market=ROOT, battery=battery, timeline=gate.timeline, committed_mwh=gate.position,
                              eligible=np.arange(len(gate.timeline)))
    projected, settled = {}, {}

    def project(offers, limits):
        cash, volume = [], []
        for scenarios in (draws, confirm):
            state = half_response_states(study, gate, battery, stage, later, scenarios, pool, recovery, offers, limits, projected)
            cash.append(half_response_paths(*state, *rates))
            volume.append(np.abs(state[3]).sum(axis=1).mean())
        return np.stack(cash), np.asarray(volume)

    def settle(offers, limits):
        return counterfactual(study, day, schedule, context, original, (offers, limits), opportunities, settled)

    base_cash, base_size = project(gate.offered, gate.limits)
    reference = settle(gate.offered, gate.limits)
    np.testing.assert_allclose(reference, expected, atol=.02, rtol=0.)
    if protect_charge_sales:
        protected = charge_sales(gate.offered, gate.position, recovery)
        original_fill, _ = project_joint_fills(ROOT, context.eligible, gate.offered, gate.limits, draws[ROOT], study.costs, study.auction)
        likely = protected & (np.mean(original_fill > 0., axis=0) >= PROTECT_FILL_PROBABILITY)
    records = []
    for kind, variant, offers, limits in bid_options(gate.offered, gate.limits, stage[1], study.auction):
        cash, volume = project(offers, limits)
        a, b = [risk_adjusted_gain(paths, np.ones(1), study.settings["risk_weight"]) for paths in cash - base_cash]
        extra, confirm_extra = volume - base_size
        fits = extra <= MAX_EXTRA_RECOVERY_MWH + 1e-8
        confirms = confirm_extra <= MAX_EXTRA_RECOVERY_MWH + 1e-8
        changed = (offers != gate.offered) | (np.isfinite(limits) & (limits != gate.limits))
        details = ", ".join(f"{gate.timeline[i].isoformat()} {gate.offered[i]:+.1f} MW at {gate.limits[i]:.2f} to "
                            f"{offers[i]:+.1f} MW at {limits[i]:.2f}" for i in np.flatnonzero(changed))
        size_score = a if fits and kind == SIZE else 0.
        records.append({"date": day.date().isoformat(), "window": WINDOW, "variant": variant, "changed_orders": details,
                        "settled_gain_eur": settle(offers, limits) - reference, "projected_gain_eur": a,
                        "confirmation_gain_eur": b, "extra_recovery_mwh": extra,
                        PRICE: a if fits and kind == PRICE else 0., SIZE: size_score,
                        EITHER: a if fits else 0., STRICT: min(a, b) if fits and confirms else 0.})
        if protect_charge_sales:
            records[-1].update(protected_size_scores(offers, gate.offered, protected, likely, size_score))
            records[-1].update(protected_sales=int(protected.sum()), likely_protected_sales=int(likely.sum()))
    return records


def run(args):
    args.start, args.end = START, DESIGN_END
    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date").sort_index()
    history, forwards, history_audit = recourse_inputs(study)
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    records = []
    for i, day in enumerate(study.dates):
        stage, later = study.stages[ROOT].get(day), forwards.get(day)
        if stage is None or stage[2] is None or later is None or later[2] is None:
            continue
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        records.extend(score_day(study, day, schedule, battery, stage, later, history, fixed.at[day.date().isoformat(), "net_eur"],
                                 protect_charge_sales=args.protect_charge_sales))
        if i % 7 == 0:
            print(f"Replayed IDA2 limit review through {day:%Y-%m-%d}", flush=True)
    outcomes = pd.DataFrame(records)
    policies = (*POLICIES, *PROTECTED_POLICIES) if args.protect_charge_sales else POLICIES
    daily = choices(outcomes, policies, "settled_gain_eur")
    totals = daily.groupby("information")["settled_gain_eur"].sum()
    write_json(args.output / "summary.json", {**study.contract, "dates": [START, DESIGN_END],
               "forecast_audit": {**audits, "stages": history_audit}, "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv"),
               "paths_per_batch": PATHS, "confirmation_seed_offset": CONFIRM_SEED, "acceptance_levels": LEVELS,
               "protect_charge_sales": args.protect_charge_sales,
               "bid_dates": int(outcomes["date"].nunique()), "alternatives": outcomes.groupby("variant").size().to_dict(),
               "gain_eur": totals.to_dict(), "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"]),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for month, rows in daily.groupby(daily["date"].str[:7])}})
    atomic_write(args.output / "alternatives.csv", outcomes.to_csv(index=False).encode())
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    print(totals.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for field in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{field}", type=Path)
    parser.add_argument("--protect-charge-sales", action="store_true", help="Test preserving late sales that offset scheduled imports")
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
