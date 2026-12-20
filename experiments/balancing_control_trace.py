"""Reconstruct the frozen two-day control at quarter resolution for the I90 study."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.activation_risk import read_activation_history, repeat_call_fractions
from bess_optimizer.afrr_energy import EnergyPriceLimits, backup_offers, offer_updates, rolling_offer_profile
from bess_optimizer.afrr_public import read_curves, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import afrr_backup_deadline, afrr_capacity_times
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_acceptance import CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS, capacity_offers
from bess_optimizer.reserve_activation import replay_profile
from bess_optimizer.reserve_commitment import ReserveCommitment
from bess_optimizer.reserve_replay import replayed_awards
from bess_optimizer.rolling_continuous import forecast_recovery_prices, recovery_history, reserve_award_time
from experiments.afrr_annual_backfill import read_market
from experiments.afrr_annual_replay import (
    annual_capacity_market, annual_profiles, confirmed_recovery_conflict, different_day_ahead, reserve_forecasts,
)
from experiments.afrr_bid_evaluation import RECOVERY_PREMIUM_EUR_MWH, load_study_inputs, lower_capacity_quote
from experiments.afrr_book_input_validation import read_validated_capacity_books
from experiments.afrr_capacity_book_replay import build_bid
from experiments.afrr_fixed_quote_book_sizing import checked_size_bid
from experiments.afrr_headroom_trial import signed_scenarios
from experiments.afrr_ida1_books import SHARDS
from experiments.afrr_ida1_headroom import input_paths
from experiments.afrr_ida1_reference import without_ida1
from experiments.afrr_weekend_headroom import WEEKEND_TAIL, weekend_planning_forecasts
from experiments.balancing_archive_audit import CANDIDATE, PARENT, load_control, local_day
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.linked_afrr_pilot import position_report_times
from experiments.market_scope_replay import CASH, recovery_start
from experiments.recovery_budget_study import BudgetStudy

ROOT = Path("runs/balancing-opportunity")
AUDIT = ROOT / "archive-v3"
OUTPUT = ROOT / "trace-v1"
ORDERS = (False, True)


def cohort():
    audit = json.loads((AUDIT / "audit.json").read_bytes())
    for name, digest in audit["inputs_sha256"].items():
        if fingerprint(PARENT / name) != digest:
            raise ValueError(f"{name} changed after the archive audit")
    if fingerprint(AUDIT / "coverage.csv") != audit["outputs_sha256"]["coverage.csv"]:
        raise ValueError("Unverified coverage ledger")
    control = load_control(PARENT)
    coverage = pd.read_csv(AUDIT / "coverage.csv")
    dates = coverage.loc[coverage.research_control & coverage.archive_present, "date"]
    if (len(dates) != 281 or not dates.is_unique or not dates.is_monotonic_increasing
            or not dates.between("2025-11-01", "2026-09-21").all()
            or not set(pd.to_datetime(dates).dt.date) <= control.keys()):
        raise ValueError("The study requires the audited 281-day intersection")
    ledger = pd.read_csv(PARENT / "daily.csv")
    return ledger.loc[ledger.date.isin(dates) & ledger.policy.eq(CANDIDATE)].set_index(["date", "export_first"])


def prepare(labels):
    paths = input_paths()
    dates = pd.DatetimeIndex(pd.to_datetime(labels))
    history = pd.read_csv(paths["coverage"]).set_index("date")
    curves = history.loc[history.capacity_status.eq("Verified"), "curve"].map(Path)
    lookback = {(day - pd.Timedelta(days=lag)).date().isoformat()
                for day in dates for lag in range(CURVE_DELAY_DAYS, CURVE_LOOKBACK_DAYS + 1)}
    earlier = curves.loc[curves.index.isin(lookback)]
    hashes = {}
    for month in sorted({label[:7] for label in labels}):
        manifest = json.loads((SHARDS / month / "manifest.json").read_bytes())
        if (manifest["planning_seconds"], manifest["bid_seconds"]) != (6., 6.):
            raise ValueError("Unexpected solve budgets")
        for path, digest in manifest["sources"].items():
            if hashes.setdefault(path, digest) != digest:
                raise ValueError(f"Inconsistent source receipts for {path}")
    for path in dict.fromkeys([*paths.values(), *earlier, *curves.loc[labels]]):
        if fingerprint(path) != hashes.get(str(path)):
            raise ValueError(f"Unverified replay input {path}")

    settings, stages = load_study_inputs()
    market = read_market(paths["market"])
    clear = pd.read_csv(paths["clears"])
    clear["delivery_utc"] = pd.to_datetime(clear.delivery_utc, utc=True, format="mixed")
    capacity = annual_capacity_market(market, clear)
    books = read_validated_capacity_books(earlier, PARENT / "audited-capacity-market.csv")
    profiles = annual_profiles(market, paths["activation"], paths["provider"], dates)
    before, price, _ = reserve_forecasts(market, dates, paths["capacity_forecasts"].parent)
    corrected = pd.read_csv(PARENT / "earlier-forecast.csv")
    corrected["delivery_utc"] = pd.to_datetime(corrected.delivery_utc, utc=True, format="mixed")
    price.update(corrected.set_index("delivery_utc").reindex(price.index))
    weekend, _ = weekend_planning_forecasts(market, dates, before)
    activation = read_activation_history(paths["market"])
    imbalance = pd.read_csv(paths["esios"], usecols=["delivery_utc", "imbalance_up", "imbalance_down"])
    auctions = pd.read_csv(paths["omie"], usecols=["delivery_utc", "market", "price_eur_mwh"])
    dispatch = pd.read_csv(paths["dispatch"])
    for frame in (imbalance, auctions, dispatch):
        frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True, format="mixed")
    recovery = recovery_history(imbalance.set_index("delivery_utc"), auctions)
    guarded = recovery.assign(imbalance_up=recovery.imbalance_up - RECOVERY_PREMIUM_EUR_MWH,
                              imbalance_down=recovery.imbalance_down + RECOVERY_PREMIUM_EUR_MWH)
    plans = dict(tuple(dispatch.loc[dispatch.date.isin(labels)].groupby("date")))
    scenarios = signed_scenarios(plans, labels, settings)
    asset = Battery(**settings["battery"])
    solver, planning = make_solver("gurobi"), make_solver("gurobi")
    for engine in (solver, planning):
        engine[1].options["Threads"] = 1
    planning[1].options["TimeLimit"] = 6.
    study = without_ida1(BudgetStudy(stages, TradingCosts(**settings["costs"]),
                                    AuctionAssumptions(**settings["auction_assumptions"]), solver, settings), dates)
    for day, label in zip(dates, labels, strict=True):
        signed = plans[label].reset_index(drop=True)
        timeline = pd.DatetimeIndex(signed.delivery_utc)
        if not timeline.equals(pd.DatetimeIndex(local_day(day.date()))):
            raise ValueError(f"{label} day-ahead timeline is incomplete")
        duty = repeat_call_fractions(activation, timeline)
        if duty is None:
            raise ValueError(f"{label} missing earlier activation history")
        yield label, dict(day=day, signed=signed, asset=battery_for_delivery(asset, signed), study=study,
                          forecast=weekend[WEEKEND_TAIL].loc[timeline], scenarios=scenarios[label],
                          planning=planning, duty=duty, prices=price.loc[timeline], books=books,
                          market=capacity, curve=curves[label], profile=profiles[label], history=guarded)


def clear(day, timeline, plan, asset, study, duty, prices, books, market, curve, known):
    """Submit on confirmed positions only. Reconstruct the lower-quote fallback for sparse books."""
    awards = np.zeros((len(plan), 2))
    cash = np.zeros_like(awards)
    if pd.isna(known) or known >= afrr_capacity_times(day.date())[0]:
        return "position unconfirmed", awards, cash, awards.copy()
    position = (plan.exported_mwh - plan.imported_mwh).to_numpy()
    quantiles = np.stack([prices[list(fields)].to_numpy() for fields in CAPACITY_QUANTILE_FIELDS], axis=1)
    offers = capacity_offers(books, timeline, quantiles, (asset.export_mw, asset.import_mw))
    if offers and offers[0]:
        result, check = checked_size_bid(
            lambda: build_bid(timeline, prices, position, asset, study.solver, duty, offers[0], 6.), study.solver)
        if result is None:
            raise ValueError(f"{day.date()} bid check failed {check}")
        bids = result[0]
    else:
        bids, _, _ = build_bid(timeline, lower_capacity_quote(prices), position, asset, study.solver, duty)
    evidence = verify_curves(read_curves(curve), market, bids, round_awards=True)
    priced = replayed_awards(evidence, bids.rename_axis("delivery_utc").reset_index())
    if priced is None:
        raise ValueError(f"{day.date()} clearing failed")
    awards, total = priced
    paid = evidence.pivot(index="delivery_utc", columns="direction", values="simulated_capacity_eur")
    cash = np.where(awards > 0, paid.reindex(index=timeline, columns=["up", "down"]).to_numpy(), 0.)
    if not np.isclose(cash.sum(), total, rtol=0, atol=1e-6):
        raise ValueError("Capacity payments differ from the original allocation")
    return ("awarded" if awards.any() else "no award"), awards, cash, bids[["reserve_up_mw", "reserve_down_mw"]].to_numpy()


def replay(day, signed, asset, study, forecast, scenarios, planning, duty, prices, books, market, curve, profile, history):
    timeline = pd.DatetimeIndex(signed.delivery_utc)
    plan, _ = different_day_ahead(signed, asset, study, forecast, scenarios, duty, planning)
    da = (plan.exported_mwh - plan.imported_mwh).to_numpy()
    start = recovery_start(timeline, False)
    rows = study.replay(day, plan, asset, recovery_start=start)
    _, known = position_report_times(day, timeline, study, rows)
    if confirmed_recovery_conflict(day, plan, rows, asset, study):
        raise ValueError(f"{day.date()} unforeseen recovery conflict")
    status, awards, capacity, bids = clear(day, timeline, plan, asset, study, duty, prices, books, market, curve, known)
    if awards.any():
        start = recovery_start(timeline, True)
        reserve = ReserveCommitment(awards[:, 0], awards[:, 1], 1, 2., repeat_fractions=duty,
                                    combine_full_call=True, mode_specific_efficiency=True)
        reference = forecast_recovery_prices(history, day, timeline, plan.price_eur_mwh.to_numpy(), start)[start:]
        limits = EnergyPriceLimits(-1000., 1000.)
        quotes, _ = backup_offers(day.date(), timeline, da, awards, asset, study.costs, reference, limits,
                                  award_received_at=reserve_award_time(day), position_known_at=known,
                                  decision_at=afrr_backup_deadline(day.date()) - pd.Timedelta(minutes=5))
        rows = study.replay(day, plan, asset, reserve=reserve, recovery_start=start,
                            ida1_snapshot=rows.assign(scheduled_mwh=da))
        if not reserve.baseline_is_feasible(rows.scheduled_mwh.to_numpy(), np.full(len(rows), .25), asset, start, 2.):
            raise ValueError(f"{day.date()} protected reserve was reused")
        updates = offer_updates(day.date(), timeline, da, rows, [], awards, known)

    if rows.ida1_bid_mw.ne(0).any() or rows.continuous_bid_mw.ne(0).any():
        raise ValueError("Unexpected order outside the control markets")
    data = rows[["delivery_utc", "price_eur_mwh", "q10", "q50", "q90", "imbalance_up", "imbalance_down",
                 "scheduled_mwh", "ida2_filled_mwh", "ida3_filled_mwh", "ida2_position_known_at",
                 "ida3_position_known_at", "final_import_fee_eur"]].copy()
    data = data.assign(date=day.date().isoformat(), da_mwh=da, da_soc_mwh=plan.soc_mwh.to_numpy(),
                       da_known_at=known, status=status, recovery_period=np.arange(len(plan)) >= start,
                       opening_mwh=asset.initial_soc_mwh, closing_mwh=asset.target_soc_mwh,
                       cash_DA=rows.da_trade_eur - rows.da_revenue_tax_eur, cash_IDA1=0., cash_Continuous=0.)
    for i, side in enumerate(("up", "down")):
        data[f"bid_{side}_mw"] = bids[:, i]
        data[f"award_{side}_mw"] = awards[:, i]
        data[f"capacity_{side}_eur"] = capacity[:, i]
        data[f"duty_{side}"] = duty[:, i]
        data[f"profile_{side}"] = profile[0][:, i]
        data[f"rate_{side}"] = profile[1][:, i]
    data["cash_aFRR capacity"] = capacity.sum(axis=1)
    for name in ("ida2", "ida3"):
        data[f"cash_{name.upper()}"] = rows[f"{name}_trade_eur"] - rows[f"{name}_fee_eur"] - rows[f"{name}_revenue_tax_eur"]
    traces = []
    for order in ORDERS:
        if awards.any():
            calls, _ = rolling_offer_profile(updates, timeline, profile, quotes, awards, asset,
                                             study.costs, reference, limits, export_first=order)
            settled, meter = replay_profile(rows, awards, calls, asset, study.costs, start, export_first=order)
            if not settled["fully_delivered"]:
                raise ValueError(f"{day.date()} incomplete aFRR delivery")
        else:
            meter = rows.assign(delivered_up_mwh=0., delivered_down_mwh=0., activation_eur=0.)
        result = data.assign(export_first=order)
        for field in ("imported_mwh", "exported_mwh", "soc_mwh", "delivered_up_mwh", "delivered_down_mwh",
                      "deviation_mwh", "wear_eur"):
            result[field] = meter[field].to_numpy()
        result["cash_aFRR energy"] = meter.activation_eur.to_numpy()
        result["cash_Imbalance"] = meter.imbalance_eur.to_numpy()
        result["cash_Battery costs"] = -(rows.final_import_fee_eur + meter.wear_eur + meter.grid_charge_eur + meter.energy_tax_eur)
        result["net_eur"] = result[CASH].sum(axis=1)
        traces.append(result)
    return pd.concat(traces, ignore_index=True)


def validate(trace, expected):
    label = trace.date.iat[0]
    stamps = pd.DatetimeIndex(local_day(pd.Timestamp(label).date()))
    if (len(trace) != 2 * len(stamps) or not trace.date.eq(label).all()
            or set(trace.export_first) != set(ORDERS) or set(expected.index) != set(ORDERS)):
        raise ValueError(f"{label} requires both activation orders on the same day")

    def check(field, observed, target, tolerance=1e-6):
        if not np.allclose(observed, target, rtol=0, atol=tolerance):
            delta = np.max(np.abs(np.asarray(observed) - np.asarray(target)))
            raise ValueError(f"{label} {field} differs by {delta:.8f}")

    for order, rows in trace.groupby("export_first"):
        if not pd.DatetimeIndex(pd.to_datetime(rows.delivery_utc, utc=True)).equals(stamps):
            raise ValueError(f"{label} misaligned delivery intervals")
        day = expected.loc[order]
        if not rows.status.eq(day.status).all():
            raise ValueError(f"{label} status differs from control")
        for field in [*CASH, "net_eur"]:
            check(field, rows[field].to_numpy().sum(), day[field], .02)
        check("opening charge", rows.opening_mwh, day.opening_mwh)
        check("closing requirement", rows.closing_mwh, day.closing_mwh)
        check("closing charge", rows.soc_mwh.iat[-1], day.closing_mwh)
        check("meter", rows.soc_mwh, day.opening_mwh + (.95 * rows.imported_mwh - rows.exported_mwh / .95).cumsum())
        check("schedule", rows.scheduled_mwh, rows.da_mwh + rows.ida2_filled_mwh + rows.ida3_filled_mwh)
        check("deviation", rows.deviation_mwh, rows.exported_mwh - rows.imported_mwh - rows.scheduled_mwh
              - rows.delivered_up_mwh + rows.delivered_down_mwh)
        check("delivery", rows.delivered_up_mwh.sum() + rows.delivered_down_mwh.sum(), day.requested_mwh)
        check("cash", rows.net_eur, rows[CASH].sum(axis=1))
        check("wear", rows.wear_eur, 5. * rows.exported_mwh)
        if (not rows.soc_mwh.between(-1e-6, 40 + 1e-6).all()
                or not (rows.imported_mwh + rows.exported_mwh).between(-1e-6, 5 + 1e-6).all()
                or not (rows.scheduled_mwh * 4 + rows.award_up_mw).le(20 + 1e-6).all()
                or not (rows.scheduled_mwh * 4 - rows.award_down_mw).ge(-20 - 1e-6).all()):
            raise ValueError(f"{label} battery or reserve limit exceeded")


def read_day(output, label, expected):
    folder = output / "days"
    receipt = json.loads((folder / f"{label}.json").read_bytes())
    path = folder / f"{label}.csv"
    if receipt["date"] != label or receipt["sha256"] != fingerprint(path):
        raise ValueError(f"{label} invalid trace receipt")
    trace = pd.read_csv(path)
    validate(trace, expected)
    return trace, receipt


def run(output, months):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    ledger = cohort()
    labels = sorted(set(ledger.index.get_level_values("date")))
    if set(months) - {date[:7] for date in labels}:
        raise ValueError("Choose development months with matched archive coverage")
    selected = [date for date in labels if not months or date[:7] in months]
    folder = output / "days"
    pending = []
    for label in selected:
        if (folder / f"{label}.json").exists():
            read_day(output, label, ledger.loc[label])
        else:
            pending.append(label)
    if not pending:
        return
    start = perf_counter()
    for i, (label, context) in enumerate(prepare(pending), 1):
        before = perf_counter()
        trace = replay(**context)
        seconds = perf_counter() - before
        validate(trace, ledger.loc[label])
        path = folder / f"{label}.csv"
        atomic_write(path, trace.to_csv(index=False).encode())
        write_json(folder / f"{label}.json", {"date": label, "sha256": fingerprint(path), "replay_seconds": seconds,
                                             "source_sha256": fingerprint(Path(__file__))})
        if i % 10 == 0 or i == len(pending):
            print(f"{label} verified {i}/{len(pending)} in {perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=[])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.output, args.months)
