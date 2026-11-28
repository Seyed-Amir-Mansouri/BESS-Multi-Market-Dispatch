"""Measure how day-ahead price errors affect the recorded five-market policy."""

import argparse
import hashlib
import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from .five_market_benchmark import available_batches, check_continuous_fills, read_full_reference
from .five_market_revenue_tax import verify_cash
from .ida1 import BASELINE, AuctionAssumptions
from .market import Market
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    spec, tape_config = metadata["auction_stack"], metadata["rolling_continuous"]
    first, last = args.start or metadata["test_start"], args.end or metadata["test_end"]
    if not metadata["test_start"] <= first <= last <= metadata["test_end"]:
        raise ValueError("Choose dates inside the saved replay")
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != tape_config["archive_sha256"]:
            raise ValueError("Use the same trade archive as the saved replay")
    paths = market_input_paths(args, tape_config.get("market_input_paths"))
    (auctions, esios, gas), fingerprints = read_market_inputs(**paths, expected=tape_config.get("market_inputs_sha256"))
    saved = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"], low_memory=False)
    saved = saved.loc[saved["date"].between(first, last)].copy()
    saved["delivery_utc"] = pd.to_datetime(saved["delivery_utc"], utc=True, format="mixed")
    observed = saved.loc[saved["strategy"].eq(RECENT)].groupby("date")["net_eur"].sum().to_frame(RECENT)
    source = saved.loc[saved["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    expected = pd.date_range(first, last)
    if not observed.index.equals(expected) or not pd.DatetimeIndex(source["date"].unique()).equals(expected):
        raise ValueError("The replay must cover every requested day for both the baseline and recent-price policy")
    bounds = read_full_reference(args.benchmark, args.replay, metadata, observed, False, fingerprints)

    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    settings = {**metadata, "test_start": first, "test_end": last}
    stages = {market: fit_auction(auctions, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    history = recovery_history(imbalance, auctions)
    battery, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    day_ahead_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + metadata.get("day_ahead_final_import_fee_eur_mwh", 0.))
    auction = AuctionAssumptions(**spec["assumptions"])
    continuous = replace(auction, fee_eur_mwh=tape_config["fee_eur_mwh"], opposing_volume_share=tape_config["volume_share"],
                         quote_buffer_eur_mwh=tape_config["quote_buffer_eur_mwh"])
    guard = metadata.get("day_ahead_fill_guard", {})
    quote_quantiles = tuple(spec.get("quote_quantiles", ()))
    slippage = tape_config["slippage_eur_mwh"]
    solver = make_solver(metadata["solver"])
    records = []
    with ZipFile(args.archive) as archive:
        names = archive_days(archive)
        for day, rows in source.groupby("date", sort=True):
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))) or not rows["duration_minutes"].eq(15).all():
                raise ValueError(f"{day:%Y-%m-%d}: expected a complete quarter-hour delivery day")
            asset = battery_for_delivery(battery, rows)
            preceding = names.get(day - pd.Timedelta(days=1)) if tape_config.get("prior_session_tape") else None
            tape, _ = read_tape(archive, names[day], timeline, prior_session=preceding)
            rows = rows.drop(columns=imbalance.columns, errors="ignore").join(imbalance, on="delivery_utc", validate="one_to_one").reset_index(drop=True)
            actual, forecast = rows[["price_eur_mwh", "q50"]].to_numpy().T
            if not np.isfinite([actual, forecast]).all():
                raise ValueError(f"{day:%Y-%m-%d}: the diagnostic needs finite forecasts and clearing prices")
            level_error = np.median(actual) - np.median(forecast)
            prices = {"original": forecast, "true_level": forecast + level_error,
                      "true_shape": actual - level_error, "true_day_ahead": actual}
            batches = tuple(available_batches(day, timeline, stages, tape, actual, asset, auction, continuous, slippage,
                                               quote_quantiles=quote_quantiles))
            premiums = recovery_premiums(history, day)
            entry = {"date": day.date().isoformat()}
            for name, policy_prices in prices.items():
                decision = solve_dispatch(policy_prices, np.full(len(rows), .25), asset, day_ahead_costs, solver,
                                          minimum_day_ahead_fill=guard.get("minimum_fraction", 1.),
                                          day_ahead_recovery_periods=guard.get("recovery_periods"))
                baseline = rows.assign(imported_mwh=decision.imported_mwh, exported_mwh=decision.exported_mwh)
                traded, orders = replay_day(baseline, day, stages, tape, premiums, asset, costs, auction, continuous,
                                            solver, spec["risk_weight"], spec["max_terminal_error_mwh"], RECENT, slippage,
                                            quote_quantiles=quote_quantiles, quote_seconds=spec.get("quote_seconds", 5.))
                fills = pd.DataFrame(orders) if orders else pd.DataFrame({"delivery_utc": pd.DatetimeIndex([], tz="UTC")})
                check_continuous_fills(day, timeline, baseline, traded, batches, fills, continuous.fee_eur_mwh)
                verify_cash(traded)
                assert_limits(traded, asset)
                entry[name] = float(traded["net_eur"].sum())
            if abs(entry["original"] - observed.at[day, RECENT]) >= .01:
                raise ValueError(f"{day:%Y-%m-%d}: the control differs from the saved replay")
            if max(entry[name] for name in prices) > bounds.at[day, "full_five_market_eur"] + .02:
                raise ValueError(f"{day:%Y-%m-%d}: a diagnostic result exceeds its hindsight upper bound")
            records.append(entry)
            print(f"Compared day-ahead price information on {day:%Y-%m-%d}", flush=True)

    ledger = pd.DataFrame(records)
    weights = np.clip(len(ledger) * .10 - np.arange(len(ledger)), 0., 1.)
    policies = []
    for name in ledger.columns.drop("date"):
        gain = ledger[name] - ledger["original"]
        policies.append({"policy": name, "profit_eur": float(ledger[name].sum()), "gain_eur": float(gain.sum()),
                         "worst_10pct_eur": float(weights @ np.sort(ledger[name]) / weights.sum()),
                         "better_days": int(gain.gt(.01).sum())})
    summary = {"first": first, "last": last, "days": len(ledger), "archive_sha256": tape_config["archive_sha256"],
               "market_inputs_sha256": fingerprints, "policies": policies}
    atomic_write(args.output / "day_ahead_information_daily.csv", ledger.to_csv(index=False).encode())
    encoded = json.dumps(summary, indent=2, allow_nan=False)
    atomic_write(args.output / "day_ahead_information.json", encoded.encode())
    print(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("replay", "archive", "benchmark", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--start", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--end", type=lambda value: date.fromisoformat(value).isoformat())
    try:
        run(parser.parse_args())
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
