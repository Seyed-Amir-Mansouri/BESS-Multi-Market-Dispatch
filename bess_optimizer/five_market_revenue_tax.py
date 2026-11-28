"""Re-optimize the five energy markets under asset-specific tax and toll assumptions."""

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from .five_market_benchmark import available_batches, check_continuous_fills, solve_benchmark
from .ida1 import BASELINE, AuctionAssumptions
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import ORDER_COLUMNS, RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day


@dataclass(frozen=True)
class Charges:
    revenue_tax_fraction: float = .049
    import_toll_eur_mwh: float = 0.
    export_toll_eur_mwh: float = .50
    revenue_tax_markets: tuple[str, ...] = ("DA", "IDA1", "IDA2", "IDA3", "Continuous")

    def apply(self, costs):
        if any(not isfinite(value) or value < 0 for value in (self.import_toll_eur_mwh, self.export_toll_eur_mwh)):
            raise ValueError("Additional grid tolls must be finite and nonnegative")
        return replace(costs, revenue_tax_fraction=self.revenue_tax_fraction, revenue_tax_markets=self.revenue_tax_markets,
                       import_eur_mwh=costs.import_eur_mwh + self.import_toll_eur_mwh,
                       export_eur_mwh=costs.export_eur_mwh + self.export_toll_eur_mwh)


def verify_cash(rows):
    market = ("da", "ida1", "ida2", "ida3", "continuous")
    proceeds = rows[[f"{name}_trade_eur" for name in market] + ["imbalance_eur"]].sum(axis=1)
    tax = rows[[f"{name}_revenue_tax_eur" for name in market]].sum(axis=1)
    expenses = rows[[f"{name}_fee_eur" for name in market[1:]] +
                    ["final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1)
    if not np.allclose(proceeds - expenses - tax, rows["net_eur"], atol=1e-7, rtol=0):
        raise RuntimeError("The five-market cash ledger does not reconcile")
    return tax


def summarize(ledger, cases):
    results = []
    for name, charges, _ in cases:
        daily = ledger.loc[ledger["case"].eq(name)]
        total = daily[["strategy_eur", "foresight_feasible_eur", "foresight_upper_eur", "revenue_tax_eur", "additional_toll_eur"]].sum()
        strategy, feasible, upper = total.iloc[:3]
        tail_weight = np.clip(len(daily) * .10 - np.arange(len(daily)), 0., 1.)
        results.append({"case": name, "charges": asdict(charges), **total.to_dict(),
                        "gap_eur": [float(feasible - strategy), float(upper - strategy)],
                        "gap_fraction": [float(1 - strategy / feasible), float(1 - strategy / upper)] if feasible > 0 and strategy >= 0 else None,
                        "strategy_worst_10pct_eur": float(tail_weight @ np.sort(daily["strategy_eur"]) / tail_weight.sum())})
    return results


def run(args):
    metadata = json.loads((args.replay / "run.json").read_text(encoding="utf-8"))
    config, spec = metadata["rolling_continuous"], metadata["auction_stack"]
    with args.archive.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != config["archive_sha256"]:
            raise ValueError("Use the same trade archive as the original replay")
    if RECENT not in spec["strategies"]:
        raise ValueError("The original replay needs the rolling recent-price strategy and its frozen day-ahead forecast")
    first, last = args.start or metadata["test_start"], args.end or metadata["test_end"]
    if not metadata["calibration_end"] < first <= last <= metadata["test_end"] or first < metadata["test_start"]:
        raise ValueError("Select held-out dates within the original replay")
    settings = {**metadata, "test_start": first, "test_end": last}
    asset_config = json.loads(args.asset_config.read_text(encoding="utf-8-sig")) if args.asset_config else {}
    if set(asset_config).difference(("battery", "costs", "charges")):
        raise ValueError("Asset settings may contain battery, costs and charges")
    battery = Battery(**{**metadata["battery"], **asset_config.get("battery", {})})
    costs = TradingCosts(**{**metadata["costs"], **asset_config.get("costs", {})})
    original = Charges(costs.revenue_tax_fraction, 0., 0., costs.revenue_tax_markets)
    scenario = Charges(**asset_config.get("charges", {}))
    cases = [("Original", original, original.apply(costs)), ("IVPEE and tolls", scenario, scenario.apply(costs))]
    auctions = AuctionAssumptions(**spec["assumptions"])
    guard = metadata.get("day_ahead_fill_guard", {})
    guard_options = {"minimum_day_ahead_fill": guard.get("minimum_fraction", 1.),
                     "day_ahead_recovery_periods": guard.get("recovery_periods")}
    continuous = replace(auctions, fee_eur_mwh=config["fee_eur_mwh"], opposing_volume_share=config["volume_share"],
                         quote_buffer_eur_mwh=config["quote_buffer_eur_mwh"])
    risk, tolerance = spec["risk_weight"], spec["max_terminal_error_mwh"]
    day_ahead_import_fee = metadata.get("day_ahead_final_import_fee_eur_mwh", 0.)
    expected_inputs = config.get("market_inputs_sha256")
    market_paths = market_input_paths(args, config.get("market_input_paths"))
    (auction_data, esios, gas), fingerprints = read_market_inputs(**market_paths, expected=expected_inputs)
    for frame in (auction_data, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    stages = {market: fit_auction(auction_data, esios, gas, market, imbalance, settings)[0] for market in AUCTIONS}
    history = recovery_history(imbalance, auction_data)
    saved = pd.read_csv(args.replay / "dispatch.csv", parse_dates=["date"])
    saved = saved.loc[saved["date"].between(first, last)].copy()
    saved["delivery_utc"] = pd.to_datetime(saved["delivery_utc"], utc=True, format="mixed")
    source = saved.loc[saved["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    if not pd.DatetimeIndex(source["date"].unique()).equals(pd.date_range(first, last)):
        raise ValueError("The original forecasts must cover all evaluation days")
    original_cash = saved.loc[saved["strategy"].eq(RECENT)].groupby("date")["net_eur"].sum()
    solver = make_solver(args.solver)
    oracle = make_solver(solver[0])
    oracle[1].options["TimeLimit" if solver[0] == "gurobi" else "time_limit"] = args.time_limit
    records, details, orders = [], [], []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        for day, rows in source.groupby("date", sort=True):
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            if (not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))) or day not in names
                    or not rows["duration_minutes"].eq(15).all() or not np.isfinite(rows["q50"]).all()):
                raise ValueError(f"{day:%Y-%m-%d}: five-market comparison needs full forecasts and a continuous tape")
            rows = rows.drop(columns=imbalance.columns, errors="ignore").join(imbalance, on="delivery_utc", validate="one_to_one")
            rows = rows.drop(columns=[key for key in rows if key.startswith(("ida", "continuous_", "da_revenue_"))])
            rows = rows.reset_index(drop=True)
            asset = battery_for_delivery(battery, rows)
            prices = rows["price_eur_mwh"].to_numpy()
            up, down = rows[["imbalance_up", "imbalance_down"]].to_numpy().T
            recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
            preceding = names.get(day - pd.Timedelta(days=1)) if config.get("prior_session_tape") else None
            tape, _ = read_tape(book, names[day], timeline, prior_session=preceding)
            quote_quantiles = tuple(spec.get("quote_quantiles", ()))
            batches = tuple(available_batches(day, timeline, stages, tape, prices, asset, auctions, continuous,
                                               config["slippage_eur_mwh"], quote_quantiles=quote_quantiles))
            hours, premiums = np.full(len(rows), .25), recovery_premiums(history, day)
            for label, charges, scenario_costs in cases:
                day_ahead_costs = replace(scenario_costs, import_eur_mwh=scenario_costs.import_eur_mwh + day_ahead_import_fee)
                dispatch = solve_dispatch(rows["q50"].to_numpy(), hours, asset, day_ahead_costs, solver, **guard_options)
                baseline = rows.assign(imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh)
                traded, fills = replay_day(baseline, day, stages, tape, premiums, asset, scenario_costs, auctions,
                                           continuous, solver, risk, tolerance, RECENT, config["slippage_eur_mwh"],
                                           quote_quantiles=quote_quantiles, quote_seconds=spec.get("quote_seconds", 5.))
                tape_orders = pd.DataFrame(fills, columns=list(fills[0]) if fills else
                                           ["delivery_utc", "decision_utc", "filled_mwh", "limit_eur_mwh"])
                check_continuous_fills(day, timeline, baseline, traded, batches, tape_orders, continuous.fee_eur_mwh)
                tax = verify_cash(traded)
                toll = traded["imported_mwh"] * charges.import_toll_eur_mwh + traded["exported_mwh"] * charges.export_toll_eur_mwh
                hindsight = solve_benchmark(prices, up, down, batches, recovery, tolerance, asset, scenario_costs,
                                            auctions.final_import_fee_eur_mwh, oracle, fractional_lots=args.fractional_lots,
                                            fallback_solver=solver, **guard_options)
                profit = float(traded["net_eur"].sum())
                floor = max(profit, hindsight.feasible_eur) if hindsight.feasible_eur is not None else profit
                if floor > hindsight.upper_eur + .02:
                    raise RuntimeError(f"{day:%Y-%m-%d}: foresight could not cover the same feasible bids")
                records.append({"date": day.date().isoformat(), "case": label, "strategy_eur": profit,
                                "foresight_feasible_eur": floor, "foresight_upper_eur": max(floor, hindsight.upper_eur),
                                "saved_original_eur": original_cash.at[day], "revenue_tax_eur": tax.sum(), "additional_toll_eur": toll.sum()})
                details.append(traded.assign(case=label, revenue_tax_eur=tax, additional_toll_eur=toll))
                orders.extend({**entry, "date": day.date().isoformat(), "case": label} for entry in fills)
                print(f"{day:%Y-%m-%d} {label} strategy {profit:.2f}, hindsight {floor:.2f} to {hindsight.upper_eur:.2f}", flush=True)
    ledger = pd.DataFrame(records)
    original_rows = ledger.loc[ledger["case"].eq("Original")]
    baseline_differences = original_rows["strategy_eur"] - original_rows["saved_original_eur"]
    report = {"first": first, "last": last, "days": len(source["date"].unique()), "solver": solver[0],
              "fractional_lots": args.fractional_lots, "time_limit_seconds": args.time_limit,
              "tape_sha256": config["archive_sha256"], "original_replay": args.replay.name, "battery": asdict(battery),
              "train_end": metadata["train_end"], "calibration_end": metadata["calibration_end"],
              "market_inputs_sha256": fingerprints, "market_inputs_verified_against_replay": expected_inputs is not None,
              "revenue_basis": "Positive sale remuneration on enabled market trades before fees, applied per fill; imbalance excluded",
              "baseline_difference_eur": float(baseline_differences.sum()),
              "max_daily_baseline_difference_eur": float(baseline_differences.abs().max()),
              "comparison": summarize(ledger, cases)}
    if guard:
        report["day_ahead_fill_guard"] = guard
    for name, frame in (("five_market_tax_daily.csv", ledger), ("dispatch.csv", pd.concat(details, ignore_index=True)),
                        ("orders.csv", pd.DataFrame(orders, columns=[*ORDER_COLUMNS, "date", "case"]))):
        atomic_write(args.output / name, frame.to_csv(index=False).encode())
    encoded = json.dumps(report, indent=2, allow_nan=False)
    atomic_write(args.output / "five_market_revenue_tax.json", encoded.encode())
    print(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key, path in {"replay": "runs/rolling_continuous_august_extended", "output": "runs/five_market_revenue_tax_august",
                      "archive": "data/fresh/november24/trades_202608.zip"}.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(path))
    for key in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{key}", type=Path, help="Use this file instead of the recorded rolling input")
    parser.add_argument("--asset-config", type=Path)
    parser.add_argument("--start")
    parser.add_argument("--end")
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    parser.add_argument("--time-limit", type=float, default=10.)
    parser.add_argument("--fractional-lots", action="store_true")
    args = parser.parse_args()
    if not 0 < args.time_limit < np.inf or args.output.resolve() == args.replay.resolve():
        parser.error("Use a positive finite solver limit and a separate output directory")
    run(args)


if __name__ == "__main__":
    main()
