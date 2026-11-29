"""Compare market participation on identical dates, assets, and costs."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from dataclasses import asdict, replace
from datetime import date
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, fit_auction
from .day_ahead_guard_study import assert_limits
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver, solve_dispatch
from .five_market_benchmark import available_batches, check_continuous_fills, solve_benchmark
from .five_market_revenue_tax import verify_cash
from .ida1 import AuctionAssumptions
from .market import Market, continuous_gate
from .market_inputs import MARKET_INPUT_DEFAULTS, market_input_paths, read_market_inputs
from .omie import atomic_write
from .rolling_continuous import RECENT, archive_days, read_tape, recovery_history, recovery_premiums, replay_day

MARKET_CASES = ((), (Market.IDA1,), (Market.IDA2,), (Market.IDA3,),
                (Market.IDA1, Market.IDA2), (Market.IDA1, Market.IDA3), (Market.IDA2, Market.IDA3), AUCTIONS)


def record_case(day, case, trading, bottom, top):
    floor = max(trading, bottom) if bottom is not None else trading
    if floor > top + .02:
        raise RuntimeError(f"{day:%Y-%m-%d}, case {case}: the benchmark excludes a feasible trading policy")
    return {"date": day.date().isoformat(), "case": case, "strategy_eur": trading,
            "foresight_feasible_eur": floor, "foresight_upper_eur": max(floor, top)}


def day_cases(day, rows, stages, tape, premiums, battery, costs, auction, continuous, solver, benchmark,
              risk, tolerance, slippage, include_continuous, *, only_full=False):
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))) or not rows["duration_minutes"].eq(15).all():
        raise ValueError(f"{day:%Y-%m-%d}: incomplete quarter-hour delivery timeline")
    price, up, down = rows[["price_eur_mwh", "imbalance_up", "imbalance_down"]].to_numpy().T
    if not np.isfinite([price, up, down]).all():
        raise ValueError(f"{day:%Y-%m-%d}: missing clearing or imbalance prices")
    available = tuple(available_batches(day, timeline, stages, tape, price, battery, auction, continuous, slippage))
    recovery = timeline.searchsorted(pd.Timestamp(continuous_gate(timeline[-1])))
    hours = np.full(len(rows), .25)
    da_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + auction.final_import_fee_eur_mwh)
    da_oracle = float(solve_dispatch(price, hours, battery, da_costs, solver).settle(price, da_costs, hours=hours).sum())
    cases = [*MARKET_CASES, AUCTIONS] if include_continuous else MARKET_CASES
    eligible = [(len(cases), AUCTIONS)] if only_full else enumerate(cases, start=1)
    for case, allowed in eligible:
        use_tape = case == 9
        mode = RECENT if use_tape else None
        plan, fills = replay_day(rows, day, stages, tape if use_tape else {}, premiums, battery, costs, auction,
                                 continuous, solver, risk, tolerance, mode, slippage, eligible_auctions=allowed)
        for market in AUCTIONS:
            if market not in allowed:
                for suffix in ("trade_eur", "fee_eur", "revenue_tax_eur"):
                    plan[f"{market.lower()}_{suffix}"] = 0.
        verify_cash(plan)
        assert_limits(plan, battery)
        profit = float(plan["net_eur"].sum())
        if not allowed:
            yield record_case(day, case, profit, da_oracle, da_oracle)
            continue
        batches = available if use_tape else tuple(batch for batch in available if batch.market in allowed)
        if only_full:
            by_market = {(batch.market, order.period): order for batch in batches if batch.market in AUCTIONS
                         for order in batch.orders}
            for market in allowed:
                fills_mwh = plan[f"{market.lower()}_filled_mwh"].to_numpy()
                for period in np.flatnonzero(np.abs(fills_mwh) > 1e-8):
                    order = by_market.get((market, period))
                    fill = fills_mwh[period]
                    if order is None or fill > order.sell_mwh + 1e-8 or -fill > order.buy_mwh + 1e-8:
                        raise RuntimeError(f"{day:%Y-%m-%d}: the benchmark cannot reproduce a {market} fill")
        if use_tape:
            orders = pd.DataFrame(fills) if fills else pd.DataFrame({"delivery_utc": pd.DatetimeIndex([], tz="UTC")})
            check_continuous_fills(day, timeline, rows, plan, batches, orders, continuous.fee_eur_mwh)
        bound = solve_benchmark(price, up, down, batches, recovery, tolerance, battery, costs,
                                auction.final_import_fee_eur_mwh, benchmark, fallback_solver=solver)
        best = da_oracle if bound.feasible_eur is None else max(da_oracle, bound.feasible_eur)
        record = record_case(day, case, profit, best, bound.upper_eur)
        if only_full:
            record["auction_filled_mwh"] = float(sum(plan[f"{market.lower()}_filled_mwh"].abs().sum() for market in allowed))
            record["continuous_filled_mwh"] = float(sum(abs(order["filled_mwh"]) for order in fills))
        yield record


def run(args):
    baseline = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    first, last = args.start or baseline["test_start"], args.end or baseline["test_end"]
    if not baseline["calibration_end"] < first <= last <= baseline["test_end"] or first < baseline["test_start"]:
        raise ValueError("Choose held-out dates within the day-ahead run")
    if baseline["market"] != "Day-ahead" or "day_ahead_fill_guard" in baseline:
        raise ValueError("Use a day-ahead study baseline with the standard fill assumption")
    wanted = pd.date_range(first, last)
    if args.delivery_dates:
        selected = pd.DatetimeIndex(pd.to_datetime(json.loads(args.delivery_dates.read_text(encoding="utf-8"))))
        if not selected.is_unique or not selected.isin(wanted).all() or selected.empty:
            raise ValueError("Select unique delivery dates inside the benchmark range")
        wanted = selected.sort_values()
    inputs, fingerprints = read_market_inputs(**market_input_paths(args), expected=baseline["day_ahead_market_inputs_sha256"],
                                              reference="day-ahead run")
    auctions, esios, gas = inputs
    for frame in auctions, esios:
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    imbalance = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    settings = {**baseline, "test_start": first, "test_end": last}
    stages, metrics = {}, {}
    for market in AUCTIONS:
        stages[market], metrics[market] = fit_auction(auctions, esios, gas, market, imbalance, settings)
    ledger = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"], low_memory=False)
    ledger = ledger.loc[ledger["strategy"].eq("Median forecast") & ledger["date"].isin(wanted)].copy()
    ledger["delivery_utc"] = pd.to_datetime(ledger["delivery_utc"], utc=True, format="mixed")
    ledger = ledger.sort_values("delivery_utc").join(imbalance, on="delivery_utc", validate="many_to_one")
    if not pd.DatetimeIndex(ledger["date"].unique()).equals(wanted):
        raise ValueError("The baseline is missing a selected delivery day")
    battery, costs = Battery(**baseline["battery"]), TradingCosts(**baseline["costs"])
    auction = AuctionAssumptions(**baseline["auction_assumptions"])
    continuous = replace(auction, quote_buffer_eur_mwh=3.)
    history = recovery_history(imbalance, auctions) if args.archive else None
    solver, benchmark = make_solver(args.solver), make_solver(args.solver)
    benchmark[1].options["TimeLimit" if benchmark[0] == "gurobi" else "time_limit"] = args.time_limit
    data, fingerprint = [], None
    if args.archive:
        with args.archive.open("rb") as source:
            fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
    with (ZipFile(args.archive) if args.archive else nullcontext()) as archive:
        members = archive_days(archive) if archive else {}
        for day, rows in ledger.groupby("date", sort=True):
            timeline = pd.DatetimeIndex(rows["delivery_utc"])
            asset = battery_for_delivery(battery, rows)
            tape, premiums = {}, np.zeros(2)
            if archive:
                prior = day - pd.Timedelta(days=1)
                if day not in members or prior not in members:
                    raise ValueError(f"{day:%Y-%m-%d}: missing current or prior continuous trade session")
                tape, _ = read_tape(archive, members[day], timeline, prior_session=members[prior])
                premiums = recovery_premiums(history, day)
            rows = rows.reset_index(drop=True)
            if args.share_sweep:
                for percent in args.share_sweep:
                    shared_auction = auction if archive else replace(auction, opposing_volume_share=percent / 100)
                    shared_tape = replace(continuous, opposing_volume_share=percent / 100) if archive else continuous
                    record, = day_cases(day, rows, stages, tape, premiums, asset, costs, shared_auction, shared_tape,
                                        solver, benchmark, baseline["risk_weight"], 2., 2., bool(archive), only_full=True)
                    data.append({"volume_share_percent": percent, **record})
            else:
                data.extend(day_cases(day, rows, stages, tape, premiums, asset, costs, auction, continuous,
                                      solver, benchmark, baseline["risk_weight"], 2., 2., bool(archive)))
            csv = pd.DataFrame(data).to_csv(index=False).encode("utf-8")
            atomic_write(args.output / "market_access_daily.csv", csv)
            tested = f"{len(args.share_sweep)} fill caps" if args.share_sweep else f"cases 1–{9 if archive else 8}"
            print(f"Compared {tested} on {day:%Y-%m-%d}", flush=True)
    report = {"first": first, "last": last, "delivery_dates": wanted.strftime("%Y-%m-%d").tolist(),
              "solver": solver[0], "benchmark_time_limit_seconds": args.time_limit,
              "market_inputs_sha256": fingerprints, "archive_sha256": fingerprint,
              "training_end": baseline["train_end"], "calibration_end": baseline["calibration_end"],
              "battery": asdict(battery), "costs": asdict(costs), "auction_assumptions": asdict(auction),
              "continuous_assumptions": asdict(continuous) if fingerprint else None,
              "risk_weight": baseline["risk_weight"], "auction_forecasts": metrics}
    if args.share_sweep:
        report.update(volume_share_grid_percent=args.share_sweep, varied_market="continuous" if args.archive else "auctions")
    atomic_write(args.output / "market_access.json", json.dumps(report, indent=2, allow_nan=False).encode("utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in (*MARKET_INPUT_DEFAULTS, "archive", "delivery-dates"):
        parser.add_argument(f"--{key}", type=Path)
    for key in ("start", "end"):
        parser.add_argument(f"--{key}", type=lambda value: date.fromisoformat(value).isoformat())
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    parser.add_argument("--time-limit", type=float, default=2.)
    parser.add_argument("--share-sweep", type=float, nargs="+", metavar="PERCENT",
                        help="Test fill caps as percentages for the three auctions, or for continuous when an archive is supplied")
    args = parser.parse_args()
    if not np.isfinite(args.time_limit) or args.time_limit <= 0:
        parser.error("Use a positive hindsight solver time limit")
    if args.share_sweep and (len(set(args.share_sweep)) != len(args.share_sweep)
                             or any(not np.isfinite(share) or not 0 < share <= 100 for share in args.share_sweep)):
        parser.error("Fill caps must be distinct percentages above zero and at most 100")
    if args.share_sweep:
        args.share_sweep.sort()
    run(args)


if __name__ == "__main__":
    main()
