"""Replay continuous intraday trading between auctions through final market close."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .auction_history import confirmed_issues
from .auction_stack import AUCTIONS, STACK_LABELS, bid_at_gate, fit_auction, recorded_ida1, settle
from .continuous import SPAIN, TRADE_NUMBER, execute_order
from .dispatch import Battery, TradingCosts, battery_for_delivery, make_solver
from .forecast import QUANTILES
from .ida1 import AuctionAssumptions, BASELINE, estimate_bid_economics, make_bids, scheduled_dispatch
from .market import MADRID, Market, continuous_gate
from .omie import atomic_write
from .reserve_activation import activation_ledger

RECENT = "Continuous trading with recent prices"
ANCHOR = "Continuous trading with day-ahead prices"
CALIBRATED = "Continuous trading with calibrated prices"
ADAPTIVE = "Continuous trading with optimized limits"
CONTINUOUS_QUOTE_LEVELS = (.25, .50, .75, .90)
STEP = pd.Timedelta(minutes=30)
LOOKBACK = pd.Timedelta(hours=1)
LOOKAHEAD = pd.Timedelta(hours=4)
LATENCY = pd.Timedelta(seconds=1)
ORDER_COLUMNS = ["strategy", "delivery_utc", "decision_utc", "expiry_utc", "last_observation_utc", "forecast_eur_mwh",
                 "bid_mw", "limit_eur_mwh", "filled_mwh", "trade_eur", "fee_eur", "quote_solver_status"]


def archive_days(book):
    names = {}
    for name in book.namelist():
        stem, _, version = Path(name).name.partition(".")
        if stem.startswith("trades_") and stem[7:].isdigit() and len(stem) == 15 and version.isdigit():
            day = pd.to_datetime(stem[7:], format="%Y%m%d")
            if day not in names or int(version) > names[day][0]:
                names[day] = int(version), name
    return {day: name for day, (_, name) in names.items()}


def read_tape(book, name, timeline, *, prior_session=None):
    contracts = [f"{local:%Y%m%d %H:%M}-{end:%Y%m%d %H:%M}"
                 for local, end in zip(timeline.tz_convert(MADRID), (timeline + pd.Timedelta(minutes=15)).tz_convert(MADRID), strict=True)]
    counts = Counter(contracts)
    by_contract = {contract: t for t, contract in enumerate(contracts) if counts[contract] == 1}
    sessions = [name] if prior_session is None else [prior_session, name]
    records = []
    for session in sessions:
        with book.open(session) as source:
            records.append(pd.read_csv(source, sep=";", encoding="latin-1", skiprows=2, header=None, skipfooter=1,
                                       engine="python", usecols=[1, 4, 7, 8, 9, 10], dtype=str))
    trades = pd.concat(records, ignore_index=True)
    trades.columns = ["contract", "buy_area", "sell_area", "price", "mw", "stamp"]
    trades = trades.loc[trades["contract"].isin(by_contract) & trades["buy_area"].eq(SPAIN) & trades["sell_area"].eq(SPAIN)].copy()
    for field in ("price", "mw"):
        value = trades[field]
        if not value.str.fullmatch(TRADE_NUMBER, na=False).all():
            raise ValueError(f"Invalid continuous trade {field} in {name}")
        trades[field] = pd.to_numeric(value.str.replace(".", "", regex=False).str.replace(",", ".", regex=False), errors="raise")
    if not np.isfinite(trades[["price", "mw"]].to_numpy()).all() or trades["mw"].le(0).any():
        raise ValueError(f"Invalid continuous trade price or size in {name}")
    stamps = pd.to_datetime(trades["stamp"], format="%d/%m/%Y %H:%M:%S", errors="coerce")
    # Date-only entries and ambiguous clock times lack a defensible observation time.
    trades["utc"] = stamps.dt.tz_localize(MADRID, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    untimed = int(trades["utc"].isna().sum())
    trades = trades.dropna(subset=["utc"]).sort_values("utc")
    tape = {by_contract[contract]: (pd.DatetimeIndex(rows["utc"]).as_unit("ns").asi8,
                                   rows["price"].to_numpy(), rows["mw"].to_numpy())
            for contract, rows in trades.groupby("contract", sort=False)}
    return tape, untimed


def price_snapshot(tape, anchor, eligible, decision, *, use_recent, market_open_since=None):
    """Estimate executable-price distributions and activity using prints visible before the decision."""
    quantiles = np.broadcast_to(anchor[:, None], (len(anchor), len(QUANTILES))).copy()
    volume = np.zeros(len(anchor))
    observed_at = {}
    earliest = decision - LOOKBACK
    if market_open_since is not None:
        earliest = max(earliest, market_open_since)
    for t in np.flatnonzero(eligible):
        if t not in tape:
            continue
        stamps, prices, mw = tape[t]
        start, end = np.searchsorted(stamps, [earliest.value, decision.value], side="left")
        if end - start < 2:
            continue
        history, weights = prices[start:end], mw[start:end]
        order = np.argsort(history)
        ranks = (np.cumsum(weights[order]) - 0.5 * weights[order]) / weights.sum()
        distribution = np.interp(QUANTILES, ranks, history[order])
        quantiles[t] = distribution if use_recent else distribution - distribution[4] + anchor[t]
        volume[t] = weights.sum() * (STEP / LOOKBACK)
        observed_at[t] = pd.Timestamp(stamps[end - 1], unit="ns", tz="UTC")
    return quantiles, np.column_stack([volume, volume]), observed_at


def continuous_windows(timeline, tape, start, stop, anchor, share, *, use_recent, require_reopening_prints):
    closes = pd.DatetimeIndex([continuous_gate(stamp) for stamp in timeline])
    for decision in pd.date_range(start.ceil(STEP), stop, freq=STEP, inclusive="left"):
        eligible = (closes > decision + LATENCY) & (timeline < decision + LOOKAHEAD)
        quantiles, volume, observed = price_snapshot(tape, anchor, eligible, decision, use_recent=use_recent,
                                                     market_open_since=start if require_reopening_prints else None)
        if (volume * share >= 0.1 - 1e-8).any():
            yield decision, quantiles, volume, observed, closes


def fills_in_window(tape, product, decision, expiry, offered_mw, limit, share, slippage):
    stamps, prices, mw = tape[product]
    first, last = np.searchsorted(stamps, [(decision + LATENCY).value, expiry.value], side="left")
    eligible_trades = zip(stamps[first:last], prices[first:last], mw[first:last], strict=True)
    return execute_order(eligible_trades, offered_mw, limit, share, slippage)


def reopening_time(stage, gate):
    return reopening_after(gate, stage[0]["ida_published_at"].max())


def reopening_after(gate, reported):
    normal = gate + pd.Timedelta(minutes=20)
    return normal if pd.isna(reported) else max(normal, reported)


def recovery_history(settlement, auctions):
    history = settlement.reset_index()
    local = history["delivery_utc"].dt.tz_convert(MADRID)
    history["date"], history["quarter"] = local.dt.tz_localize(None).dt.normalize(), local.dt.hour * 4 + local.dt.minute // 15
    da = auctions.loc[auctions["market"].eq(Market.DAY_AHEAD), ["delivery_utc", "price_eur_mwh"]]
    return history.merge(da.rename(columns={"price_eur_mwh": "da_price"}), on="delivery_utc", validate="one_to_one")


def recovery_premiums(history, day):
    previous = history.loc[history["date"].between(day - pd.Timedelta(days=31), day - pd.Timedelta(days=3))
                           & history["quarter"].ge(92)]
    spreads = pd.DataFrame({"deficit": previous["imbalance_down"] - previous["da_price"],
                            "surplus": previous["da_price"] - previous["imbalance_up"]}).dropna()
    if len(spreads) < 40:
        raise ValueError("Continuous recovery pricing needs ten days of earlier imbalance observations")
    return spreads.quantile(0.75).clip(lower=0).to_numpy()


def forecast_recovery_prices(history, day, timeline, day_ahead, recovery_start):
    """Price late imbalance from older signed spreads at the same local quarter-hour."""
    names = ["imbalance_up", "imbalance_down"]
    previous = history.loc[history["date"].between(day - pd.Timedelta(days=31), day - pd.Timedelta(days=3))].copy()
    spreads = previous[names].sub(previous["da_price"], axis=0).groupby(previous["quarter"])
    late = timeline[recovery_start:].tz_convert(MADRID)
    quarters = late.hour * 4 + late.minute // 15
    prices = np.full((len(timeline), 2), np.nan)
    rates = spreads.median().reindex(quarters).where(spreads.count().reindex(quarters, fill_value=0).ge(10))
    prices[recovery_start:] = np.asarray(day_ahead[recovery_start:])[:, None] + rates.to_numpy()
    return prices


def reserve_award_time(day):
    normal = datetime.combine(day.date() - timedelta(days=1), time(16, 30), MADRID)
    return pd.Timestamp(normal).tz_convert("UTC")


def replay_windows(schedule, cash, entries, timeline, tape, start, stop, known_at, battery, costs,
                   assumptions, solver, risk, tolerance, recovery_start, anchor, premiums, mode, slippage,
                   *, require_reopening_prints=False, reserve=None, activation_observer=None, price_model=None,
                   quote_seconds=2.):
    hours = np.full(len(timeline), 0.25)
    for decision, quantiles, volume, observed, closes in continuous_windows(
        timeline, tape, start, stop, anchor, assumptions.opposing_volume_share, use_recent=mode in (RECENT, CALIBRATED, ADAPTIVE),
        require_reopening_prints=require_reopening_prints,
    ):
        if known_at is not None and (pd.isna(known_at) or known_at >= decision):
            continue
        position, active_reserve = schedule, reserve
        corrective = False
        if activation_observer is not None:
            position, active_reserve, feasible = activation_observer.planning_position(
                schedule, timeline, decision, battery, recovery_start, tolerance, "Continuous",
            )
            corrective = not feasible and activation_observer.corrective_trades
            if not feasible and not corrective:
                continue
        paths, activity = quantiles.T, None
        if price_model is not None:
            quantiles, paths, activity = price_model(timeline, decision, stop, closes, anchor, quantiles, volume, observed)
        economics = estimate_bid_economics(anchor, quantiles, paths, volume, premiums, battery, costs, assumptions,
                                          settle_at_limit=True, execution_buffer=slippage, activity_paths=activity)
        audit = {}
        if corrective:
            offered, limits = activation_observer.quote_correction(position, hours, battery, economics, active_reserve,
                                                                    recovery_start, tolerance, solver, costs, assumptions, risk)
            fills = np.zeros(len(timeline))
        else:
            choices = ()
            if mode == ADAPTIVE:
                choices = tuple(estimate_bid_economics(
                    anchor, quantiles, paths, volume, premiums, battery, costs, assumptions,
                    acceptance_quantile=q, settle_at_limit=True, execution_buffer=slippage, activity_paths=activity,
                ) for q in CONTINUOUS_QUOTE_LEVELS)
            planned = scheduled_dispatch(position, hours, battery, solver)
            offered, limits = make_bids(planned, hours, quantiles, battery, costs, assumptions, solver, economics,
                                       risk, tolerance, recovery_start=recovery_start, reserve=active_reserve,
                                       quote_options=choices, quote_audit=audit, quote_seconds=quote_seconds)
        for t in np.flatnonzero(offered):
            expiry = min(decision + STEP, stop, closes[t])
            fill = fills_in_window(tape, t, decision, expiry, offered[t], limits[t], assumptions.opposing_volume_share, slippage)
            value = fill * limits[t]
            fee = abs(fill) * assumptions.fee_eur_mwh
            schedule[t] += fill
            cash[t] += value - fee
            if corrective:
                fills[t] = fill
            entries.append({"strategy": mode, "delivery_utc": timeline[t], "decision_utc": decision, "expiry_utc": expiry,
                            "last_observation_utc": observed[t], "forecast_eur_mwh": quantiles[t, 4],
                            "bid_mw": offered[t], "limit_eur_mwh": limits[t], "filled_mwh": fill,
                            "trade_eur": value, "fee_eur": fee, "quote_solver_status": audit.get("status")})
        if corrective:
            activation_observer.record_correction(position, active_reserve, hours, battery, recovery_start, tolerance, offered, fills)


def replay_day(rows, day, stages, tape, premiums, battery, costs, assumptions, continuous_assumptions, solver,
               risk, tolerance, mode, slippage, *, reserve=None, reserve_known_at=None, ida1_snapshot=None,
               recovery_start=None, activation_observer=None, quote_quantiles=(), quote_seconds=5., price_model=None,
               continuous_quote_seconds=2.):
    timeline = pd.DatetimeIndex(rows["delivery_utc"])
    if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date()))):
        raise ValueError(f"Incomplete delivery schedule for {day:%Y-%m-%d}")
    anchor = rows["price_eur_mwh"].to_numpy()
    earliest_auction = stages[Market.IDA1][day][0].reindex(timeline)
    if not np.allclose(anchor, earliest_auction["da_price"], rtol=0, atol=1e-8):
        raise ValueError(f"Stored day-ahead prices differ from the market archive for {day:%Y-%m-%d}")
    da = rows["exported_mwh"].to_numpy() - rows["imported_mwh"].to_numpy()
    schedule = da.copy()
    cash = np.zeros(len(schedule))
    final_close = pd.Timestamp(continuous_gate(timeline[-1]))
    ordinary_recovery = timeline.searchsorted(final_close)
    if recovery_start is None:
        recovery_start = ordinary_recovery
    elif mode:
        recovery_start = max(ordinary_recovery, recovery_start)
    if activation_observer is not None and (reserve is None or activation_observer.reserve is not reserve):
        raise ValueError("The charge observer requires the cleared reserve used by the replay")
    if (mode == CALIBRATED) != (price_model is not None):
        raise ValueError("Calibrated continuous replay requires its fitted price model")
    if reserve is not None:
        recovery_start = max(recovery_start, reserve.recovery_start)
        if reserve_known_at is None:
            reserve_known_at = reserve_award_time(day)
        reserve_known_at = pd.Timestamp(reserve_known_at)
        if reserve_known_at.utcoffset() is None or reserve_known_at >= stages[Market.IDA2][day][0]["gate"].iat[0]:
            raise ValueError("The reserve replay requires a confirmed award timestamp before IDA2")
    issue, reopening, auction_ledger, entries = None, None, {}, []
    day_ahead = earliest_auction["volume_report_issued_at"]
    published = confirmed_issues(day_ahead, Market.DAY_AHEAD.auction_gate(day.date()))
    day_ahead_known = published.max() if published.notna().all() else pd.NaT
    for market in AUCTIONS:
        gate = pd.Timestamp(market.intraday_gate(day.date())).tz_convert("UTC")
        if mode and reopening is not None and pd.notna(day_ahead_known):
            start = max(reopening, day_ahead_known, reserve_known_at) if reserve is not None else max(reopening, day_ahead_known)
            replay_windows(schedule, cash, entries, timeline, tape, start, gate, issue, battery, costs,
                           continuous_assumptions, solver, risk, tolerance, recovery_start,
                           anchor, premiums, mode, slippage, require_reopening_prints=True, reserve=reserve,
                           activation_observer=activation_observer, price_model=price_model, quote_seconds=continuous_quote_seconds)
        stage = stages[market][day]
        if market == Market.IDA1 and ida1_snapshot is not None:
            fill, value, new_ledger, issue = recorded_ida1(timeline, da, ida1_snapshot)
        else:
            fill, value, new_ledger, issue = bid_at_gate(
                market, stage, timeline, schedule, battery, costs, assumptions, solver, risk, issue, tolerance,
                recovery_start=ordinary_recovery if market == Market.IDA1 else recovery_start,
                reserve=reserve if market != Market.IDA1 else None,
                activation_observer=activation_observer if market != Market.IDA1 else None,
                quote_quantiles=quote_quantiles,
                quote_seconds=quote_seconds,
            )
        schedule += fill
        cash += value
        auction_ledger.update(new_ledger)
        reopening = reopening_time(stage, gate)
    if mode and pd.notna(day_ahead_known):
        replay_windows(schedule, cash, entries, timeline, tape, max(reopening, day_ahead_known), final_close, issue, battery, costs,
                       continuous_assumptions, solver, risk, tolerance, recovery_start,
                       anchor, premiums, mode, slippage, require_reopening_prints=True, reserve=reserve,
                       activation_observer=activation_observer, price_model=price_model, quote_seconds=continuous_quote_seconds)
    if activation_observer is None:
        physical = settle(rows, da, schedule, cash, battery, costs, assumptions, solver, recovery_start)
    else:
        awards = np.column_stack((reserve.up_mw, reserve.down_mw))
        profile = (activation_observer.fractions, activation_observer.rates)
        activation_observer.result, activated = activation_ledger(rows.assign(scheduled_mwh=schedule), awards, profile, battery,
                                                                 costs, recovery_start, export_first=activation_observer.export_first)
        activated["final_import_fee_eur"] = np.maximum(-schedule, 0) * assumptions.final_import_fee_eur_mwh
        activated["da_trade_eur"] = da * anchor
        activated["net_eur"] = (activated["da_trade_eur"] + cash + activated["activation_eur"] + activated["imbalance_eur"]
                              - activated[["final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]].sum(axis=1))
        physical = activated.drop(columns="delivery_utc")
    labels = {"bid_mw": "continuous_bid_mw", "filled_mwh": "continuous_filled_mwh", "trade_eur": "continuous_trade_eur",
              "fee_eur": "continuous_fee_eur"}
    data = rows.assign(**physical, **auction_ledger, strategy=mode or STACK_LABELS[-1])
    if entries:
        grouped = pd.DataFrame(entries).groupby("delivery_utc")
        data = data.assign(**{label: grouped[key].sum().reindex(timeline, fill_value=0).to_numpy() for key, label in labels.items()},
                           continuous_limit_eur_mwh=grouped["limit_eur_mwh"].last().reindex(timeline).to_numpy())
    else:
        data = data.assign(**{label: 0. for label in labels.values()}, continuous_limit_eur_mwh=np.nan)
    return data, entries


def run(args):
    metadata = json.loads((args.baseline / "run.json").read_text(encoding="utf-8"))
    source = metadata["auction_stack"]
    asset, costs = Battery(**metadata["battery"]), TradingCosts(**metadata["costs"])
    assumptions = AuctionAssumptions(**source["assumptions"])
    continuous_assumptions = replace(assumptions, fee_eur_mwh=args.fee, opposing_volume_share=args.share,
                                     quote_buffer_eur_mwh=args.limit_buffer)
    tolerance, risk = source.get("max_terminal_error_mwh"), source["risk_weight"]
    if tolerance is None:
        raise ValueError("Use an auction baseline with an explicit terminal charge tolerance")
    solver = make_solver(args.solver)
    comparison = ADAPTIVE if args.adaptive_quotes else ANCHOR
    dispatch = pd.read_csv(args.baseline / "dispatch.csv", parse_dates=["date"])
    dispatch["delivery_utc"] = pd.to_datetime(dispatch["delivery_utc"], utc=True, format="mixed")
    baseline = dispatch.loc[dispatch["strategy"].eq(BASELINE)].sort_values("delivery_utc")
    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    settlement = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]

    output, orders = [], []
    untimed_trades, missing_prior = 0, []
    with ZipFile(args.archive) as book:
        names = archive_days(book)
        matched = sorted(set(baseline["date"]).intersection(names))
        matched = [day for day in matched if (args.start is None or day.date() >= args.start)
                   and (args.end is None or day.date() <= args.end)]
        if not matched:
            raise ValueError("Continuous archive and auction replay have no matching dates")
        settings = {**metadata, "test_start": matched[0].date().isoformat(), "test_end": matched[-1].date().isoformat()}
        stages = {market: fit_auction(auctions, esios, gas, market, settlement, settings)[0] for market in AUCTIONS}
        history = recovery_history(settlement, auctions)
        for day, rows in baseline.loc[baseline["date"].isin(matched)].groupby("date"):
            battery = battery_for_delivery(asset, rows)
            rows = rows.drop(columns=settlement.columns, errors="ignore").join(
                settlement, on="delivery_utc", validate="one_to_one",
            ).reset_index(drop=True)
            preceding = names.get(day - pd.Timedelta(days=1))
            if preceding is None:
                missing_prior.append(day.date().isoformat())
            tape, untimed = read_tape(book, names[day], pd.DatetimeIndex(rows["delivery_utc"]), prior_session=preceding)
            untimed_trades += untimed
            premiums = recovery_premiums(history, day)
            output.append(rows)
            for mode in (None, RECENT, comparison):
                result, ledger = replay_day(rows, day, stages, tape, premiums, battery, costs, assumptions,
                                            continuous_assumptions, solver, risk, tolerance, mode, args.slippage,
                                            quote_quantiles=tuple(source.get("quote_quantiles", ())),
                                            quote_seconds=source.get("quote_seconds", 5.),
                                            continuous_quote_seconds=args.continuous_quote_seconds)
                output.append(result)
                orders.extend(ledger)
            print(f"Replayed continuous trading on {day:%Y-%m-%d}", flush=True)

    results = pd.concat(output, ignore_index=True)
    settings.update(market="Auctions and rolling continuous trading", solver=solver[0])
    settings["auction_stack"] = {**source, "strategies": [RECENT, comparison, STACK_LABELS[-1], BASELINE]}
    for key in ("day_ahead_oracle_eur", "auction_oracle_eur"):
        settings["auction_stack"].pop(key, None)
    settings["rolling_continuous"] = {"archive": args.archive.name, "archive_sha256": hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                                      "days": len(matched), "untimed_trades_excluded": untimed_trades,
                                      "prior_session_tape": True, "missing_prior_session_dates": missing_prior,
                                      "fee_eur_mwh": args.fee, "volume_share": args.share,
                                      "quote_buffer_eur_mwh": args.limit_buffer, "slippage_eur_mwh": args.slippage}
    if args.adaptive_quotes:
        settings["rolling_continuous"]["adaptive_quote_levels"] = CONTINUOUS_QUOTE_LEVELS
        settings["rolling_continuous"]["adaptive_quote_seconds"] = args.continuous_quote_seconds
    atomic_write(args.output / "orders.csv", pd.DataFrame(orders, columns=ORDER_COLUMNS).to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "dispatch.csv", results.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "run.json", json.dumps(settings, indent=2).encode("utf-8"))
    print(results.groupby("strategy")["net_eur"].sum().round(2).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label, path in {
        "archive": "data/raw/continuous/trades_202608.zip", "baseline": "runs/auction_stack_development_inventory_cap",
        "output": "runs/rolling_continuous_august", "auctions": "data/fresh/day_ahead_study/omie_combined.csv",
        "esios": "data/fresh/day_ahead_study/esios_combined.csv", "gas": "data/fresh/day_ahead_study/mibgas_combined.csv",
    }.items():
        parser.add_argument(f"--{label}", type=Path, default=Path(path))
    parser.add_argument("--solver", choices=("auto", "gurobi", "highs"), default="auto")
    parser.add_argument("--start", type=date.fromisoformat)
    parser.add_argument("--end", type=date.fromisoformat)
    parser.add_argument("--fee", type=float, default=0.1)
    parser.add_argument("--share", type=float, default=0.01)
    parser.add_argument("--limit-buffer", type=float, default=3.0)
    parser.add_argument("--slippage", type=float, default=2.0)
    parser.add_argument("--adaptive-quotes", action="store_true", help="Compare recent-price fixed limits with optimized limits")
    parser.add_argument("--continuous-quote-seconds", type=float, default=2., help="Solver time per continuous quote decision")
    args = parser.parse_args()
    if args.start is not None and args.end is not None and args.start > args.end:
        parser.error("The first delivery date must be no later than the last")
    if (args.output.resolve() == args.baseline.resolve() or not 0 < args.share <= 1
            or not np.isfinite(args.continuous_quote_seconds) or args.continuous_quote_seconds <= 0
            or not all(np.isfinite(value) and value >= 0 for value in (args.fee, args.limit_buffer, args.slippage))):
        parser.error("Use separate input and output folders, a positive volume share, and finite nonnegative prices")
    run(args)


if __name__ == "__main__":
    main()
