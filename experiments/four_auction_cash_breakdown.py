"""Reconcile traded energy and cash by auction in the linked four-auction replay."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_execution_audit import auction_profit_breakdown, verify_auction_execution
from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_stack import AUCTIONS
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.market import Market
from bess_optimizer.market_inputs import MARKET_INPUT_DEFAULTS
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import HISTORICAL_END, PRIMARY_DATES, price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan


DELIVERY_COSTS = ("final_import_fee_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur")
MARKETS = (Market.DAY_AHEAD, *AUCTIONS)


def trade_totals(filled, cash, fee, tax):
    buy, sell = filled < 0., filled > 0.
    receipts, purchases = cash[sell].sum(), -cash[buy].sum()
    return {"bought_kwh": -1000. * filled[buy].sum(), "sold_kwh": 1000. * filled[sell].sum(),
            "sales_eur": receipts, "purchase_cost_eur": purchases, "auction_fee_eur": fee, "revenue_tax_eur": tax,
            "net_trading_cash_eur": receipts - purchases - fee - tax}


def daily_breakdown(date, schedule, result, battery):
    audited = auction_profit_breakdown(schedule, result, battery)
    records = []
    for market in MARKETS:
        tag = market.lower()
        day_ahead = market == Market.DAY_AHEAD
        filled = audited["da_position_mwh"].to_numpy() if day_ahead else result[f"{tag}_filled_mwh"].to_numpy()
        fee = 0. if day_ahead else result[f"{tag}_fee_eur"].sum()
        amounts = trade_totals(filled, result[f"{tag}_trade_eur"].to_numpy(), fee, result[f"{tag}_revenue_tax_eur"].sum())
        name = "day_ahead" if day_ahead else tag
        np.testing.assert_allclose(amounts["net_trading_cash_eur"], audited[f"{name}_eur"].sum(), atol=1e-7, rtol=0.)
        records.append({"date": date, "market": market.value, **amounts})
    delivery = {"date": date, **result[list(DELIVERY_COSTS)].sum().to_dict(), "imbalance_cash_eur": audited["imbalance_eur"].sum(),
                "net_profit_eur": audited["net_eur"].sum()}
    market_cash = sum(row["net_trading_cash_eur"] for row in records)
    expected = market_cash + delivery["imbalance_cash_eur"] - sum(delivery[name] for name in DELIVERY_COSTS)
    np.testing.assert_allclose(expected, delivery["net_profit_eur"], atol=1e-7, rtol=0.)
    return records, delivery


def totals(trades, delivered):
    by_market = trades.groupby("market").sum(numeric_only=True).reindex([market.value for market in MARKETS]).reset_index()
    return {"markets": by_market.to_dict("records"), "portfolio": delivered.sum(numeric_only=True).to_dict()}


def skip_orders(_market, _timeline, _position, offered, limits):
    return np.zeros_like(offered), np.full_like(limits, np.nan)


def compare_cases(reference_trades, reference_delivery, trades, delivered, fixed, disabled=Market.IDA2):
    baseline = reference_trades.set_index(["date", "market"]).sort_index()
    candidate = trades.set_index(["date", "market"]).sort_index()
    pd.testing.assert_index_equal(baseline.index, candidate.index)
    earlier = baseline.index.get_level_values("market").isin(MARKETS[:MARKETS.index(disabled)])
    np.testing.assert_allclose(baseline.loc[earlier], candidate.loc[earlier], atol=1e-7, rtol=0.)
    np.testing.assert_array_equal(candidate.xs(disabled, level="market").to_numpy(), 0.)
    baseline = reference_delivery.set_index("date").sort_index()
    candidate = delivered.set_index("date").sort_index()
    pd.testing.assert_index_equal(baseline.index, candidate.index)
    np.testing.assert_allclose(baseline["net_profit_eur"], fixed["net_eur"].reindex(baseline.index), atol=.02, rtol=0.)
    label = disabled.lower()
    paired = baseline["net_profit_eur"].rename(f"with_{label}_eur").to_frame().join(
        candidate["net_profit_eur"].rename(f"without_{label}_eur"))
    paired[f"value_of_{label}_eur"] = paired[f"with_{label}_eur"] - paired[f"without_{label}_eur"]
    return paired


def run(args):
    if not args.start <= args.end <= HISTORICAL_END:
        raise ValueError("Choose a historical period covered by the fixed replay")
    study = load_study(args)
    control = read_control(study, args.control_replay)
    fixed = control.loc[control["policy"].eq(CONTROL)].set_index("date")
    metadata = {**study.contract, "dates": [args.start, args.end], "days": len(study.dates), "reference": CONTROL,
                "solver": args.solver, "fixed_replay_sha256": fingerprint(args.control_replay / "daily.csv")}
    hooks = {"auction_scenario_policy": auction_paths}
    disabled, reference_path = next(((market, getattr(args, f"without_{market.lower()}")) for market in AUCTIONS
                                     if getattr(args, f"without_{market.lower()}") is not None), (None, None))
    if reference_path is not None:
        if reference_path.resolve() == args.output.resolve():
            raise ValueError("Give the case with an auction disabled its own output folder")
        reference = read_json(reference_path / "summary.json")
        if (reference.get("disabled_auction") or reference.get("ida2_disabled")
                or any(reference[key] != value for key, value in metadata.items())):
            raise ValueError("Supply the four-auction energy and cash report for the same dates, settings and archives")
        hooks["auction_order_policies"] = {disabled: skip_orders}
    forecasts, audits = forecast_months(study, adaptive_errors=True)
    analogs = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    market_rows, delivery_rows = [], []
    for index, day in enumerate(study.dates):
        date = day.date().isoformat()
        schedule, battery = day_plan(study, day, forecasts[day], analogs, costs)
        result = study.replay(day, schedule, battery, **hooks)
        verify_auction_execution(study, day, schedule, result, battery, market_opportunities(study, day, schedule, battery))
        market, delivery = daily_breakdown(date, schedule, result, battery)
        if disabled is None:
            np.testing.assert_allclose(delivery["net_profit_eur"], fixed.at[date, "net_eur"], atol=.02, rtol=0.)
        market_rows.extend(market)
        delivery_rows.append(delivery)
        if index % 21 == 0 or day == study.dates[-1]:
            print(f"Reconciled auction cash through {date}", flush=True)
    trades, delivered = pd.DataFrame(market_rows), pd.DataFrame(delivery_rows)
    comparison = {}
    if disabled is None:
        np.testing.assert_allclose(delivered["net_profit_eur"].sum(), fixed["net_eur"].sum(), atol=.02, rtol=0.)
    else:
        paired = compare_cases(pd.read_csv(reference_path / "auction_daily.csv"),
                               pd.read_csv(reference_path / "delivery_daily.csv"), trades, delivered, fixed, disabled)
        monthly = paired.groupby(paired.index.str[:7]).sum()
        gain = f"value_of_{disabled.lower()}_eur"
        fixed_inventory = fixed["net_with_inventory_eur"].reindex(paired.index)
        weights = np.clip(.10 * len(paired) - np.arange(len(paired)), 0., 1.)
        with_auction = float(weights @ np.sort(fixed_inventory) / weights.sum())
        without_auction = float(weights @ np.sort(fixed_inventory - paired[gain]) / weights.sum())
        comparison = {"all": paired.sum().to_dict(), "monthly": monthly.to_dict("index"),
                      "months_improved": int(monthly[gain].gt(.02).sum()),
                      "weakest_tenth_eur": {"with_auction": with_auction, "without_auction": without_auction,
                                             "difference": with_auction - without_auction}}
        atomic_write(args.output / "comparison_daily.csv", paired.to_csv().encode())
    periods = {"all": totals(trades, delivered)}
    for month, rows in trades.groupby(trades["date"].str[:7]):
        periods[month] = totals(rows, delivered.loc[delivered["date"].str.startswith(month)])
    write_json(args.output / "summary.json", {**metadata, "periods": periods, "forecast_audit": audits,
               "disabled_auction": disabled, "ida2_disabled": disabled == Market.IDA2, "comparison": comparison})
    atomic_write(args.output / "auction_daily.csv", trades.to_csv(index=False).encode())
    atomic_write(args.output / "delivery_daily.csv", delivered.to_csv(index=False).encode())
    print(pd.DataFrame(periods["all"]["markets"]).round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in MARKET_INPUT_DEFAULTS:
        parser.add_argument(f"--{name}", type=Path)
    removal = parser.add_mutually_exclusive_group()
    for market in AUCTIONS:
        removal.add_argument(f"--without-{market.lower()}", type=Path,
                             help=f"Rerun without {market} and compare with this four-auction report")
    parser.add_argument("--start", default=PRIMARY_DATES[0])
    parser.add_argument("--end", default=PRIMARY_DATES[1])
    parser.add_argument("--solver", choices=("gurobi", "highs"), default="gurobi")
    run(parser.parse_args())
