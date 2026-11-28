"""Compare day-ahead trading and hindsight under tax and grid toll assumptions."""

import argparse
import json
from dataclasses import replace
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from .day_ahead_study import PUBLISHED_SHAPE, REFERENCE, summarize
from .dispatch import Battery, TradingCosts, make_solver, solve_dispatch
from .market import Market
from .omie import atomic_write
from .settlement import export_levy


def optimize(prices, hours, fraction, battery, costs, solver):
    scenario = replace(costs, revenue_tax_fraction=fraction, revenue_tax_markets=("DA",))
    return solve_dispatch(prices, hours, battery, scenario, solver)


def compare(ledger, cases, battery, costs, solver):
    output = []
    for day, rows in ledger.groupby("date", sort=True):
        timeline = pd.DatetimeIndex(rows["delivery_utc"])
        hours = rows["duration_minutes"].to_numpy(dtype=float) / 60
        actual, forecast = rows[["price_eur_mwh", "forecast_eur_mwh"]].to_numpy(dtype=float).T
        if (not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day.date())))
                or not (hours == .25).all() or not np.isfinite([actual, forecast]).all()):
            raise ValueError(f"{day:%Y-%m-%d}: a complete quarter-hour price and forecast record is required")
        for case, rate, import_toll, export_toll in cases:
            scenario_costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + import_toll,
                                     export_eur_mwh=costs.export_eur_mwh + export_toll,
                                     revenue_tax_fraction=rate, revenue_tax_markets=("DA",))
            tax_per_mwh = export_levy(actual, rate)
            for name, prices in ((PUBLISHED_SHAPE, forecast), (REFERENCE, actual)):
                dispatch = optimize(prices, hours, rate, battery, scenario_costs, solver)
                tax = dispatch.exported_mwh * tax_per_mwh
                toll = dispatch.imported_mwh * import_toll + dispatch.exported_mwh * export_toll
                net = dispatch.settle(actual, scenario_costs, hours=hours)
                output.append(rows.assign(case=case, strategy=name, revenue_tax_eur=tax, additional_grid_toll_eur=toll, net_eur=net,
                                          imported_mwh=dispatch.imported_mwh, exported_mwh=dispatch.exported_mwh,
                                          soc_mwh=dispatch.soc_mwh))
    return pd.concat(output, ignore_index=True)


def run(args):
    settings = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    fields = ["date", "delivery_utc", "duration_minutes", "strategy", "price_eur_mwh", "forecast_eur_mwh"]
    ledger = pd.read_csv(args.study / "dispatch.csv", usecols=fields, parse_dates=["date"])
    ledger = ledger.loc[ledger["strategy"].eq(PUBLISHED_SHAPE) & ledger["date"].between(args.start, args.end)].copy()
    ledger["delivery_utc"] = pd.to_datetime(ledger["delivery_utc"], utc=True, format="mixed")
    ledger = ledger.sort_values("delivery_utc")
    if not pd.DatetimeIndex(ledger["date"].unique()).equals(pd.date_range(args.start, args.end)):
        raise ValueError("The saved verified-history forecast must cover the whole evaluation window")

    battery = Battery(**settings["battery"])
    costs = TradingCosts(**settings["costs"])
    costs = replace(costs, import_eur_mwh=costs.import_eur_mwh + settings["auction_assumptions"]["final_import_fee_eur_mwh"])
    solver = make_solver(args.solver)
    cases = [("Reference", 0., 0., 0.), ("Revenue tax", args.rate, 0., 0.)]
    if args.import_toll or args.export_toll:
        cases.extend([("Grid toll", 0., args.import_toll, args.export_toll),
                      ("Revenue tax and grid toll", args.rate, args.import_toll, args.export_toll)])
    detail = compare(ledger, cases, battery, costs, solver)
    daily = detail.groupby(["date", "case", "strategy"], as_index=False).agg(
        net_eur=("net_eur", "sum"), revenue_tax_eur=("revenue_tax_eur", "sum"),
        additional_grid_toll_eur=("additional_grid_toll_eur", "sum"),
    )
    summary = summarize(daily.rename(columns={"case": "window"}), control=PUBLISHED_SHAPE)
    results = []
    for case, rate, import_toll, export_toll in cases:
        metrics = summary[case]
        forecast, upper = (metrics[name]["profit_eur"] for name in (PUBLISHED_SHAPE, REFERENCE))
        if upper < forecast - .02:
            raise RuntimeError("Perfect foresight must cover the same feasible trading plans")
        charges = daily.loc[daily["case"].eq(case)].groupby("strategy")[["revenue_tax_eur", "additional_grid_toll_eur"]].sum()
        results.append({"case": case, "revenue_tax_fraction": rate, "import_toll_eur_mwh": import_toll,
                        "export_toll_eur_mwh": export_toll, "forecast_eur": forecast, "perfect_foresight_eur": upper,
                        "gap_fraction": 1 - forecast / upper if upper > 0 else None,
                        "forecast_charges": charges.loc[PUBLISHED_SHAPE].to_dict(),
                        "perfect_foresight_charges": charges.loc[REFERENCE].to_dict(),
                        "forecast_worst_10pct_eur": metrics[PUBLISHED_SHAPE]["worst_10pct_eur"]})
    report = {"market": "Day-ahead", "first": args.start, "last": args.end, "solver": solver[0],
              "basis": "Positive day-ahead remuneration on exported MWh, treated as taxable in the sensitivity",
              "source_study": args.study.name, "comparison": results}
    atomic_write(args.output / "dispatch.csv", detail.to_csv(index=False).encode())
    atomic_write(args.output / "daily.csv", daily.to_csv(index=False).encode())
    encoded = json.dumps(report, indent=2, allow_nan=False)
    atomic_write(args.output / "day_ahead_revenue_tax.json", encoded.encode())
    print(encoded)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True, help="Saved day-ahead study with verified-history forecasts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--rate", type=float, required=True, help="Effective taxable-case fraction, for example 0.049")
    parser.add_argument("--import-toll", type=float, default=0., help="Additional EUR per metered MWh imported")
    parser.add_argument("--export-toll", type=float, default=0., help="Additional EUR per metered MWh exported")
    parser.add_argument("--solver", choices=("auto", "highs", "gurobi"), default="auto")
    args = parser.parse_args()
    if not 0 < args.rate < 1 or args.study.resolve() == args.output.resolve():
        parser.error("Use a positive effective tax fraction below one and a separate output directory")
    if any(not isfinite(toll) or toll < 0 for toll in (args.import_toll, args.export_toll)):
        parser.error("Grid tolls must be finite and nonnegative")
    run(args)


if __name__ == "__main__":
    main()
