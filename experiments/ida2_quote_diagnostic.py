"""Screen the value of more IDA2 limit prices with full hindsight."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_learning_study import load_study, market_opportunities
from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.day_ahead_forecast_replay import forecast_months
from bess_optimizer.dispatch import make_solver
from bess_optimizer.five_market_benchmark import auction_opportunities
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_target_study import auction_paths
from experiments.auction_timing_carry import price_analogs
from experiments.auction_timing_confidence import CONTROL, read_control
from experiments.ida2_dispatch_study import day_plan
from experiments.ida2_robust_bound import solve_day


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "control", "control-replay", "output", "auctions", "esios", "gas", "existing-probe"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    args.start, args.end, args.solver = "2026-03-01", "2026-04-27", "gurobi"
    study = load_study(args)
    comparison = read_json(args.existing_probe / "protected_late_value.json")
    if comparison["dates"] != [args.start, args.end] or any(comparison[key] != value for key, value in study.contract.items()):
        raise ValueError("Compare the quote menu with a protected bound using the same scope and archived market inputs")
    known = read_control(study, args.control_replay)
    fixed = known.loc[known["policy"].eq(CONTROL)].set_index("date")
    bounds = pd.read_csv(args.existing_probe / "daily.csv").set_index("date")
    forecasts, _ = forecast_months(study, adaptive_errors=True)
    history = price_analogs(study)
    costs = replace(study.costs, import_eur_mwh=study.costs.import_eur_mwh + study.auction.final_import_fee_eur_mwh)
    oracle = make_solver("gurobi")
    oracle[1].options["TimeLimit"] = 4.
    records = []
    for day in study.dates:
        label = day.strftime("%Y-%m-%d")
        schedule, battery = day_plan(study, day, forecasts[day], history, costs)
        timeline = pd.DatetimeIndex(schedule["delivery_utc"])
        original = study.replay(day, schedule, battery, auction_scenario_policy=auction_paths)
        profit = float(original["net_eur"].sum())
        if abs(profit - fixed.at[label, "net_eur"]) > .02 or abs(profit - bounds.at[label, "reference_eur"]) > .02:
            raise ValueError(f"{label}: different settlement for the same bids")
        opportunities = market_opportunities(study, day, schedule, battery)
        opportunities[Market.IDA2] = {item.period: item for item in auction_opportunities(
            study.stages[Market.IDA2][day], timeline, battery, study.auction, quote_quantiles=(.25, .50, .75))}
        new, _ = solve_day(study, day, schedule, battery, original, opportunities, oracle)
        if new.upper_eur < max(profit, bounds.at[label, "protected_feasible_eur"]) - .02:
            raise ValueError(f"{day:%Y-%m-%d}: expanding the quote menu excludes a feasible plan")
        lower = max(0., new.feasible_eur - bounds.at[label, "protected_upper_eur"]) if new.feasible_eur is not None else 0.
        upper = max(0., new.upper_eur - max(profit, bounds.at[label, "protected_feasible_eur"]))
        records.append({"date": label, "flexible_lower_eur": new.feasible_eur, "flexible_upper_eur": new.upper_eur,
                        "extra_quote_value_lower_eur": lower, "extra_quote_value_upper_eur": upper})
        if (day - study.dates[0]).days % 7 == 0:
            print(f"Bounded the larger IDA2 quote menu through {label}", flush=True)
    table = pd.DataFrame(records)
    atomic_write(args.output / "quote_diagnostic.csv", table.to_csv(index=False).encode())
    write_json(args.output / "quote_diagnostic.json", {**study.contract, "dates": [args.start, args.end],
               "extra_quote_value_eur": table[["extra_quote_value_lower_eur", "extra_quote_value_upper_eur"]].sum().tolist()})
    print(table[["extra_quote_value_lower_eur", "extra_quote_value_upper_eur"]].sum())


if __name__ == "__main__":
    main()
