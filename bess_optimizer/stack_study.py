"""Compare day-ahead forecasts through the same three intraday auctions."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS, STACK_LABELS, auction_oracle, fit_auction, replay_auction_day
from .day_ahead_study import BASELINE, REFERENCE, summarize
from .dispatch import Battery, TradingCosts, make_solver
from .ida1 import AuctionAssumptions, BASELINE as DAY_AHEAD_STAGE
from .omie import atomic_write


def run(args):
    study = json.loads((args.study / "study.json").read_text(encoding="utf-8"))
    control = getattr(args, "control", BASELINE)
    chosen = getattr(args, "challenger", None) or study["selection"]
    if chosen == control or REFERENCE in (chosen, control):
        raise ValueError("Compare two distinct trading strategies")
    settings = {key: study[key] for key in ("train_end", "calibration_end")}
    settings.update(test_start=args.test_start, test_end=args.test_end, scenarios=32)
    risk_weight, terminal_error_mwh = 0.10, 2.0
    start, end = (pd.Timestamp(settings[key]) for key in ("test_start", "test_end"))
    if not pd.Timestamp(settings["calibration_end"]) < start <= end:
        raise ValueError("Use an ordered test period after calibration")

    auctions, esios, gas = (pd.read_csv(path) for path in (args.auctions, args.esios, args.gas))
    for frame in (auctions, esios):
        frame["delivery_utc"] = pd.to_datetime(frame["delivery_utc"], utc=True, format="mixed")
    archive = esios.set_index("delivery_utc")[["imbalance_up", "imbalance_down"]]
    dispatch = pd.read_csv(args.study / "dispatch.csv", parse_dates=["date"])
    dispatch["delivery_utc"] = pd.to_datetime(dispatch["delivery_utc"], utc=True, format="mixed")
    dispatch = dispatch.loc[dispatch["date"].between(start, end)].sort_values("delivery_utc")
    reference = dispatch.loc[dispatch["strategy"].eq(REFERENCE)].groupby("date")["net_eur"].sum()
    expected = pd.date_range(start, end)
    if not reference.index.equals(expected):
        raise ValueError("Day-ahead study does not cover the requested delivery dates")
    paired = dispatch.loc[dispatch["strategy"].isin([control, chosen])].join(
        archive, on="delivery_utc", validate="many_to_one",
    )
    if not np.isfinite(paired[["imbalance_up", "imbalance_down"]].to_numpy()).all():
        raise ValueError("Every tested interval needs both published imbalance prices")
    if not paired.groupby("date")["strategy"].nunique().eq(2).all() or not pd.DatetimeIndex(
        paired["date"].drop_duplicates(), name="date",
    ).equals(expected):
        raise ValueError("Both day-ahead strategies must cover every test date")

    battery = Battery(**study.get("battery", {}))
    costs = TradingCosts(**study.get("costs", {
        "wear_eur_mwh_discharged": study.get("wear_eur_mwh", TradingCosts.wear_eur_mwh_discharged),
    }))
    assumptions = AuctionAssumptions(**study.get("auction_assumptions", {
        "final_import_fee_eur_mwh": study.get("import_fee_eur_mwh", AuctionAssumptions.final_import_fee_eur_mwh),
    }))
    solver = make_solver(args.solver)
    stages, forecast_scores = {}, {}
    for auction in AUCTIONS:
        stages[auction], scores = fit_auction(auctions, esios, gas, auction, archive, settings)
        forecast_scores[auction] = scores
        print(f"{auction} fitted on {scores['training_days']} days", flush=True)

    records, benchmarks = [], []
    for progress, (day, block) in enumerate(paired.groupby("date"), start=1):
        original = block.loc[block["strategy"].eq(control)]
        oracle = auction_oracle(original["price_eur_mwh"].to_numpy(), pd.DatetimeIndex(original["delivery_utc"]),
                                stages, day, battery, costs, assumptions, solver)
        window = original["window"].iloc[0]
        benchmarks.append({"date": day, "window": window, "day_ahead_eur": reference.at[day], "all_auctions_eur": oracle})
        for label in (control, chosen):
            rows = block.loc[block["strategy"].eq(label)].reset_index(drop=True)
            for result in replay_auction_day(rows, stages, day, battery, costs, assumptions, solver,
                                             risk_weight, terminal_error_mwh):
                stage = result["strategy"].iat[0]
                if stage == DAY_AHEAD_STAGE and not np.allclose(rows["net_eur"], result["net_eur"], atol=1e-7, rtol=0):
                    raise ValueError(f"{day:%Y-%m-%d}: day-ahead settlement differs from the source study")
                records.append(result.assign(stage=stage, strategy=label))
        if progress % 10 == 0 or progress == len(expected):
            print(f"Replayed {progress}/{len(expected)} days", flush=True)

    data = pd.concat(records, ignore_index=True)
    benchmark = pd.DataFrame(benchmarks)
    daily = data.groupby(["date", "window", "stage", "strategy"], as_index=False).agg(
        net_eur=("net_eur", "sum"), imbalance_mwh=("deviation_mwh", lambda x: x.abs().sum()),
    )
    summaries = {}
    for stage in (DAY_AHEAD_STAGE, *STACK_LABELS):
        observed = daily.loc[daily["stage"].eq(stage)]
        if stage in (DAY_AHEAD_STAGE, STACK_LABELS[-1]):
            value = "day_ahead_eur" if stage == DAY_AHEAD_STAGE else "all_auctions_eur"
            ideal = benchmark[["date", "window", value]].rename(columns={value: "net_eur"})
            observed = pd.concat([observed, ideal.assign(strategy=REFERENCE, imbalance_mwh=0.0)], ignore_index=True)
        summaries[stage] = summarize(observed, control=control)

    output = {**settings, "selection": chosen, "control": control, "summary": summaries, "solver": solver[0],
              "forecast_scores": forecast_scores,
              "battery": asdict(battery), "costs": asdict(costs), "auction_assumptions": asdict(assumptions),
              "risk_weight": risk_weight, "max_terminal_error_mwh": terminal_error_mwh}
    for name, table in (("dispatch.csv", data), ("daily.csv", daily), ("benchmark.csv", benchmark)):
        atomic_write(args.output / name, table.to_csv(index=False).encode("utf-8"))
    atomic_write(args.output / "stack_study.json", json.dumps(output, indent=2).encode("utf-8"))
    for window, values in summaries[STACK_LABELS[-1]].items():
        print(window, pd.DataFrame.from_dict(values, orient="index").round(3).to_string(), sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = {"study": "runs/day_ahead_study", "output": "runs/day_ahead_stack_study",
             "auctions": "data/fresh/day_ahead_study/omie_combined.csv",
             "esios": "data/fresh/day_ahead_study/esios_combined.csv",
             "gas": "data/fresh/day_ahead_study/mibgas_combined.csv"}
    for key, default in paths.items():
        parser.add_argument(f"--{key}", type=Path, default=Path(default))
    parser.add_argument("--test-start", default="2026-08-01")
    parser.add_argument("--test-end", default="2026-11-12")
    parser.add_argument("--control", default=BASELINE, help="Recorded day-ahead strategy used as the control")
    parser.add_argument("--challenger", help="Recorded day-ahead strategy to compare with the control")
    parser.add_argument("--solver", default="auto", choices=("auto", "highs", "gurobi"))
    args = parser.parse_args()
    if args.study.resolve() == args.output.resolve():
        parser.error("Use separate input and output folders")
    run(args)


if __name__ == "__main__":
    main()
