"""Tighten continuous hindsight with a feasible schedule that skips continuous bids."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.dispatch import TradingCosts, make_solver
from bess_optimizer.omie import atomic_write
from bess_optimizer.overnight_hindsight import linked_model
from experiments.forecast_calibration_prepare import require_local_execution
from experiments.forecast_calibration_study import load_prepared
from experiments.market_scope_reference import build_days, cash_incumbent
from experiments.market_scope_replay import CASH, scope_inputs


def run(args):
    settings, stages, _ = load_prepared()
    spec, plans, available, _ = scope_inputs("continuous_long")
    costs = TradingCosts(**settings["costs"])
    solver = make_solver("gurobi")
    solver[1].options["TimeLimit"] = 4.
    for folder in args.shards:
        path = folder / "blocks.csv"
        signed = json.loads((folder / "report.json").read_bytes())
        manifest = json.loads((folder / "manifest.json").read_bytes())
        if (manifest["period"] != "continuous_long" or manifest["case"] != "B" or signed["sha256"] != fingerprint(path)):
            raise ValueError(f"{folder}: expected a complete verified continuous reference")
        first, last = manifest["dates"]
        if not spec["dates"][0] <= first <= last <= spec["dates"][1]:
            raise ValueError("Auction floor must stay inside the registered calendar")
        replay_path = folder.parent.parent / "replay" / folder.name.rsplit("-", 1)[0] / "daily.csv"
        if manifest["replay_sha256"] != fingerprint(replay_path):
            raise ValueError("The auction fallback requires the original matched dispatch")
        ledger = pd.read_csv(replay_path).query("case == 'A'").set_index(["date", "export_first"])
        dates = pd.date_range(first, last).strftime("%Y-%m-%d").tolist()
        days, battery, fee = build_days("A", plans, dates, available, settings, stages, ledger)
        lookup = {str(day.date.date()): day for day in days}
        baseline = pd.read_csv(path)
        improved = []
        for row in baseline.itertuples():
            window = [lookup[str(stamp.date())] for stamp in pd.date_range(row.first, row.last)]
            model = linked_model(window, (0., battery.usable_mwh), battery, costs, fee, 2., solver)
            cash = cash_incumbent(model, window, battery, costs, fee, solver)
            if cash is not None and sum(cash.values()) > row.feasible_eur + .02:
                improved.append({"first": row.first, "last": row.last, "feasible_eur": sum(cash.values()), **cash})
        output = folder / "auction-floor.csv"
        atomic_write(output, pd.DataFrame(improved, columns=["first", "last", "feasible_eur", *CASH]).to_csv(index=False).encode())
        write_json(folder / "auction-floor.json", {"primary_sha256": signed["sha256"], "sha256": fingerprint(output),
                                                  "improved_blocks": len(improved)})
        print(f"{folder.name}: verified {len(improved)} stronger auction-only schedules", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shards", type=Path, nargs="+")
    args = parser.parse_args()
    logging.getLogger("pyomo.core").setLevel(logging.ERROR)
    require_local_execution()
    run(args)


if __name__ == "__main__":
    main()
