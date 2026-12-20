"""Recheck the two-day control's auction submissions before dating mFRR decisions."""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_stack import bid_at_gate
from bess_optimizer.dispatch import Battery, TradingCosts, make_solver
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import ReserveCommitment
from experiments.afrr_bid_evaluation import load_study_inputs
from experiments.balancing_control_trace import ROOT, cohort
from experiments.forecast_calibration_prepare import require_local_execution

CONTROL = ROOT / "flexibility-v3"
POSITIONS = ROOT / "mfrr-positions-v1"
MARKET = ROOT / "mfrr-v4"


def checked(path, ledger):
    if fingerprint(path) != ledger[path.name]:
        raise ValueError(f"{path.name} has changed since verification")
    return pd.read_csv(path)


def control():
    report = json.loads((CONTROL / "audit.json").read_bytes())
    data = checked(CONTROL / "quarters.csv", report["outputs"])
    data["delivery_utc"] = pd.to_datetime(data.delivery_utc, utc=True)
    if (len(data) != 26976 or not data.delivery_utc.is_unique or data.export_first.any()
            or set(data.date) != set(cohort().index.get_level_values("date"))):
        raise ValueError("Expected the 281-day control ledger")
    return data


def commitment(group):
    return ReserveCommitment(group.award_up_mw.to_numpy(), group.award_down_mw.to_numpy(), 1, 2.,
                             repeat_fractions=group[["duty_up", "duty_down"]].to_numpy(),
                             combine_full_call=True, mode_specific_efficiency=True)


def restore(group, settings, stages, solver):
    day = pd.Timestamp(group.date.iat[0])
    timeline = pd.DatetimeIndex(group.delivery_utc)
    asset = Battery(**{**settings["battery"], "initial_soc_mwh": group.opening_mwh.iat[0],
                       "terminal_soc_mwh": group.closing_mwh.iat[0]})
    costs = TradingCosts(**settings["costs"])
    auction = AuctionAssumptions(**settings["auction_assumptions"])
    reserve = commitment(group) if group.status.iat[0] == "awarded" else None
    schedule = group.da_mwh.to_numpy(copy=True)
    start = int(np.flatnonzero(group.recovery_period)[0])
    results = group[["date", "delivery_utc"]].copy()
    issue = None
    for market in (Market.IDA2, Market.IDA3):
        prefix = market.value.lower()
        filled, cash, entries, issue = bid_at_gate(
            market, stages[market][day], timeline, schedule, asset, costs, auction, solver,
            settings["risk_weight"], issue, 2., reserve=reserve, recovery_start=start)
        if (not np.allclose(filled, group[f"{prefix}_filled_mwh"], rtol=0, atol=1e-6)
                or not np.allclose(cash, group[f"cash_{market.value}"], rtol=0, atol=1e-5)):
            raise ValueError(f"{day.date()} {market} auction positions do not reproduce")
        bids = entries[f"{prefix}_bid_mw"]
        publication = issue if bids.any() else None
        if bids.any():
            saved = pd.to_datetime(group[f"{prefix}_position_known_at"], utc=True)
            if pd.isna(publication):
                if saved.notna().any():
                    raise ValueError(f"{day.date()} {market} missing publication differs from the control")
            elif publication <= market.intraday_gate(day.date()) or not saved.eq(publication).all():
                raise ValueError(f"{day.date()} {market} publication differs from the control")
        results[f"{prefix}_bid_mw"] = bids
        results[f"{prefix}_submitted"] = bool(bids.any())
        results[f"{prefix}_issue"] = publication
        schedule += filled
    return results


def run(output):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    if output.exists():
        raise FileExistsError("Use a new report directory")
    started = perf_counter()
    data = control()
    settings, stages = load_study_inputs()
    solver = make_solver("gurobi")
    solver[1].options["Threads"] = 1
    frames = [restore(group, settings, stages, solver) for _, group in data.groupby("date")]
    orders = pd.concat(frames, ignore_index=True)
    path = output / "orders.csv"
    atomic_write(path, orders.to_csv(index=False).encode())
    metadata = dict(orders_sha256=fingerprint(path), source_sha256=fingerprint(Path(__file__)),
                    control_sha256=fingerprint(CONTROL / "quarters.csv"), seconds=perf_counter() - started)
    atomic_write(output / "audit.json", json.dumps(metadata, indent=2).encode())
    print(orders.groupby("date")[["ida2_submitted", "ida3_submitted"]].first().sum().to_dict(),
          f"{metadata['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=POSITIONS)
    run(parser.parse_args().output)
