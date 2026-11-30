"""Aggregate matched price, execution, and charge diagnostics across replay slices."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .auction_gate_diagnosis import load_control
from .omie import atomic_write

MARKETS = ["DA", "IDA1", "IDA2", "IDA3"]
GATE_PROBES = [("DA", "price"), *((market, probe) for market in MARKETS[1:]
                                  for probe in ("price", "liquidity", "both", "execution"))]
DA_FACTORS = [("DA", probe) for probe in ("level", "shape", "price", "price_flexible_overnight")]


def read_replays(folders, control, contract, probes):
    frames, covered = [], []
    for folder in folders:
        audit = json.loads((folder / "diagnosis.json").read_text(encoding="utf-8"))
        if audit["markets"] != MARKETS or audit["market_inputs_sha256"] != contract["market_inputs_sha256"]:
            raise ValueError("Compare replays from the same four markets and archived prices")
        data = pd.read_csv(folder / "daily.csv", parse_dates=["date"]).set_index(["date", "market", "probe"])
        dates = pd.DatetimeIndex(audit["dates"])
        expected = pd.MultiIndex.from_tuples([(day, market, probe) for day in dates for market, probe in probes], names=data.index.names)
        if not data.index.is_unique or not data.index.sort_values().equals(expected.sort_values()):
            raise ValueError(f"{folder.name} must contain every probe once per date")
        original = control["net_eur"].reindex(data.index.get_level_values("date"))
        np.testing.assert_allclose(data["current_eur"], original, atol=.02, rtol=0.)
        np.testing.assert_allclose(data["gain_eur"], data["probe_eur"] - data["current_eur"], atol=1e-8, rtol=0.)
        covered.extend(dates)
        frames.append(data)
    if not covered or not pd.DatetimeIndex(covered).equals(pd.date_range(covered[0], covered[-1])):
        raise ValueError("Use complete, contiguous slices in delivery-date order")
    return pd.concat(frames)


def summarize(data):
    rows = []
    for (market, probe), block in data.groupby(level=["market", "probe"], sort=False):
        dates = block.index.get_level_values("date")
        monthly = block["gain_eur"].groupby(dates.strftime("%Y-%m")).sum()
        rows.append({"market": market, "probe": probe, "gain_eur": float(block["gain_eur"].sum()),
                     "monthly_gain_eur": monthly.to_dict(), "better_days": int(block["gain_eur"].gt(.02).sum()),
                     "worse_days": int(block["gain_eur"].lt(-.02).sum())})
    return rows


def run(args):
    control, _ = load_control(args.control / "daily.csv")
    contract = json.loads((args.control / "replay.json").read_text(encoding="utf-8"))
    gates = read_replays(args.gates, control, contract, GATE_PROBES)
    factors = read_replays(args.day_ahead_factors, control, contract, DA_FACTORS)
    price_gate = gates.xs(("DA", "price"), level=("market", "probe"))
    price_factor = factors.xs(("DA", "price"), level=("market", "probe"))
    if not price_gate.index.equals(price_factor.index):
        raise ValueError("Use identical days for gate and day-ahead factor diagnostics")
    np.testing.assert_allclose(price_gate["probe_eur"], price_factor["probe_eur"], atol=.02, rtol=0.)
    linked = factors.xs(("DA", "price_flexible_overnight"), level=("market", "probe"))
    np.testing.assert_allclose(linked["closing_soc_mwh"].to_numpy()[:-1], linked["opening_soc_mwh"].to_numpy()[1:], atol=1e-6, rtol=0.)
    endpoints = linked["opening_soc_mwh"].iat[0], linked["closing_soc_mwh"].iat[-1]
    fixed = control.at[linked.index[0], "opening_soc_mwh"], control.at[linked.index[-1], "closing_soc_mwh"]
    np.testing.assert_allclose(endpoints, fixed, atol=1e-6, rtol=0.)
    report = {"dates": linked.index[[0, -1]].strftime("%Y-%m-%d").tolist(), "days": len(linked), "markets": MARKETS,
              "control_eur": float(price_gate["current_eur"].sum()), "market_inputs_sha256": contract["market_inputs_sha256"],
              "auction_gates": summarize(gates), "day_ahead_factors": summarize(factors)}
    atomic_write(args.output / "auction_opportunity_diagnosis.json", json.dumps(report, indent=2, allow_nan=False).encode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gates", nargs="+", type=Path, required=True)
    parser.add_argument("--day-ahead-factors", nargs="+", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
