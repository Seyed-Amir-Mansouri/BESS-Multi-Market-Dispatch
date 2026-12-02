"""Test keeping early and late IDA2 buy offsets corroborated by the IDA1 price."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint, read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_confidence import CONTROL
from experiments.ida2_charge_sale_holdout import DEVELOPMENT
from experiments.ida2_mixed_trim import MIXED_PROTECTED, ida1_confirms
from experiments.ida2_move_execution import MOVE
from experiments.ida2_replacement_attribution import choices, inventory_impact


RETAIN_BUYS = "keep_confirmed_buy_offsets"
CONTRACT = ("markets", "overnight_bounds_mwh", "market_inputs_sha256", "control_settings")


def earlier_offsets(gate):
    offered = gate["current_bid_mw"].to_numpy(dtype=float)
    position = gate["pre_gate_position_mwh"].to_numpy(dtype=float)
    price = gate["day_ahead_eur_mwh"].to_numpy(dtype=float) + gate["ida1_known_spread"].to_numpy(dtype=float)
    limit = gate["bid_buy_limit_eur_mwh"].to_numpy(dtype=float)
    offsets = (offered < 0.) & (position >= -offered / 4. - 1e-8)
    matched = gate.loc[offsets].copy()
    matched["earlier_price_crossed_limit"] = ida1_confirms(position, offered, limit, price, 0)[offsets]
    return matched


def protected_scores(options, bids):
    offsets = earlier_offsets(bids)
    prices = offsets.set_index(["date", "delivery_utc"])["earlier_price_crossed_limit"]
    offered = bids.set_index(["date", "delivery_utc"])["current_bid_mw"]
    rejected = []
    for day, details in zip(options["date"], options["changed_orders"], strict=True):
        changes = MOVE.findall(details)
        if not changes:
            raise ValueError(f"{day}: cannot identify the original bids in the alternative")
        for time, before, _ in changes:
            if not np.isclose(offered.at[day, pd.Timestamp(time)], float(before), atol=1e-8, rtol=0.):
                raise ValueError(f"{day}: the earlier gate ledger contains a different original bid")
        rejected.append(any(prices.get((day, pd.Timestamp(time)), False) for time, _, _ in changes))
    return options[MIXED_PROTECTED].where(~np.asarray(rejected), 0.), offsets


def run(args):
    replay = read_json(args.mixed / "summary.json")
    diagnosis = read_json(args.diagnosis / "ida2_dispatch_comparison.json")
    if replay["dates"] != list(DEVELOPMENT) or diagnosis["dates"] != replay["dates"]:
        raise ValueError("Both inputs must cover the existing March–April development period")
    if any(replay[key] != diagnosis[key] for key in CONTRACT):
        raise ValueError("The gate ledger and mixed trims must use the same market archives and battery settings")
    reference = args.control_replay / "daily.csv"
    reference_hash = fingerprint(reference)
    if replay["reference_sha256"] != reference_hash or diagnosis["control_daily_sha256"] != reference_hash:
        raise ValueError("Both inputs must use the same linked control")
    fixed = pd.read_csv(reference).loc[lambda rows: rows["policy"].eq(CONTROL)].set_index("date").sort_index()
    original = pd.read_csv(args.diagnosis / "ida2_diagnostics.csv").set_index("date")["original_net_eur"]
    pd.testing.assert_index_equal(original.index.unique().sort_values(), fixed.index)
    np.testing.assert_allclose(original, fixed["net_eur"].reindex(original.index), atol=.02, rtol=0.)
    offer_file = args.diagnosis / "ida2_diagnostic_quarters.csv"
    bid = pd.read_csv(offer_file).loc[lambda rows: rows["market"].eq("IDA2")].copy()
    bid["delivery_utc"] = pd.to_datetime(bid["delivery_utc"], utc=True)
    if bid.duplicated(["date", "delivery_utc"]).any() or not bid["date"].between(*DEVELOPMENT).all():
        raise ValueError("The gate ledger must contain unique quarter-hour rows from development")
    options = pd.read_csv(args.mixed / "scores.csv")
    if len(options) != replay["rows"] or not options["date"].between(*DEVELOPMENT).all():
        raise ValueError("Use the complete evaluated menu from the mixed trim replay")
    options[RETAIN_BUYS], offsets = protected_scores(options, bid)
    policies = (MIXED_PROTECTED, RETAIN_BUYS)
    daily = choices(options, policies, "settled_gain_eur")
    gains = daily.groupby("information")["settled_gain_eur"].sum()
    np.testing.assert_allclose(gains.at[MIXED_PROTECTED], replay["gain_eur"][MIXED_PROTECTED], atol=.002, rtol=0.)
    offsets["filled"] = offsets["actual_fill_mwh"].abs().gt(0.)
    observed = offsets.groupby("earlier_price_crossed_limit")["filled"].agg(["sum", "size"])
    write_json(args.output / "summary.json", {**{key: replay[key] for key in CONTRACT},
               "dates": list(DEVELOPMENT), "gate_ledger_sha256": fingerprint(offer_file), "gain_eur": gains.to_dict(),
               "monthly_gain_eur": {month: rows.groupby("information")["settled_gain_eur"].sum().to_dict()
                                    for month, rows in daily.groupby(daily["date"].str[:7])},
               "weakest_days_change_eur": inventory_impact(daily, fixed["net_with_inventory_eur"]),
               "buy_offset_fills": {"prior_price_crossed" if crossed else "other": {"filled": int(row["sum"]), "orders": int(row["size"])}
                                    for crossed, row in observed.iterrows()}})
    atomic_write(args.output / "choices.csv", daily.to_csv(index=False).encode())
    atomic_write(args.output / "buy_offsets.csv", offsets.to_csv(index=False).encode())
    print(gains.round(2).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("mixed", "diagnosis", "control-replay", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    run(parser.parse_args())
