"""Screen IDA1 bid changes for unmatched charge under partial settlement."""

import numpy as np
import pandas as pd

from .auction_bid_review import CALIBRATION_LAG_DAYS, KEEP, chosen_indices
from .auction_lsmc import recovery_index, robust_portfolio
from .auction_scenario_paths import project_joint_fills
from .ida1 import AuctionScenarios
from .market import Market
from .reserve_commitment import charge_change


def partial_charge_bound(old, offered, battery):
    # Fixed quotes and the same volume cap make accepted MW monotone in offered MW.
    # Include both extremes of extra purchases and sales under independent partial fills.
    delta = (offered - old) / (4. * battery.discharge_efficiency)
    return float(max(np.maximum(delta, 0.).sum(), np.maximum(-delta, 0.).sum()))


def charge_risks(context, portfolios, costs, assumptions):
    """Compare each proposal to the same reference, prices, and available volume."""
    old, _ = portfolios[KEEP]
    battery = context.battery
    prices = context.price_paths
    paths = AuctionScenarios(prices, np.broadcast_to(context.opposing_volume_mw, (*prices.shape, 2)))
    reference_charge = None
    risks = []
    for action, (offered, limits) in portfolios.items():
        fills, _ = project_joint_fills(Market.IDA1, context.eligible, offered, limits, paths, costs, assumptions)
        terminal = battery.initial_soc_mwh + charge_change(context.committed_mwh + fills, battery).sum(axis=1)
        miss = np.abs(terminal - battery.target_soc_mwh)
        if action == KEEP:
            reference_charge = miss
        if reference_charge is None:
            raise ValueError("Score the original IDA1 portfolio before reviewing alternatives")
        risks.append({"action": action, "partial_drawdown_mwh": partial_charge_bound(old, offered, battery),
                      "path_drawdown_mwh": float(np.quantile(np.maximum(miss - reference_charge, 0.), .9))})
    return pd.DataFrame(risks).set_index("action")


def scores(rows, model):
    allowed = (rows["removed_mwh"].gt(1e-8)
               & rows["partial_drawdown_mwh"].le(model["partial_limit_mwh"] + 1e-8)
               & rows["path_drawdown_mwh"].le(model["path_limit_mwh"] + 1e-8))
    return np.where(allowed, rows["action"].map(model["simple_values"]), 0.)


def guarded_action(rows, model):
    values = scores(rows, model)
    selected = int(np.argmax(values))
    return rows["action"].iat[selected] if values[selected] > 0. else KEEP


def resize_orders(reference, proposal, fraction):
    original, original_limits = reference
    offered, limits = proposal
    change = offered - original
    adjustment = np.sign(change) * np.floor(np.abs(change) * fraction * 10 + 1e-8) / 10.
    revised = np.round(original + adjustment, 1)
    revised_limits = np.where(revised * original > 0., original_limits, limits)
    return revised, np.where(revised != 0., revised_limits, np.nan)


def resize_portfolios(context, portfolios, model, costs, assumptions):
    """Keep the largest tested fraction that fits both charge limits and the original safeguards."""
    reference = portfolios[KEEP]
    subset, fractions = {KEEP: reference}, {KEEP: 0.}
    battery = context.battery
    recovery = recovery_index(context.timeline)
    for action, proposal in portfolios.items():
        if action == KEEP or model["simple_values"][action] <= 0.:
            continue
        maximum = partial_charge_bound(reference[0], proposal[0], battery)
        if maximum <= 1e-8:
            continue
        size = min(1., model["partial_limit_mwh"] / maximum)
        all_sizes = {f: resize_orders(reference, proposal, f) for f in (size, .75 * size, .5 * size, .25 * size)}
        risks = charge_risks(context, {KEEP: reference, **all_sizes}, costs, assumptions)
        for fraction, planned in all_sizes.items():
            delta = np.abs(planned[0] - reference[0]).sum()
            if (delta > 1e-8 and risks.at[fraction, "partial_drawdown_mwh"] <= model["partial_limit_mwh"] + 1e-8
                    and risks.at[fraction, "path_drawdown_mwh"] <= model["path_limit_mwh"] + 1e-8
                    and robust_portfolio(context.committed_mwh, planned[0], battery, recovery)):
                subset[action], fractions[action] = planned, delta / np.abs(proposal[0] - reference[0]).sum()
                break
    action = max(fractions, key=lambda name: fractions[name] * model["simple_values"][name])
    return subset[action], action


def calibrate_charge_guard(rows):
    dates = sorted(rows["date"].unique())
    if len(dates) < 40:
        raise ValueError("The IDA1 charge guard needs at least 40 development dates")
    first_validation = dates[int(.7 * len(dates))]
    cutoff = (pd.Timestamp(first_validation) - pd.Timedelta(days=CALIBRATION_LAG_DAYS)).strftime("%Y-%m-%d")
    earlier = rows.loc[rows["date"].le(cutoff)]
    later = rows.loc[rows["date"].ge(first_validation)]
    values = earlier.groupby("action")["gain_eur"].mean().to_dict()
    trials = []
    for partial in (.5, 1., 1.5):
        for path in (.25, .5, 1.):
            settings = {"partial_limit_mwh": partial, "path_limit_mwh": path}
            selected = later.loc[chosen_indices(later, scores(later, {**settings, "simple_values": values}), 0.)]
            gains = selected["gain_eur"]
            trials.append({**settings, "gain_eur": float(gains.sum()), "losing_days": int(gains.lt(-.02).sum())})
    choice = max(trials, key=lambda result: (result["gain_eur"], -result["losing_days"],
                                            -result["partial_limit_mwh"], -result["path_limit_mwh"]))
    return {**choice, "training_cutoff": cutoff, "first_validation": first_validation, "trials": trials,
            "simple_values": rows.groupby("action")["gain_eur"].mean().to_dict()}
