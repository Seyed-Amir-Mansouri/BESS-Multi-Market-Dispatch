"""Price aFRR backup energy offers and replay sensitivity to those prices."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .afrr_public import delivery_periods
from .market import afrr_backup_deadline, afrr_capacity_times, afrr_energy_gate
from .reserve_commitment import charge_change


@dataclass(frozen=True)
class EnergyPriceLimits:
    min_eur_mwh: float
    max_eur_mwh: float

    def __post_init__(self):
        prices = (self.min_eur_mwh, self.max_eur_mwh)
        if (not all(isfinite(price) and abs(price - round(price, 2)) < 1e-9 for price in prices)
                or self.min_eur_mwh >= self.max_eur_mwh):
            raise ValueError("Configure distinct cent-aligned aFRR energy price limits")


def backup_offers(day, timeline, schedule, awards, battery, costs, recovery_prices, limits, *, award_received_at,
                  position_known_at, decision_at):
    """Offer each cleared MW at the cost of dispatch and restoring the energy change."""
    capacity_gate, _ = afrr_capacity_times(day)
    times = (decision_at, award_received_at, position_known_at)
    if not all(pd.notna(stamp) and stamp.utcoffset() is not None for stamp in times):
        raise ValueError("aFRR backup pricing needs offset-aware award, position and decision times")
    if not (capacity_gate <= award_received_at < decision_at < afrr_backup_deadline(day)
            and position_known_at < decision_at):
        raise ValueError("aFRR backup quotes must follow the known award and position and precede the backup deadline")
    if not timeline.equals(delivery_periods(day)):
        raise ValueError("aFRR backup pricing requires the complete delivery day")
    period_gates = [afrr_energy_gate(stamp) for stamp in timeline]
    mw = np.asarray(schedule, dtype=float) * 4
    awards = np.asarray(awards, dtype=float)
    if (mw.shape != (len(timeline),) or awards.shape != (len(timeline), 2)
            or not np.isfinite(mw).all() or not np.isfinite(awards).all() or (awards < 0).any()
            or (awards > 9999).any() or not np.allclose(awards, np.round(awards), atol=1e-7, rtol=0)
            or np.any(mw + awards[:, 0] > battery.export_mw + 1e-7)
            or np.any(mw - awards[:, 1] < -battery.import_mw - 1e-7)):
        raise ValueError("aFRR backup offers must cover whole-MW awards within the confirmed battery power limits")
    prices = np.asarray(recovery_prices, dtype=float)
    if prices.ndim != 2 or prices.shape[1] != 2 or not len(prices) or not np.isfinite(prices).all():
        raise ValueError("aFRR backup pricing needs a price forecast for the reserve-free recovery intervals")
    up, down = prices.T

    def metered_cost(power):
        charge = np.maximum(-power, 0) * costs.marginal_import_eur_mwh
        export = np.maximum(power, 0) * costs.marginal_export_eur_mwh
        if costs.high_power_wear_eur_mwh:
            export += np.maximum(power - costs.high_power_wear_mw, 0) * costs.high_power_wear_eur_mwh
        return charge + export

    replace_charge = (down.mean() + costs.marginal_import_eur_mwh) / battery.charge_efficiency
    sell_charge = (up.mean() - costs.recovery_export_cost(battery.export_mw)) * battery.discharge_efficiency
    base_cost, base_change = metered_cost(mw), charge_change(mw, battery)
    quotes = np.full(awards.shape, np.nan)
    ledger = []
    for side, sign, rounding in ((0, 1, np.ceil), (1, -1, np.floor)):
        changed = mw + sign * awards[:, side]
        charge_delta = charge_change(changed, battery) - base_change
        cost = metered_cost(changed) - base_cost - charge_delta * (replace_charge if side == 0 else sell_charge)
        active = awards[:, side] > 0
        break_even = sign * cost[active] / awards[active, side]
        rounded = rounding(break_even * 100 - sign * 1e-8) / 100
        quotes[active, side] = np.clip(rounded, limits.min_eur_mwh, limits.max_eur_mwh)
        for t, value, snapped in zip(np.flatnonzero(active), break_even, rounded, strict=True):
            ledger.append({"delivery_utc": timeline[t], "decision_utc": decision_at, "award_known_utc": award_received_at,
                           "position_known_utc": position_known_at, "latest_update_utc": period_gates[t],
                           "direction": "up" if side == 0 else "down", "mandatory_mw": awards[t, side],
                           "offered_mw": awards[t, side], "limit_eur_mwh": quotes[t, side],
                           "break_even_eur_mwh": value, "price_was_clipped": quotes[t, side] != snapped})
    return quotes, ledger


def effective_price_profile(profile, quotes):
    """Apply a quarter-hour effective-price sensitivity to an observed duty path."""
    fractions, rates = profile
    if quotes.shape != fractions.shape or quotes.shape != rates.shape:
        raise ValueError("Backup prices and activation profiles must share the same delivery periods")
    # Unquoted directions have no awarded MW. Keep their duration at baseline.
    accepted = np.column_stack((rates[:, 0] >= quotes[:, 0], rates[:, 1] <= quotes[:, 1]))
    return np.where(accepted, fractions, 0.), rates
