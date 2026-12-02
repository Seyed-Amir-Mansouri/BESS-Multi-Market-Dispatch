"""Price aFRR backup energy offers and replay sensitivity to those prices."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import pandas as pd

from .afrr_public import delivery_periods
from .auction_history import confirmed_issues
from .market import Market, afrr_backup_deadline, afrr_capacity_times, afrr_energy_gate, continuous_gate
from .reserve_activation import activation_dispatch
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


def price_offers(schedule, awards, battery, costs, recovery_prices, limits, *, projected_end_mwh=None):
    """Price the marginal metered energy and the change in terminal inventory value."""
    mw = schedule * 4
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
    inventory = 0. if projected_end_mwh is None else projected_end_mwh - battery.target_soc_mwh

    def inventory_value(delta):
        return np.minimum(delta, 0.) * replace_charge + np.maximum(delta, 0.) * sell_charge

    base_cost, base_change = metered_cost(mw), charge_change(mw, battery)
    quotes, break_even, clipped = np.full(awards.shape, np.nan), np.full(awards.shape, np.nan), np.zeros(awards.shape, dtype=bool)
    for side, sign, rounding in ((0, 1, np.ceil), (1, -1, np.floor)):
        changed = mw + sign * awards[:, side]
        charge_delta = charge_change(changed, battery) - base_change
        value_change = inventory_value(inventory + charge_delta / 4) - inventory_value(inventory)
        cost = metered_cost(changed) - base_cost - 4 * value_change
        active = awards[:, side] > 0
        break_even[active, side] = sign * cost[active] / awards[active, side]
        rounded = rounding(break_even[active, side] * 100 - sign * 1e-8) / 100
        quotes[active, side] = np.clip(rounded, limits.min_eur_mwh, limits.max_eur_mwh)
        clipped[active, side] = rounded != quotes[active, side]
    return quotes, break_even, clipped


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
    schedule, awards = np.asarray(schedule, dtype=float), np.asarray(awards, dtype=float)
    if (schedule.shape != (len(timeline),) or awards.shape != (len(timeline), 2)
            or not np.isfinite(schedule).all() or not np.isfinite(awards).all() or (awards < 0).any()
            or (awards > 9999).any() or not np.allclose(awards, np.round(awards), atol=1e-7, rtol=0)
            or np.any(4 * schedule + awards[:, 0] > battery.export_mw + 1e-7)
            or np.any(4 * schedule - awards[:, 1] < -battery.import_mw - 1e-7)):
        raise ValueError("aFRR backup offers must cover whole-MW awards within the confirmed battery power limits")
    quotes, break_even, clipped = price_offers(schedule, awards, battery, costs, recovery_prices, limits)
    ledger = [{"delivery_utc": timeline[t], "decision_utc": decision_at, "award_known_utc": award_received_at,
               "position_known_utc": position_known_at, "latest_update_utc": afrr_energy_gate(timeline[t]),
               "direction": "up" if side == 0 else "down", "mandatory_mw": awards[t, side],
               "offered_mw": awards[t, side], "limit_eur_mwh": quotes[t, side], "break_even_eur_mwh": break_even[t, side],
               "price_was_clipped": bool(clipped[t, side])}
              for t, side in np.argwhere(awards > 0)]
    return quotes, ledger


@dataclass(frozen=True)
class OfferUpdate:
    period: int
    decision_at: pd.Timestamp
    last_confirmation: pd.Timestamp
    schedule: np.ndarray | None


def offer_updates(day, timeline, initial, settled, orders, awards, position_known_at):
    """Reconstruct known energy positions without reading later fills into a bid."""
    auction_results, continuous_fills = [], []
    final = initial.copy()
    for market in (Market.IDA2, Market.IDA3):
        name = market.value.lower()
        gate = pd.Timestamp(market.intraday_gate(day))
        submitted = settled[f"{name}_bid_mw"].to_numpy() != 0
        fills = settled[f"{name}_filled_mwh"].to_numpy()
        if np.any(fills[~submitted]):
            raise ValueError("Auction fills require a recorded submitted bid")
        final += fills
        if submitted.any():
            published = confirmed_issues(settled.loc[submitted, f"{name}_position_known_at"], gate)
            release = published.max() if published.notna().all() else pd.NaT
            auction_results.append((gate, release, fills))
    for order in orders:
        fill = order["filled_mwh"]
        if fill == 0:
            continue
        stamp, expiry = order["delivery_utc"], order["expiry_utc"]
        if (stamp not in timeline or expiry.utcoffset() is None or not np.isfinite(fill)
                or not order["decision_utc"] < expiry <= continuous_gate(stamp)):
            raise ValueError("Continuous fills require a valid order window and delivery quarter")
        t = timeline.get_loc(stamp)
        final[t] += fill
        continuous_fills.append((expiry, t, fill))
    if not np.allclose(final, settled["scheduled_mwh"], atol=1e-6, rtol=0):
        raise ValueError("Confirmed energy trade ledger does not reconcile to the final schedule")
    updates = []
    for t in np.flatnonzero(awards.any(axis=1)):
        decision = pd.Timestamp(afrr_energy_gate(timeline[t])) - pd.Timedelta(minutes=1)
        if pd.isna(position_known_at) or position_known_at >= decision:
            updates.append(OfferUpdate(t, decision, pd.NaT, None))
            continue
        position = initial.copy()
        confirmed = position_known_at
        for gate, release, fills in auction_results:
            if gate >= decision:
                continue
            if pd.isna(release) or release >= decision:
                position = None
                break
            confirmed = max(confirmed, release)
            position += fills
        if position is not None:
            for expiry, product, fill in continuous_fills:
                if expiry < decision:
                    position[product] += fill
                    confirmed = max(confirmed, expiry)
        updates.append(OfferUpdate(t, decision, confirmed, position))
    return updates


def rolling_offer_profile(updates, timeline, profile, backup_prices, awards, battery, costs, recovery_prices, limits,
                          *, export_first):
    """Reprice from confirmed trades and simulated charge observations before each update."""
    fractions, rates = profile
    called = np.zeros_like(fractions)
    ends = timeline + pd.Timedelta(minutes=15)
    ledger = []
    for update in updates:
        t, decision, position = update.period, update.decision_at, update.schedule
        quote = backup_prices[t]
        observed = projected = np.nan
        observed_at = pd.NaT
        if position is not None:
            completed = ends.searchsorted(decision, side="left")
            observed = battery.initial_soc_mwh
            if completed:
                _, _, charge, _, _, _, _ = activation_dispatch(
                    position[:completed], awards[:completed], called[:completed], battery, completed,
                    export_first=export_first,
                )
                observed = charge[-1]
                observed_at = ends[completed - 1]
            projected = observed + charge_change(position[completed:], battery).sum()
            planned, _, _ = price_offers(position[t:t + 1], awards[t:t + 1], battery, costs, recovery_prices,
                                         limits, projected_end_mwh=projected)
            quote = planned[0]
        # The call outcome enters the simulation only after setting this quarter's price.
        called[t:t + 1], _ = effective_price_profile((fractions[t:t + 1], rates[t:t + 1]), quote[None, :])
        for side in np.flatnonzero(awards[t]):
            ledger.append({"delivery_utc": timeline[t], "decision_utc": decision, "latest_update_utc": afrr_energy_gate(timeline[t]),
                           "energy_position_known_utc": update.last_confirmation, "soc_observed_utc": observed_at,
                           "observed_soc_mwh": observed, "projected_end_mwh": projected,
                           "direction": "up" if side == 0 else "down", "offered_mw": awards[t, side],
                           "backup_eur_mwh": backup_prices[t, side], "limit_eur_mwh": quote[side],
                           "used_backup": position is None})
    return (called, rates), ledger


def effective_price_profile(profile, quotes):
    """Apply a quarter-hour effective-price sensitivity to an observed duty path."""
    fractions, rates = profile
    if quotes.shape != fractions.shape or quotes.shape != rates.shape:
        raise ValueError("Backup prices and activation profiles must share the same delivery periods")
    # Unquoted directions have no awarded MW. Keep their duration at baseline.
    accepted = np.column_stack((rates[:, 0] >= quotes[:, 0], rates[:, 1] <= quotes[:, 1]))
    return np.where(accepted, fractions, 0.), rates
