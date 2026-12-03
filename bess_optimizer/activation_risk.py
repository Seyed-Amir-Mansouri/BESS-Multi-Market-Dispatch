"""Estimate and protect cumulative aFRR calls using prior system observations."""

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .market import MADRID

REPEAT_FIELDS = ("repeat_up_fraction", "repeat_down_fraction")
REPEAT_CALL_QUANTILE = .9
REPEAT_HISTORY = {"lookback_days": 28, "delay_days": 3, "min_days_per_quarter": 7}


def repeat_guard_settings(combine_full_call, mode_specific_efficiency=False, *, quantile=REPEAT_CALL_QUANTILE):
    settings = {**REPEAT_HISTORY, "quantile": quantile}
    if combine_full_call:
        settings["combine_full_call"] = True
    if mode_specific_efficiency:
        settings["mode_specific_efficiency"] = True
    return settings


def read_activation_history(path):
    directions = ("up", "down")
    volumes = [f"afrr_activation_{side}_mwh" for side in directions]
    reserves = [f"afrr_reserve_{side}_mw" for side in directions]
    data = pd.read_csv(path, usecols=["delivery_utc", *volumes, *reserves])
    stamps = pd.DatetimeIndex(pd.to_datetime(data["delivery_utc"], utc=True, format="mixed"))
    if stamps.hasnans or not stamps.is_unique:
        raise ValueError("Expected unique dated system activations for reserve planning")
    called, available = (data[fields].to_numpy(dtype=float) for fields in (volumes, reserves))
    valid = (np.isfinite(called) & np.isfinite(available) & (called >= 0) & (available >= 0)
             & ((available > 0) | (called == 0))).all(axis=1)
    fraction = np.divide(called, .25 * available, out=np.zeros_like(called), where=(available > 0) & valid[:, None])
    fraction /= np.maximum(fraction.sum(axis=1, keepdims=True), 1.)
    local = stamps[valid].tz_convert(MADRID)
    return pd.DataFrame(fraction[valid], columns=REPEAT_FIELDS).assign(
        date=local.tz_localize(None).normalize(), quarter=local.hour * 4 + local.minute // 15)


def repeat_call_fractions(history, periods, *, quantile=REPEAT_CALL_QUANTILE):
    """Use only earlier dates, with a publication delay before the bid gate."""
    if not 0 < quantile <= 1:
        raise ValueError("Repeated-call quantile must be greater than zero and at most one")
    local = periods.tz_convert(MADRID)
    day = local[0].tz_localize(None).normalize()
    edge = day - pd.Timedelta(days=REPEAT_HISTORY["delay_days"])
    start = edge - pd.Timedelta(days=REPEAT_HISTORY["lookback_days"] - 1)
    earlier = history.loc[history["date"].between(start, edge)]
    daily = earlier.groupby(["quarter", "date"])[list(REPEAT_FIELDS)].max()
    by_quarter = daily.groupby(level="quarter")
    estimated = by_quarter.quantile(quantile).where(
        by_quarter.size().ge(REPEAT_HISTORY["min_days_per_quarter"]), axis=0)
    profile = estimated.reindex(local.hour * 4 + local.minute // 15).to_numpy()
    return profile if np.isfinite(profile).all() else None


def validate_fractions(fractions, count):
    values = np.asarray(fractions, dtype=float)
    if values.shape != (count, 2) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Repeated activation fractions must align with both directions and lie between zero and one")
    return values


def fixed_mode_charge_rates(position, battery):
    """Convert an upward or downward energy change into stored energy in fixed power modes."""
    charge, discharge = battery.charge_efficiency, 1 / battery.discharge_efficiency
    return np.column_stack((np.where(position < -1e-8, charge, discharge),
                            np.where(position > 0., discharge, charge)))


def protect_repeated_calls(block, soc, up, down, fractions, battery, terminal_margin, recovery_start, *,
                           combine_full_call=False, allow_mode_switch=False, full_call_shifts=None, target_soc=None,
                           opening_soc=None):
    """Keep charge available for cumulative same-direction calls across the day."""
    count = len(soc)
    fraction = validate_fractions(fractions, count)
    if full_call_shifts is None:
        slope = .25 / battery.discharge_efficiency
        full_call_shifts = ([slope * up[t] for t in range(count)], [slope * down[t] for t in range(count)])
    block.cumulative = pyo.Var(range(count), range(2), domain=pyo.NonNegativeReals)
    if combine_full_call:
        block.extra_call = pyo.Var(range(count), range(2), domain=pyo.NonNegativeReals)
    block.repeat_limits = pyo.ConstraintList()
    target = battery.target_soc_mwh if target_soc is None else target_soc
    for t in range(count):
        loss, gain = block.cumulative[t, 0], block.cumulative[t, 1]
        for side, shifts in enumerate(full_call_shifts):
            full_shift = shifts[t]
            previous = block.cumulative[t - 1, side] if t else 0.
            block.repeat_limits.add(block.cumulative[t, side] == previous + fraction[t, side] * full_shift)
            if combine_full_call:
                extra = block.extra_call[t, side]
                block.repeat_limits.add(extra >= (1 - fraction[t, side]) * full_shift)
                if t:
                    block.repeat_limits.add(extra >= block.extra_call[t - 1, side])
        physical_loss = loss + block.extra_call[t, 0] if combine_full_call else loss
        physical_gain = gain + block.extra_call[t, 1] if combine_full_call else gain
        block.repeat_limits.add(soc[t] >= physical_loss)
        block.repeat_limits.add(soc[t] <= battery.usable_mwh - physical_gain)
        if combine_full_call and allow_mode_switch:
            # A reversal can reach an extreme before the end-of-quarter charge.
            opening = soc[t - 1] if t else battery.initial_soc_mwh if opening_soc is None else opening_soc
            block.repeat_limits.add(opening >= physical_loss)
            block.repeat_limits.add(opening <= battery.usable_mwh - physical_gain)
        if t == count - 1:
            # The planning allowance covers ordinary stress. The combined case
            # can use the separately priced charge recovery window.
            block.repeat_limits.add(soc[t] >= target - terminal_margin + loss)
            block.repeat_limits.add(soc[t] <= target + terminal_margin - gain)
        if 0 < recovery_start < count and t == recovery_start - 1:
            hours = .25 * (count - recovery_start)
            block.repeat_limits.add(soc[t] >= target - hours * battery.import_mw * battery.charge_efficiency + physical_loss)
            block.repeat_limits.add(soc[t] <= target + hours * battery.export_mw / battery.discharge_efficiency - physical_gain)
