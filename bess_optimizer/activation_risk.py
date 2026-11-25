"""Estimate and protect cumulative aFRR calls using prior system observations."""

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .market import MADRID

REPEAT_FIELDS = ("repeat_up_fraction", "repeat_down_fraction")
REPEAT_HISTORY = {"lookback_days": 28, "delay_days": 3, "quantile": .9, "min_days_per_quarter": 7}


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


def repeat_call_fractions(history, periods):
    """Use only earlier dates, with a publication delay before the bid gate."""
    local = periods.tz_convert(MADRID)
    day = local[0].tz_localize(None).normalize()
    edge = day - pd.Timedelta(days=REPEAT_HISTORY["delay_days"])
    start = edge - pd.Timedelta(days=REPEAT_HISTORY["lookback_days"] - 1)
    earlier = history.loc[history["date"].between(start, edge)]
    daily = earlier.groupby(["quarter", "date"])[list(REPEAT_FIELDS)].max()
    by_quarter = daily.groupby(level="quarter")
    estimated = by_quarter.quantile(REPEAT_HISTORY["quantile"]).where(
        by_quarter.size().ge(REPEAT_HISTORY["min_days_per_quarter"]), axis=0)
    profile = estimated.reindex(local.hour * 4 + local.minute // 15).to_numpy()
    return profile if np.isfinite(profile).all() else None


def validate_fractions(fractions, count):
    values = np.asarray(fractions, dtype=float)
    if values.shape != (count, 2) or not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError("Repeated activation fractions must align with both directions and lie between zero and one")
    return values


def protect_repeated_calls(block, soc, up, down, fractions, battery, terminal_margin, recovery_start):
    """Keep charge available for cumulative same-direction calls across the day."""
    count = len(soc)
    duty = validate_fractions(fractions, count) * .25 / battery.discharge_efficiency
    block.cumulative = pyo.Var(range(count), range(2), domain=pyo.NonNegativeReals)
    block.repeat_limits = pyo.ConstraintList()
    target = battery.target_soc_mwh
    for t in range(count):
        loss, gain = block.cumulative[t, 0], block.cumulative[t, 1]
        for side, amount in enumerate((up[t], down[t])):
            previous = block.cumulative[t - 1, side] if t else 0.
            block.repeat_limits.add(block.cumulative[t, side] == previous + duty[t, side] * amount)
        block.repeat_limits.add(soc[t] >= loss)
        block.repeat_limits.add(soc[t] <= battery.usable_mwh - gain)
        if t == count - 1:
            block.repeat_limits.add(soc[t] >= target - terminal_margin + loss)
            block.repeat_limits.add(soc[t] <= target + terminal_margin - gain)
        if 0 < recovery_start < count and t == recovery_start - 1:
            hours = .25 * (count - recovery_start)
            block.repeat_limits.add(soc[t] >= target - hours * battery.import_mw * battery.charge_efficiency + loss)
            block.repeat_limits.add(soc[t] <= target + hours * battery.export_mw / battery.discharge_efficiency - gain)
