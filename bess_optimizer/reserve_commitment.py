"""Protect cleared reserve when later energy trades can fill independently."""

from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo

from .activation_risk import validate_fractions


def charge_change(net_mwh, battery):
    return np.maximum(-net_mwh, 0) * battery.charge_efficiency - np.maximum(net_mwh, 0) / battery.discharge_efficiency


@dataclass(frozen=True)
class ReserveCommitment:
    up_mw: np.ndarray
    down_mw: np.ndarray
    duration_periods: int
    terminal_margin_mwh: float
    allow_mode_switch: bool = False
    repeat_fractions: np.ndarray | None = None

    @property
    def recovery_start(self):
        active = np.flatnonzero((self.up_mw > 0) | (self.down_mw > 0))
        return int(active[-1] + 1) if active.size else 0

    def protection(self, baseline, hours, battery):
        up, down = self.up_mw * hours, self.down_mw * hours
        if (up.shape != baseline.shape or down.shape != baseline.shape or not np.isfinite([up, down]).all()
                or min(up.min(), down.min()) < 0 or not 1 <= self.duration_periods <= len(baseline)
                or not np.isfinite(self.terminal_margin_mwh) or self.terminal_margin_mwh < 0):
            raise ValueError("Reserve commitments must align with delivery and have valid capacity and duration")
        lower = -battery.import_mw * hours + down
        upper = battery.export_mw * hours - up
        if not self.allow_mode_switch:
            active = (up > 0) | (down > 0)
            lower = np.where(active & (baseline > 1e-8), down, lower)
            upper = np.where(active & (baseline < -1e-8), -up, upper)
            idle = active & (np.abs(baseline) <= 1e-8)
            lower = np.where(idle & (up > 0), 0, lower)
            upper = np.where(idle & (down > 0), 0, upper)
        base_change = charge_change(baseline, battery)
        ends = np.arange(1, len(baseline) + 1)
        starts = np.maximum(ends - self.duration_periods, 0)

        def worst_burst(shift):
            cumulative = np.r_[0, np.cumsum(shift)]
            return np.maximum.accumulate(cumulative[ends] - cumulative[starts])

        loss = worst_burst(base_change - charge_change(baseline + up, battery))
        gain = worst_burst(charge_change(baseline - down, battery) - base_change)
        if self.repeat_fractions is not None:
            duty = validate_fractions(self.repeat_fractions, len(baseline))
            repeated = np.cumsum(np.column_stack((up, down)) * duty / battery.discharge_efficiency, axis=0)
            loss, gain = np.maximum(loss, repeated[:, 0]), np.maximum(gain, repeated[:, 1])
        return lower, upper, loss, gain

    def baseline_is_feasible(self, baseline, hours, battery, recovery_start, terminal_tolerance):
        """Check whether leaving the position unchanged still covers reserve and recovery."""
        return self.position_status(baseline, hours, battery, recovery_start, terminal_tolerance)[0]

    def position_status(self, baseline, hours, battery, recovery_start, terminal_tolerance):
        """Distinguish the planning buffer from physical delivery and recovery limits."""
        lower, upper, loss, gain = self.protection(baseline, hours, battery)
        soc = battery.initial_soc_mwh + np.cumsum(charge_change(baseline, battery))
        physical_lo, physical_hi = self.inventory_limits(hours, battery, loss, gain, recovery_start, None,
                                                         planning_buffer=False)
        minimum, maximum = self.inventory_limits(hours, battery, loss, gain, recovery_start, terminal_tolerance)
        eps = 1e-7
        delivery = bool(np.all(baseline >= lower - eps) and np.all(baseline <= upper + eps)
                        and np.all(soc >= physical_lo - eps) and np.all(soc <= physical_hi + eps))
        buffer = delivery and bool(np.all(soc >= minimum - eps) and np.all(soc <= maximum + eps))
        return buffer, delivery

    def inventory_limits(self, hours, battery, loss, gain, recovery_start, terminal_tolerance, *, planning_buffer=True):
        target = battery.target_soc_mwh
        minimum, maximum = loss.copy(), battery.usable_mwh - gain
        if planning_buffer:
            minimum[-1] = max(minimum[-1], target - self.terminal_margin_mwh + loss[-1])
            maximum[-1] = min(maximum[-1], target + self.terminal_margin_mwh - gain[-1])
            if terminal_tolerance is not None:
                minimum[-1] = max(minimum[-1], target - terminal_tolerance)
                maximum[-1] = min(maximum[-1], target + terminal_tolerance)
        if recovery_start:
            t, remaining = recovery_start - 1, hours[recovery_start:].sum()
            minimum[t] = max(minimum[t], target - remaining * battery.import_mw * battery.charge_efficiency + loss[t])
            maximum[t] = min(maximum[t], target + remaining * battery.export_mw / battery.discharge_efficiency - gain[t])
        return minimum, maximum

    def protect_orders(self, model, baseline, hours, battery, recovery_start):
        """Protect against adverse partial fills and the configured activation risks."""
        lower, upper, loss, gain = self.protection(baseline, hours, battery)
        if (baseline < lower - 1e-6).any() or (baseline > upper + 1e-6).any():
            raise ValueError("The known energy position already conflicts with the awarded reserve")
        # Combining the baseline activation shift with the order model's adverse
        # fill slopes is conservative even when activation crosses zero export.
        model.reserve_limits = pyo.ConstraintList()
        for t in model.period:
            model.reserve_limits.add(model.buy[t] <= max(0, baseline[t] - lower[t]))
            model.reserve_limits.add(model.sell[t] <= max(0, upper[t] - baseline[t]))
            model.reserve_limits.add(model.soc_low[t] >= loss[t])
            model.reserve_limits.add(model.soc_high[t] <= battery.usable_mwh - gain[t])
        last = len(baseline) - 1
        target = battery.target_soc_mwh
        model.reserve_limits.add(model.soc_low[last] >= target - self.terminal_margin_mwh + loss[last])
        model.reserve_limits.add(model.soc_high[last] <= target + self.terminal_margin_mwh - gain[last])
        if recovery_start:
            t = recovery_start - 1
            remaining = hours[recovery_start:].sum()
            model.reserve_limits.add(model.soc_low[t] >= target
                                     - remaining * battery.import_mw * battery.charge_efficiency + loss[t])
            model.reserve_limits.add(model.soc_high[t] <= target
                                     + remaining * battery.export_mw / battery.discharge_efficiency - gain[t])
