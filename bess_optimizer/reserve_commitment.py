"""Protect cleared reserve when later energy trades can fill independently."""

from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo


def charge_change(net_mwh, battery):
    return np.maximum(-net_mwh, 0) * battery.charge_efficiency - np.maximum(net_mwh, 0) / battery.discharge_efficiency


@dataclass(frozen=True)
class ReserveCommitment:
    up_mw: np.ndarray
    down_mw: np.ndarray
    duration_periods: int
    terminal_margin_mwh: float
    allow_mode_switch: bool = False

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
        return lower, upper, loss, gain

    def baseline_is_feasible(self, baseline, hours, battery, recovery_start, terminal_tolerance):
        """Check whether leaving the position unchanged still covers reserve and recovery."""
        lower, upper, loss, gain = self.protection(baseline, hours, battery)
        soc = battery.initial_soc_mwh + np.cumsum(charge_change(baseline, battery))
        lo, hi = soc - loss, soc + gain
        target = battery.initial_soc_mwh
        eps = 1e-7
        if (np.any(baseline < lower - eps) or np.any(baseline > upper + eps)
                or lo.min() < -eps or hi.max() > battery.usable_mwh + eps
                or lo[-1] < target - self.terminal_margin_mwh - eps or hi[-1] > target + self.terminal_margin_mwh + eps):
            return False
        if terminal_tolerance is not None and abs(soc[-1] - target) > terminal_tolerance + eps:
            return False
        if recovery_start:
            remaining = hours[recovery_start:].sum()
            return (lo[recovery_start - 1] >= target - remaining * battery.import_mw * battery.charge_efficiency - eps
                    and hi[recovery_start - 1] <= target + remaining * battery.export_mw / battery.discharge_efficiency + eps)
        return True

    def protect_orders(self, model, baseline, hours, battery, recovery_start):
        """Use worst partial fills and the most adverse single activation at each checkpoint."""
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
        model.reserve_limits.add(model.soc_low[last] >= battery.initial_soc_mwh - self.terminal_margin_mwh + loss[last])
        model.reserve_limits.add(model.soc_high[last] <= battery.initial_soc_mwh + self.terminal_margin_mwh - gain[last])
        if recovery_start:
            t = recovery_start - 1
            remaining = hours[recovery_start:].sum()
            model.reserve_limits.add(model.soc_low[t] >= battery.initial_soc_mwh
                                     - remaining * battery.import_mw * battery.charge_efficiency + loss[t])
            model.reserve_limits.add(model.soc_high[t] <= battery.initial_soc_mwh
                                     + remaining * battery.export_mw / battery.discharge_efficiency - gain[t])
