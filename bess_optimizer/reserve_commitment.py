"""Protect cleared reserve when later energy trades can fill independently."""

from dataclasses import dataclass

import numpy as np
import pyomo.environ as pyo

from .activation_risk import fixed_mode_charge_rates, validate_fractions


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
    combine_full_call: bool = False
    mode_specific_efficiency: bool = False

    def __post_init__(self):
        if self.combine_full_call and self.repeat_fractions is None:
            raise ValueError("Combining a full call with repeated activations needs historical activation fractions")
        if self.mode_specific_efficiency and (self.repeat_fractions is None or self.allow_mode_switch):
            raise ValueError("Mode-specific repeated-call efficiency needs fixed power modes and activation history")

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
            repeated = np.cumsum(self.full_call_shifts(baseline, hours, battery) * duty, axis=0)
            loss, gain = np.maximum(loss, repeated[:, 0]), np.maximum(gain, repeated[:, 1])
        return lower, upper, loss, gain

    def baseline_is_feasible(self, baseline, hours, battery, recovery_start, terminal_tolerance):
        """Check whether leaving the position unchanged still covers reserve and recovery."""
        return self.position_status(baseline, hours, battery, recovery_start, terminal_tolerance)[0]

    def position_status(self, baseline, hours, battery, recovery_start, terminal_tolerance):
        """Distinguish the planning buffer from physical delivery and recovery limits."""
        lower, upper, loss, gain = self.protection(baseline, hours, battery)
        soc = battery.initial_soc_mwh + np.cumsum(charge_change(baseline, battery))
        combined = self.combined_margins(baseline, hours, battery, loss, gain)
        physical_lo, physical_hi = self.inventory_limits(hours, battery, loss, gain, recovery_start, None,
                                                         planning_buffer=False, combined=combined)
        minimum, maximum = self.inventory_limits(hours, battery, loss, gain, recovery_start, terminal_tolerance, combined=combined)
        eps = 1e-7
        delivery = bool(np.all(baseline >= lower - eps) and np.all(baseline <= upper + eps)
                        and np.all(soc >= physical_lo - eps) and np.all(soc <= physical_hi + eps)
                        and self.opening_covers_calls(battery, combined))
        buffer = delivery and bool(np.all(soc >= minimum - eps) and np.all(soc <= maximum + eps))
        return buffer, delivery

    def full_call_shifts(self, baseline, hours, battery):
        rates = fixed_mode_charge_rates(baseline, battery) if self.mode_specific_efficiency else 1 / battery.discharge_efficiency
        return np.column_stack((self.up_mw, self.down_mw)) * np.asarray(hours)[:, None] * rates

    def combined_margins(self, baseline, hours, battery, loss, gain):
        if not self.combine_full_call:
            return loss, gain
        duty = validate_fractions(self.repeat_fractions, len(hours))
        possible = self.full_call_shifts(baseline, hours, battery)
        repeated = np.cumsum(possible * duty, axis=0)
        extra = np.maximum.accumulate(possible * (1 - duty), axis=0)
        return np.maximum(np.column_stack((loss, gain)), repeated + extra).T

    def inventory_limits(self, hours, battery, loss, gain, recovery_start, terminal_tolerance, *, planning_buffer=True, combined=None):
        target = battery.target_soc_mwh
        physical_loss, physical_gain = (loss, gain) if combined is None else combined
        minimum, maximum = physical_loss.copy(), battery.usable_mwh - physical_gain
        if self.combine_full_call and self.allow_mode_switch:
            minimum[:-1] = np.maximum(minimum[:-1], physical_loss[1:])
            maximum[:-1] = np.minimum(maximum[:-1], battery.usable_mwh - physical_gain[1:])
        if planning_buffer:
            minimum[-1] = max(minimum[-1], target - self.terminal_margin_mwh + loss[-1])
            maximum[-1] = min(maximum[-1], target + self.terminal_margin_mwh - gain[-1])
            if terminal_tolerance is not None:
                minimum[-1] = max(minimum[-1], target - terminal_tolerance)
                maximum[-1] = min(maximum[-1], target + terminal_tolerance)
        if recovery_start:
            t, remaining = recovery_start - 1, hours[recovery_start:].sum()
            minimum[t] = max(minimum[t], target - remaining * battery.import_mw * battery.charge_efficiency + physical_loss[t])
            maximum[t] = min(maximum[t], target + remaining * battery.export_mw / battery.discharge_efficiency - physical_gain[t])
        return minimum, maximum

    def position_bounds(self, baseline, hours, battery, recovery_start, terminal_tolerance, *, planning_buffer=True):
        lower, upper, loss, gain = self.protection(baseline, hours, battery)
        minimum, maximum = self.inventory_limits(hours, battery, loss, gain, recovery_start, terminal_tolerance,
                                                 planning_buffer=planning_buffer,
                                                 combined=self.combined_margins(baseline, hours, battery, loss, gain))
        return lower, upper, minimum, maximum

    def opening_covers_calls(self, battery, combined):
        if not (self.combine_full_call and self.allow_mode_switch):
            return True
        loss, gain = combined
        return loss[0] - 1e-7 <= battery.initial_soc_mwh <= battery.usable_mwh - gain[0] + 1e-7

    def protect_orders(self, model, baseline, hours, battery, recovery_start):
        """Protect against adverse partial fills and the configured activation risks."""
        lower, upper, minimum, maximum = self.position_bounds(baseline, hours, battery, recovery_start, None)
        if (baseline < lower - 1e-6).any() or (baseline > upper + 1e-6).any():
            raise ValueError("The known energy position already conflicts with the awarded reserve")
        if self.combine_full_call and self.allow_mode_switch:
            _, _, loss, gain = self.protection(baseline, hours, battery)
            if not self.opening_covers_calls(battery, self.combined_margins(baseline, hours, battery, loss, gain)):
                raise ValueError("Opening charge cannot support the combined call")
        # Combining the baseline activation shift with the order model's adverse
        # fill slopes is conservative even when activation crosses zero export.
        model.reserve_limits = pyo.ConstraintList()
        for t in model.period:
            model.reserve_limits.add(model.buy[t] <= max(0, baseline[t] - lower[t]))
            model.reserve_limits.add(model.sell[t] <= max(0, upper[t] - baseline[t]))
            model.reserve_limits.add(model.soc_low[t] >= minimum[t])
            model.reserve_limits.add(model.soc_high[t] <= maximum[t])
