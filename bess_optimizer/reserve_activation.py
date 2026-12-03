"""Replay daily aFRR utilization paths using public provider settlements."""

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .market import MADRID, Market
from .reserve import QUARTER_HOURS
from .reserve_commitment import ReserveCommitment, charge_change
from .reserve_repair import corrective_bids, economic_correction
from .settlement import energy_settlement


def provider_profiles(path, capacity):
    """Estimate directional utilization and volume-weighted rates from the archive."""
    directions = ["up", "down"]
    volume_fields = [f"{side}_mwh" for side in directions]
    price_fields = [f"{side}_eur_mwh" for side in directions]
    records = pd.read_csv(path, usecols=["delivery_utc", "provider", *volume_fields, *price_fields])
    records["delivery_utc"] = pd.to_datetime(records["delivery_utc"], utc=True, format="mixed")
    if records.empty or records[["delivery_utc", "provider"]].isna().any().any():
        raise ValueError("The activation archive requires dated provider records")
    if records.duplicated(["delivery_utc", "provider"]).any():
        raise ValueError("Select one activation settlement revision per provider and interval")
    for volume, price in zip(volume_fields, price_fields, strict=True):
        if (not np.isfinite(records[volume]).all() or records[volume].lt(0).any()
                or not np.isfinite(records.loc[records[volume].gt(0), price]).all()):
            raise ValueError("Provider volumes must be nonnegative and all active volumes must have a price")
        records[price] = records[volume] * records[price].where(records[volume].gt(0), 0)
    totals = records.groupby("delivery_utc")[volume_fields + price_fields].sum()
    public_award = (capacity.pivot(index="delivery_utc", columns="direction", values="public_award_mw")
                    .reindex(index=totals.index, columns=directions).to_numpy(dtype=float))
    volumes = totals[volume_fields].to_numpy(dtype=float)
    rates = np.divide(totals[price_fields].to_numpy(), volumes, out=np.zeros_like(volumes), where=volumes > 0)
    return daily_profiles(totals.index, volumes, public_award, rates)


def system_profiles(path, first, last):
    """Read published system activations for a delivery date range."""
    directions = ("up", "down")
    volumes = [f"afrr_activation_{side}_mwh" for side in directions]
    supply = [f"afrr_reserve_{side}_mw" for side in directions]
    prices = [f"afrr_energy_{side}_price" for side in directions]
    market = pd.read_csv(path, usecols=["delivery_utc", *volumes, *supply, *prices])
    stamps = pd.DatetimeIndex(pd.to_datetime(market["delivery_utc"], utc=True, format="mixed"))
    if stamps.hasnans or not stamps.is_unique:
        raise ValueError("Expected unique dated system activations")
    local = stamps.tz_convert(MADRID).date
    selected = (local >= first) & (local <= last)
    return daily_profiles(stamps[selected], market.loc[selected, volumes].to_numpy(dtype=float),
                          market.loc[selected, supply].to_numpy(dtype=float), market.loc[selected, prices].to_numpy(dtype=float))


def daily_profiles(stamps, volumes, public_award, rates):
    valid = (np.isfinite(public_award) & (public_award >= 0) & np.isfinite(volumes) & (volumes >= 0)
             & ((public_award > 0) | (volumes == 0)) & (np.isfinite(rates) | (volumes == 0))).all(axis=1)
    volumes = np.where(valid[:, None], volumes, 0.)
    rates = np.where(volumes > 0, rates, 0.)
    fractions = np.divide(volumes, public_award * QUARTER_HOURS, out=np.zeros_like(volumes), where=public_award > 0)
    # Aggregate provider directions can overlap. Compress them to fit one battery's quarter-hour.
    utilization = fractions.sum(axis=1)
    fractions /= np.maximum(utilization[:, None], 1.0)
    profiles, excluded = {}, []
    for day in sorted(set(stamps.tz_convert(MADRID).date)):
        periods = pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))
        indexer = stamps.get_indexer(periods)
        if (indexer < 0).any() or not valid[indexer].all():
            excluded.append(day.isoformat())
            continue
        profiles[day.isoformat()] = (fractions[indexer], rates[indexer])
    if not profiles:
        raise ValueError("No complete activation days have matching public reserve volumes")
    return profiles, excluded, int((valid & (utilization > 1 + 1e-9)).sum())


def recovery_soc_bounds(battery, hours_left):
    floor = max(0., battery.target_soc_mwh - hours_left * battery.import_mw * battery.charge_efficiency)
    ceiling = min(battery.usable_mwh, battery.target_soc_mwh + hours_left * battery.export_mw / battery.discharge_efficiency)
    return floor, ceiling


def clamp_recovery_soc(rules, proposed, actual, below, above, battery, hours_left, max_change, *, target_soc=None):
    """Keep the scheduled SOC change unless reaching the target requires a correction."""
    if target_soc is None:
        floor, ceiling = recovery_soc_bounds(battery, hours_left)
        actual.setlb(floor)
        actual.setub(ceiling)
        if floor == ceiling:
            below.fix(0)
            above.fix(0)
            return
    else:
        # The linked hindsight chooses its midnight inventory. Linearize the
        # exact same reachable interval and projection used in physical replay.
        parent = rules.parent_block()
        bounds = pyo.Block(concrete=True)
        parent.add_component(f"recovery_bounds_{len(rules)}", bounds)
        bounds.floor = pyo.Var(bounds=(0., battery.usable_mwh))
        bounds.ceiling = pyo.Var(bounds=(0., battery.usable_mwh))
        bounds.positive = pyo.Var(domain=pyo.Binary)
        bounds.capped = pyo.Var(domain=pyo.Binary)
        lower = target_soc - hours_left * battery.import_mw * battery.charge_efficiency
        upper = target_soc + hours_left * battery.export_mw / battery.discharge_efficiency
        big = battery.usable_mwh + hours_left * max(battery.import_mw, battery.export_mw) / battery.discharge_efficiency
        floor, ceiling = bounds.floor, bounds.ceiling
        rules.add(floor >= lower)
        rules.add(floor <= battery.usable_mwh * bounds.positive)
        rules.add(floor <= lower + big * (1 - bounds.positive))
        rules.add(ceiling <= upper)
        rules.add(ceiling >= battery.usable_mwh * bounds.capped)
        rules.add(ceiling >= upper - big * bounds.capped)
        rules.add(actual >= floor)
        rules.add(actual <= ceiling)
    big = battery.usable_mwh + max_change
    rules.add(below + above <= 1)
    rules.add(actual - proposed >= -big * above)
    rules.add(actual - proposed <= big * below)
    # A constant bound keeps the linked target formulation linear.
    span = ceiling - floor if target_soc is None else battery.usable_mwh
    rules.add(actual <= floor + span * (1 - below))
    rules.add(actual >= ceiling - span * (1 - above))


def activation_dispatch(schedule, awards, fractions, battery, recovery_start, *, export_first, power_wear=None):
    """Follow each requested sub-interval within physical limits and record every shortfall."""
    count = len(schedule)
    if (awards.shape != (count, 2) or fractions.shape != awards.shape or not 0 <= recovery_start <= count
            or not np.isfinite(schedule).all() or not np.isfinite(awards).all()
            or not np.isfinite(fractions).all() or (awards < 0).any() or (fractions < 0).any()
            or (fractions.sum(axis=1) > 1 + 1e-9).any() or awards[recovery_start:].any()):
        raise ValueError("Activation replay requires aligned reserve-free recovery periods and valid duty fractions")

    imported, exported, end_soc = np.zeros((3, count))
    delivered = np.zeros_like(awards, dtype=float)
    requested = awards * fractions * QUARTER_HOURS
    soc = lowest = highest = battery.initial_soc_mwh
    for period, scheduled in enumerate(schedule):
        baseline = scheduled / QUARTER_HOURS
        if period >= recovery_start:
            hours_left = (count - period - 1) * QUARTER_HOURS
            # Follow the energy position while the remaining periods can still restore the target.
            min_soc, max_soc = recovery_soc_bounds(battery, hours_left)
            min_power = (soc - max_soc) / QUARTER_HOURS
            max_power = (soc - min_soc) / QUARTER_HOURS
            min_power *= battery.discharge_efficiency if min_power >= 0 else 1 / battery.charge_efficiency
            max_power *= battery.discharge_efficiency if max_power >= 0 else 1 / battery.charge_efficiency
            segments = [(float(np.clip(baseline, min_power, max_power)), QUARTER_HOURS, None)]
        else:
            up, down = fractions[period]
            segments = [(baseline + awards[period, 0], up * QUARTER_HOURS, 0),
                        (baseline - awards[period, 1], down * QUARTER_HOURS, 1),
                        (baseline, max(0., 1 - up - down) * QUARTER_HOURS, None)]
            segments.sort(key=lambda segment: segment[0], reverse=export_first)
        for power, duration, side in segments:
            if duration <= 0:
                continue
            meter = float(np.clip(power * duration,
                                  -min(battery.import_mw * duration, (battery.usable_mwh - soc) / battery.charge_efficiency),
                                  min(battery.export_mw * duration, soc * battery.discharge_efficiency)))
            charge, discharge = max(-meter, 0.), max(meter, 0.)
            imported[period] += charge
            exported[period] += discharge
            if power_wear is not None:
                threshold, high_power = power_wear
                high_power[period] += max(0., discharge - threshold * duration)
            soc = float(np.clip(soc + charge * battery.charge_efficiency - discharge / battery.discharge_efficiency,
                                0, battery.usable_mwh))
            lowest, highest = min(lowest, soc), max(highest, soc)
            if side is not None:
                directional = (meter - baseline * duration) * (1 if side == 0 else -1)
                delivered[period, side] += np.clip(directional, 0., requested[period, side])
        end_soc[period] = soc
    return imported, exported, end_soc, requested, delivered, lowest, highest


@dataclass
class ActivationObserver:
    reserve: ReserveCommitment
    fractions: np.ndarray
    rates: np.ndarray
    export_first: bool
    corrective_trades: bool = False
    recovery_prices: np.ndarray | None = None
    corrective_price_offset_eur_mwh: float = 0.
    records: list = field(default_factory=list, init=False)
    result: dict = field(default_factory=dict, init=False)

    def __post_init__(self):
        if not np.isfinite(self.corrective_price_offset_eur_mwh) or self.corrective_price_offset_eur_mwh < 0:
            raise ValueError("The corrective price offset must be finite and nonnegative")

    def planning_position(self, schedule, timeline, decision, battery, recovery_start, tolerance, stage):
        """Represent completed physical intervals in the planner without changing financial positions."""
        ends = timeline + pd.Timedelta(minutes=15)
        count = int(ends.searchsorted(decision, side="left"))
        if count > recovery_start:
            raise ValueError("Trading observations must precede the final charge recovery window")
        observed = battery.initial_soc_mwh
        scheduled = observed + charge_change(schedule[:count], battery).sum()
        position = schedule.copy()
        if count:
            awards = np.column_stack((self.reserve.up_mw[:count], self.reserve.down_mw[:count]))
            _, _, soc, _, _, _, _ = activation_dispatch(schedule[:count], awards, self.fractions[:count], battery, count,
                                                         export_first=self.export_first)
            observed = soc[-1]
            change = np.diff(soc, prepend=battery.initial_soc_mwh)
            position[:count] = np.where(change >= 0, -change / battery.charge_efficiency, -change * battery.discharge_efficiency)
        pending = np.arange(len(schedule)) >= count
        remaining = replace(self.reserve, up_mw=np.where(pending, self.reserve.up_mw, 0.),
                            down_mw=np.where(pending, self.reserve.down_mw, 0.))
        feasible, delivery = remaining.position_status(position, np.full(len(schedule), QUARTER_HOURS), battery,
                                                        recovery_start, tolerance)
        self.records.append({"decision_utc": decision, "stage": stage, "completed_periods": count,
                             "soc_observed_at": ends[count - 1] if count else pd.NaT,
                             "observed_soc_mwh": observed, "scheduled_soc_mwh": scheduled,
                             "position_supports_reserve": feasible, "delivery_at_risk": not delivery, "corrective_offered_mwh": 0.,
                             "corrective_filled_mwh": 0., "corrective_restored_margin": False})
        return position, remaining, feasible

    def quote_correction(self, position, hours, battery, economics, reserve, recovery_start, tolerance, solver,
                         costs, assumptions, risk):
        inputs = position, hours, battery, economics, reserve, recovery_start, tolerance, solver
        if self.recovery_prices is None or self.records[-1]["delivery_at_risk"]:
            return corrective_bids(*inputs, planning_buffer=self.recovery_prices is None)
        return economic_correction(*inputs, costs, assumptions, self.recovery_prices, risk)

    def record_correction(self, position, reserve, hours, battery, recovery_start, tolerance, offered, fills):
        self.records[-1].update(corrective_offered_mwh=float(np.dot(np.abs(offered), hours)),
                                corrective_filled_mwh=float(np.abs(fills).sum()),
                                corrective_restored_margin=reserve.baseline_is_feasible(
                                    position + fills, hours, battery, recovery_start, tolerance,
                                ))


def activation_ledger(rows, awards, profile, battery, costs, recovery_start, *, export_first):
    fractions, rates = profile
    schedule = rows["scheduled_mwh"].to_numpy()
    high_power = np.zeros_like(schedule, dtype=float)
    power_wear = (costs.high_power_wear_mw, high_power) if costs.high_power_wear_eur_mwh else None
    imported, exported, soc, requested, delivered, lowest, highest = activation_dispatch(
        schedule, awards, fractions, battery, recovery_start, export_first=export_first,
        power_wear=power_wear,
    )
    adjustment = delivered[:, 0] - delivered[:, 1]
    settled = energy_settlement(imported, exported, schedule, rows["imbalance_up"].to_numpy(),
                                rows["imbalance_down"].to_numpy(), costs, 0, imbalance_adjustment_mwh=adjustment)
    activation_cash = delivered[:, 0] * rates[:, 0] - delivered[:, 1] * rates[:, 1]
    wear = exported * costs.wear_eur_mwh_discharged + high_power * costs.high_power_wear_eur_mwh
    shortfall = requested - delivered
    pre_recovery_deviation = float(np.abs(settled["deviation_mwh"][:recovery_start]).sum())
    terminal_error = float(soc[-1] - battery.target_soc_mwh)
    summary = {"requested_mwh": float(requested.sum()), "missed_mwh": float(shortfall.sum()),
               "pre_recovery_deviation_mwh": pre_recovery_deviation, "terminal_error_mwh": terminal_error,
               "minimum_soc_mwh": lowest, "maximum_soc_mwh": highest,
               "recovery_mwh": float(np.abs(settled["deviation_mwh"][recovery_start:]).sum()),
               "activation_eur": float(activation_cash.sum()),
               "fully_delivered": bool(shortfall.sum() < 1e-7 and pre_recovery_deviation < 1e-7 and abs(terminal_error) < 1e-7)}
    ledger = rows[["delivery_utc", "scheduled_mwh"]].assign(
        imported_mwh=imported, exported_mwh=exported, soc_mwh=soc, requested_up_mwh=requested[:, 0],
        requested_down_mwh=requested[:, 1], delivered_up_mwh=delivered[:, 0], delivered_down_mwh=delivered[:, 1],
        up_eur_mwh=rates[:, 0], down_eur_mwh=rates[:, 1], activation_eur=activation_cash,
        recovery_period=np.arange(len(rows)) >= recovery_start, wear_eur=wear, high_power_export_mwh=high_power,
        **{name: value for name, value in settled.items() if name != "final_import_fee_eur"},
    )
    return summary, ledger


def replay_profile(rows, awards, profile, battery, costs, recovery_start, *, export_first):
    summary, ledger = activation_ledger(rows, awards, profile, battery, costs, recovery_start, export_first=export_first)
    fields = ["imbalance_eur", "grid_charge_eur", "energy_tax_eur", "wear_eur"]
    difference = (ledger[fields].to_numpy() - rows[fields].to_numpy()) @ np.array([1, -1, -1, -1])
    delta = difference + ledger["activation_eur"].to_numpy()
    return {**summary, "energy_delta_eur": float(delta.sum())}, ledger.assign(energy_delta_eur=delta)
