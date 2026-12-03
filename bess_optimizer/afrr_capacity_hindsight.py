"""Replay the public aFRR capacity curve at the same price with different volumes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyomo.environ as pyo

from .afrr_energy import EnergyPriceLimits
from .afrr_public import merit_order, whole_capacity_award


@dataclass(frozen=True)
class CapacitySegment:
    first_mw: int
    last_mw: int
    first_award: int
    first_cash: float
    award_step: int
    cash_step: float


@dataclass(frozen=True)
class JointReserve:
    gate: pd.Timestamp
    menus: dict[tuple[int, int], tuple[CapacitySegment, ...]]
    fractions: np.ndarray
    rates: np.ndarray
    limits: EnergyPriceLimits
    export_first: bool
    allow_mode_switch: bool
    terminal_margin_mwh: float = 2.0
    repeat_fractions: np.ndarray | None = None
    combine_full_call: bool = False
    mode_specific_efficiency: bool = False


def capacity_segments(points):
    """Encode consecutive whole-MW outcomes using integer steps with constant slopes."""
    result = []
    start = end = 0
    segment_slope = (0, 0.)
    for index in range(1, len(points)):
        mw, award, cash = points[index]
        previous_mw, previous_award, previous_cash = points[end]
        slope = (award - previous_award, round(cash - previous_cash, 7))
        if mw != previous_mw + 1 or (end > start and slope != segment_slope):
            result.append(CapacitySegment(points[start][0], previous_mw, points[start][1], points[start][2], *segment_slope))
            start = end = index
            segment_slope = (0, 0.)
        else:
            end = index
            segment_slope = slope
    result.append(CapacitySegment(points[start][0], points[end][0], points[start][1], points[start][2], *segment_slope))
    return tuple(result)


def capacity_menus(timeline, curves, saved, causal_mw, qualified, recovery_start, additional_quotes=None):
    """Use only compatible public curves and verify the recorded bid on each curve."""
    menus = {}
    for t, stamp in enumerate(timeline[:recovery_start]):
        for side, name in enumerate(("up", "down")):
            key = stamp, name
            submitted = causal_mw[t, side]
            if key not in saved.index or not bool(saved.at[key, "matched"]):
                if submitted:
                    raise ValueError("A submitted reserve bid needs a matched public clearing")
                continue
            row = saved.loc[key]
            if key not in curves or not np.isfinite([row["quote_eur_mw"], row["offer_mw"], row["public_award_mw"],
                                                     row["public_price_eur_mw"], row["simulated_award_mw"],
                                                     row["simulated_capacity_eur"]]).all():
                raise ValueError("Supply the matched curve and matching historical reserve bid for each eligible period")
            book = curves[key]
            prices = np.round(book["offer_eur_mw"].to_numpy(), 2)
            volumes = book["offered_mw"].to_numpy()
            target, limit = row["public_award_mw"], row["quote_eur_mw"]
            _, clearing = merit_order(prices, volumes, target)
            if (book["indicator"].astype(str).str.strip().ne("").any()
                    or abs(clearing - row["public_price_eur_mw"]) > .005 or row["offer_mw"] != submitted
                    or submitted > qualified[side]):
                raise ValueError("The reserve curve or offer limits differ from the recorded replay")
            rounded = "unrounded_award_mw" in row
            recorded_raw = row["unrounded_award_mw"] if rounded else row["simulated_award_mw"]
            if not np.isfinite(recorded_raw):
                raise ValueError("The public curve replay needs the simulated award before rounding")
            alternatives = additional_quotes.get(key, ()) if additional_quotes is not None else ()
            if additional_quotes is not None and (not alternatives or (submitted > 0 and limit not in alternatives)):
                raise ValueError("Every eligible product and submitted quote must appear in the common forecast menu")
            options = []
            for quote in dict.fromkeys((limit, *alternatives)):
                points = [(0, 0, 0.)]
                for offered in range(1, int(qualified[side]) + 1):
                    raw_award, price = merit_order(prices, volumes, target, quote=quote, offer_mw=offered)
                    award = whole_capacity_award(raw_award) if rounded else raw_award
                    cash = price * award
                    if quote == limit and offered == submitted and (abs(raw_award - recorded_raw) > 1e-7
                                                   or abs(award - row["simulated_award_mw"]) > 1e-7
                                                   or abs(cash - row["simulated_capacity_eur"]) > 1e-6):
                        raise ValueError("The public curve does not reproduce the original capacity award and cash")
                    if award > 0 and abs(award - round(award)) < 1e-7:
                        points.append((offered, round(award), float(cash)))
                if len(points) > 1:
                    options.extend(capacity_segments(points))
            if options:
                menus[t, side] = tuple(dict.fromkeys(options))
    return menus


def add_capacity_bids(model, reserve):
    model.capacity = pyo.Block(tuple(reserve.menus))
    for (t, side), spans in reserve.menus.items():
        block = model.capacity[t, side]
        blocks = range(len(spans))
        block.step = pyo.Var(blocks, domain=pyo.NonNegativeIntegers,
                             bounds=lambda _, n: (0, spans[n].last_mw - spans[n].first_mw))
        if len(spans) == 1 and spans[0].first_mw == 0:
            chosen = [1]
        else:
            block.selected = pyo.Var(blocks, domain=pyo.Binary)
            chosen = list(block.selected.values())
            block.one = pyo.Constraint(expr=sum(chosen) <= 1)
            block.width = pyo.Constraint(blocks, rule=lambda b, i: b.step[i] <= b.step[i].ub * chosen[i])
        block.offered = pyo.Expression(expr=sum(span.first_mw * chosen[i] + block.step[i] for i, span in enumerate(spans)))
        block.award = pyo.Expression(expr=sum(span.first_award * chosen[i] + span.award_step * block.step[i]
                                             for i, span in enumerate(spans)))
        block.cash = pyo.Expression(expr=sum(span.first_cash * chosen[i] + span.cash_step * block.step[i]
                                            for i, span in enumerate(spans)))
        rate = reserve.rates[t, side]
        most, least = ((reserve.limits.min_eur_mwh, reserve.limits.max_eur_mwh) if side == 0
                       else (-reserve.limits.max_eur_mwh, -reserve.limits.min_eur_mwh))
        priority = rate if side == 0 else -rate
        if reserve.fractions[t, side] <= 0 or priority < most:
            block.call = pyo.Expression(expr=0.)
        elif priority >= least:
            block.call = pyo.Expression(expr=block.award)
        else:
            max_award = max(span.first_award + span.award_step * (span.last_mw - span.first_mw) for span in spans)
            block.called = pyo.Var(domain=pyo.Binary)
            block.call = pyo.Var(bounds=(0., max_award))
            block.call_bounds = pyo.ConstraintList()
            block.call_bounds.add(block.call <= block.award)
            block.call_bounds.add(block.call <= max_award * block.called)
            block.call_bounds.add(block.call >= block.award - max_award * (1 - block.called))


def guard_capacity(block, capacity, positions, periods, max_buy, max_sell, *, availability, allow_mode_switch):
    if not periods:
        return
    block.capacity_limits = pyo.ConstraintList()
    if not allow_mode_switch:
        block.import_mode = pyo.Var(periods, domain=pyo.Binary)
        block.export_mode = pyo.Var(periods, domain=pyo.Binary)
    for t in periods:
        net = positions[t]
        up, down = (getattr(capacity[t, side], availability) * .25 if (t, side) in capacity else 0. for side in range(2))
        if allow_mode_switch:
            floor, ceiling = -max_buy, max_sell
        else:
            buying, selling = block.import_mode[t], block.export_mode[t]
            block.capacity_limits.add(buying + selling <= 1)
            block.capacity_limits.add(net >= -max_buy * buying)
            block.capacity_limits.add(net <= max_sell * selling)
            floor, ceiling = -max_buy * (1 - selling), max_sell * (1 - buying)
        block.capacity_limits.add(net - down >= floor)
        block.capacity_limits.add(net + up <= ceiling)


def fixed_mode_call_shifts(block, capacity, reserve, battery, count, availability):
    """Linearize charge and discharge efficiencies for variable nominal schedules."""
    if reserve.allow_mode_switch:
        raise ValueError("Mode-specific repeated-call efficiency needs fixed power modes")
    indices = tuple(reserve.menus)
    limits = {key: max(span.last_mw for span in reserve.menus[key]) for key in indices}
    block.mode_mw = pyo.Var(indices, bounds=lambda _, t, side: (0., limits[t, side]))
    block.mode_shift = pyo.ConstraintList()
    charge, discharge = battery.charge_efficiency, 1 / battery.discharge_efficiency
    shifts = ([0.] * count, [0.] * count)
    for t, side in indices:
        amount = getattr(capacity[t, side], availability)
        mode = block.import_mode[t] if side == 0 else block.export_mode[t]
        selected = block.mode_mw[t, side]
        block.mode_shift.add(selected <= limits[t, side] * mode)
        block.mode_shift.add(selected <= amount)
        block.mode_shift.add(selected >= amount - limits[t, side] * (1 - mode))
        if side == 0:
            shifts[side][t] = .25 * (discharge * amount - (discharge - charge) * selected)
        else:
            shifts[side][t] = .25 * (charge * amount + (discharge - charge) * selected)
    return shifts


def guard_single_call(block, capacity, imports, exports, inventory, battery, recovery_start, *, availability,
                      allow_mode_switch, terminal_margin_mwh, target_soc=None):
    """Protect the full nominal SOC trajectory against any one full 15-minute call."""
    count = len(inventory)
    block.loss = pyo.Var(range(count), domain=pyo.NonNegativeReals)
    block.gain = pyo.Var(range(count), domain=pyo.NonNegativeReals)
    block.call_soc = pyo.ConstraintList()
    charge, discharge = battery.charge_efficiency, 1 / battery.discharge_efficiency
    max_change = (battery.import_mw + battery.export_mw) * .25
    slack = (discharge - charge) * max_change
    if allow_mode_switch:
        block.down_charging = pyo.Var([t for t, side in capacity if side == 1], domain=pyo.Binary)
    for t in range(count):
        if t:
            block.call_soc.add(block.loss[t] >= block.loss[t - 1])
            block.call_soc.add(block.gain[t] >= block.gain[t - 1])
        block.call_soc.add(inventory[t] >= block.loss[t])
        block.call_soc.add(inventory[t] <= battery.usable_mwh - block.gain[t])
        if (t, 0) in capacity:
            up = getattr(capacity[t, 0], availability) * .25
            raised = exports[t] - imports[t] + up
            nominal = charge * imports[t] - discharge * exports[t]
            for slope in (charge, discharge):
                block.call_soc.add(block.loss[t] >= nominal + slope * raised)
        if (t, 1) in capacity:
            down = getattr(capacity[t, 1], availability) * .25
            if allow_mode_switch:
                reduced = exports[t] - imports[t] - down
                nominal = charge * imports[t] - discharge * exports[t]
                charging = block.down_charging[t]
                block.call_soc.add(reduced <= max_change * (1 - charging))
                block.call_soc.add(reduced >= -max_change * charging)
                block.call_soc.add(block.gain[t] >= -charge * reduced - nominal - slack * (1 - charging))
                block.call_soc.add(block.gain[t] >= -discharge * reduced - nominal - slack * charging)
            else:
                block.call_soc.add(block.gain[t] >= charge * down)
                block.call_soc.add(block.gain[t] >= discharge * down - slack * (1 - block.export_mode[t]))
    last = count - 1
    target, margin = battery.target_soc_mwh if target_soc is None else target_soc, terminal_margin_mwh
    block.call_soc.add(inventory[last] >= target - margin + block.loss[last])
    block.call_soc.add(inventory[last] <= target + margin - block.gain[last])
    if recovery_start:
        t = recovery_start - 1
        remaining = (count - recovery_start) * .25
        block.call_soc.add(inventory[t] >= target - remaining * battery.import_mw * charge + block.loss[t])
        block.call_soc.add(inventory[t] <= target + remaining * battery.export_mw * discharge - block.gain[t])
