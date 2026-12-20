"""Conditional scheduled mFRR pilot on the frozen two-day account, with no live orders."""

import json
from dataclasses import dataclass
from datetime import datetime, time, timedelta

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.dispatch import Battery
from bess_optimizer.market import MADRID, Market
from bess_optimizer.reserve_commitment import charge_change
from experiments.balancing_control_trace import ROOT
from experiments.mfrr_positions import CONTROL, MARKET, POSITIONS, checked, commitment, control

# The qualified incremental tranche, additional chemical-energy risk and technical
# price headroom are research assumptions. Availability is evaluated in both directions.
TRANCHE_MW = 5
RISK_MWH = 2.
ETA = .95
WEAR = 5.
SIGN = np.array([1., -1.])
LEAD_MINUTES = 27  # two minutes before the regular T-25 gate
SCENARIOS = ("depth", "competitive", "half", "outages", "adverse")
OUTPUT = ROOT / "mfrr-replay-v2"


@dataclass(frozen=True)
class Envelope:
    power: np.ndarray      # MW per direction with the two ramp shoulders protected
    slack: np.ndarray      # MWh in the cell available to the additional service
    quotes: np.ndarray     # €/MWh
    lower: np.ndarray      # projected charge after protecting adverse activation
    upper: np.ndarray


@dataclass(frozen=True)
class Gates:
    label: str
    initial: pd.Timestamp
    ready: bool
    release: pd.Timestamp
    positions_known: pd.Timestamp
    timeline: pd.DatetimeIndex
    decisions: pd.DatetimeIndex
    recovery: int
    noon: int


def clocks(rows, lag_minutes=5):
    """Assume receipt after issue and delay trading until a definitive position is available."""
    timeline = pd.DatetimeIndex(rows.delivery_utc)
    day = datetime.fromisoformat(rows.date.iat[0]).date()
    if not timeline.equals(pd.DatetimeIndex(Market.DAY_AHEAD.periods(day))) or lag_minutes < 0:
        raise ValueError("Invalid mFRR calendar or receipt assumption")
    initial = pd.Timestamp(datetime.combine(day - timedelta(days=1), time(22, 55), MADRID)).tz_convert("UTC")
    gate3 = pd.Timestamp(Market.IDA3.intraday_gate(day)).tz_convert("UTC")
    delay = pd.Timedelta(minutes=lag_minutes)
    decision = timeline - pd.Timedelta(minutes=LEAD_MINUTES)
    opening = pd.Timestamp(rows.da_known_at.iat[0]) + delay
    if rows.ida2_submitted.iat[0]:
        receipt = pd.Timestamp(rows.ida2_issue.iat[0]) + delay
        opening = max(receipt, opening) if pd.notna(receipt) and pd.notna(opening) else pd.NaT
    # Until the IDA3 decision, even an eventual "no order" is unknown.
    release = (pd.Timestamp(rows.ida3_issue.iat[0]) + delay if rows.ida3_submitted.iat[0] else gate3)
    start = int(np.flatnonzero(rows.recovery_period)[0])
    noon = int(np.flatnonzero(timeline.tz_convert(MADRID).hour >= 12)[0])
    if (pd.notna(release) and release < gate3) or rows.ida3_filled_mwh.iloc[:noon].abs().gt(1e-8).any():
        raise ValueError("A later auction cannot affect a morning schedule")
    return Gates(str(day), initial, bool(pd.notna(opening) and opening < initial), release,
                 opening, timeline, decision, start, noon)


def limits(position, da, method):
    """Simple causal benchmarks. No settlement prices or later market awards."""
    # Cost of recovering an extra discharge or selling the energy from an extra purchase.
    # A reduction of an existing import or export has different efficiency and wear.
    close = da[-4:].mean()
    buy, sell = max(0., close + 20.), close - 20.
    up = np.where(position < -1e-7, buy, WEAR + buy / ETA**2)
    down = np.where(position > 1e-7, sell, (sell - WEAR) * ETA**2)
    if method == "day-ahead":
        up, down = da + 5., da - 5.
    elif method in ("recovery", "protected"):
        up, down = np.maximum(da + 5., up), np.minimum(da - 5., down)
        if method == "protected":
            # Extra spread for unhedged closing-price risk, without reading the close.
            up += 20.
            down -= 20.
    else:
        raise ValueError("Unknown mFRR pricing policy")
    return np.column_stack((np.ceil(up * 100 - 1e-8), np.floor(down * 100 + 1e-8))) / 100


def envelope(gate, position, da, asset, held, pending, method):
    """Price a full-day ladder with room for any qualifying IDA3 fills until publication."""
    n, start = len(position), gate.recovery
    hours = np.full(n, .25)
    lower, upper, minimum, maximum = held.position_bounds(position, hours, asset, start, None,
                                                        planning_buffer=False)
    energy = asset.initial_soc_mwh + np.cumsum(charge_change(position, asset))
    margins = np.column_stack((energy - minimum, maximum - energy))
    if margins[:start].min() < -1e-6 or (held.up_mw[start:] + held.down_mw[start:]).any():
        raise ValueError(f"{gate.label} original protected dispatch is infeasible")
    if pending:
        # The auction requires every independent all-sale/all-buy endpoint to stay
        # inside the original terminal tolerance. A monotone one-sided SOC change
        # at any earlier point cannot exceed that endpoint change.
        end = asset.target_soc_mwh
        possible = [energy[-1] - max(0., end - 2.), min(40., end + 2.) - energy[-1]]
        margins[gate.noon:] -= np.maximum(possible, 0.)
    # An earlier wholesale sale or purchase can be reduced only to zero.
    lower = np.where(position > 1e-7, np.maximum(lower, 0.), lower)
    upper = np.where(position < -1e-7, np.minimum(upper, 0.), upper)
    spare = np.column_stack((upper - position, position - lower)) * 4
    power = np.zeros((n, 2), dtype=int)
    slack = np.zeros((n, 2))
    suffix = np.minimum.accumulate(margins[:start][::-1], axis=0)[::-1]
    # Require full nameplate clearance even in the two 5-minute ramp shoulders.
    if pending:
        # A provisional afternoon block must work for all programs that could
        # still result from IDA3. Withhold it if even the unit's side is unknown.
        future = position[gate.noon:]
        lo = np.maximum(future - possible[1] / ETA, lower[gate.noon:])
        hi = np.minimum(future + possible[0] / ETA, upper[gate.noon:])
        uncertain = (lo < -1e-7) & (hi > 1e-7)
        spare[gate.noon:] = np.column_stack((upper[gate.noon:] - hi, lo - lower[gate.noon:])) * 4
        spare[gate.noon + np.flatnonzero(uncertain)] = 0.
    for t in range(1, start - 1):
        power[t] = np.floor(spare[t-1:t+2].min(axis=0) + 1e-7).clip(0, TRANCHE_MW)
        slack[t] = suffix[t-1].clip(0., RISK_MWH)
    return Envelope(power, slack, limits(position, da, method), margins[:, 0], margins[:, 1])


def boards(group, gate, method):
    """Freeze bids and mandatory award obligations. Never make an earlier board from final trades."""
    asset = Battery(initial_soc_mwh=group.opening_mwh.iat[0], terminal_soc_mwh=group.closing_mwh.iat[0])
    held = commitment(group)
    position = (group.da_mwh + group.ida2_filled_mwh).to_numpy()
    da = group.price_eur_mwh.to_numpy()
    early = envelope(gate, position, da, asset, held, True, method)
    final = envelope(gate, position + group.ida3_filled_mwh.to_numpy(), da, asset, held, False, method)
    if ((final.lower[:gate.recovery] + 1e-6 < early.lower[:gate.recovery].clip(min=0)).any()
            or (final.upper[:gate.recovery] + 1e-6 < early.upper[:gate.recovery].clip(min=0)).any()):
        raise ValueError(f"{gate.label} IDA3 fill exceeded the protected pre-auction envelope")
    return early, final


def capacity(board, t, confirmed, pending):
    """Pending awards can fill independently. Never assume a later offsetting trade."""
    # Worst-case DC change for mixed-sign ramp segments and any actual fill.
    adverse = (confirmed + pending) / (4 * ETA) - confirmed[::-1] * ETA / 4
    available = np.maximum(0., board.slack[t] - adverse)
    return np.minimum(board.power[t], np.floor(4 * ETA * available + 1e-7).astype(int))


def initial_orders(board):
    """A simultaneously deliverable first submission before 23:00, without intraday feedback."""
    committed = np.zeros(2, dtype=int)
    sizes = np.zeros_like(board.power)
    known = np.zeros(2, dtype=int)
    for t in range(len(sizes)):
        sizes[t] = capacity(board, t, known, committed)
        committed += sizes[t]
    return sizes


def execution(bids, quotes, rates, volume, depth, scenario, day_number, t):
    """Counterfactual award sensitivities. No assertion of actual selection."""
    if scenario not in SCENARIOS or not quotes[0] > quotes[1]:
        raise ValueError("Invalid scenario or crossing bids")
    positive = bids > 0
    eligible = positive & (volume > 0) & ((rates - quotes) * SIGN >= 1. - 1e-8)
    if eligible.sum() > 1:
        raise ValueError("Inconsistent two-sided scheduled price")
    fills = np.where(eligible, np.minimum(bids, volume), 0).astype(int)
    if scenario == "depth":
        fills = np.minimum(fills, depth)
    elif scenario == "half":
        fills //= 2
    elif scenario == "outages" and (day_number + t // 12) % 5 == 0:
        fills[:] = 0
    elif scenario == "adverse":
        # Miss groups of very attractive downward allocations at negative prices.
        fills[(SIGN < 0) & (rates < 0)] = 0
    return fills


def dispatch(early, final, gate, prices, volume, depth, scenario):
    """T-27 decision. A T-7.5 award with one minute receipt delay reveals only t-2 and older."""
    n = len(gate.timeline)
    previous = np.zeros(2, dtype=int)
    confirmed = np.zeros(2, dtype=int)
    bids = np.zeros((n, 2), dtype=int)
    quotes = np.zeros((n, 2))
    awards = np.zeros_like(bids)
    if not gate.ready:
        return bids, quotes, awards
    ordinal = gate.timeline[0].tz_convert(MADRID).date().toordinal()
    for t, decision in enumerate(gate.decisions):
        if t >= 2:
            confirmed += awards[t-2]
        board = final if pd.notna(gate.release) and gate.release < decision else early
        bids[t] = capacity(board, t, confirmed, previous)
        quotes[t] = board.quotes[t]
        awards[t] = execution(bids[t], quotes[t], prices[t], volume[t], depth[t], scenario, ordinal, t)
        previous = bids[t]
    return bids, quotes, awards


def positive_ramp(a, b):
    """Mean positive MW over a linear ramp. Integrate the crossing triangle exactly."""
    return np.where((a >= 0) & (b >= 0), .5 * (a + b),
                    .5 * np.maximum.reduce([a, b, np.zeros_like(a)])**2 / np.maximum(np.abs(a - b), 1e-12))


def shape(program, steps, up, down):
    """Incremental PC2 ramp on top of A's meter profile under aggregate PTR tracking."""
    if steps[0] or steps[-1]:
        raise ValueError("A scheduled ramp cannot cross a daily handoff")
    base = 4 * program
    plateau = base + steps
    left = base + .5 * (steps + np.roll(steps, 1))
    right = base + .5 * (steps + np.roll(steps, -1))
    low = np.minimum.reduce([left, plateau, right]) - down
    high = np.maximum.reduce([left, plateau, right]) + up
    active = (up > 0) | (down > 0)
    if low.min() < -20.000001 or high.max() > 20.000001:
        raise ValueError("Overlapping mFRR and aFRR exceed battery power")
    if np.any(active & (low < -1e-6) & (high > 1e-6) & ((np.abs(left - base) > 1e-7)
              | (steps != 0) | (np.abs(right - base) > 1e-7))):
        raise ValueError("Incremental dispatch crossed a committed aFRR power mode")
    # Three five-minute segments. Later verify the minimum and maximum stored energy.
    segments = ((left, plateau), (plateau, plateau), (plateau, right))
    buy = np.stack([positive_ramp(-a, -b) for a, b in segments]) / 12
    sell = np.stack([positive_ramp(a, b) for a, b in segments]) / 12
    changes = buy * ETA - sell / ETA
    ends = np.cumsum(changes, axis=0)
    starts = ends - changes
    # Monotone unless a ramp crosses zero. Both sub-areas give conservative extrema.
    lowest = np.min(starts - sell / ETA, axis=0)
    highest = np.max(starts + buy * ETA, axis=0)
    imported = buy.sum(axis=0) - np.maximum(0., -program)
    exported = sell.sum(axis=0) - np.maximum(0., program)
    if abs((exported - imported).sum() - .25 * steps.sum()) > 1e-7:
        raise ValueError("Ramp integral differs from the scheduled energy")
    return imported, exported, lowest, highest


def recover(initial, target, original, spread=False):
    """Keep A's closing plan and repair the incremental charge late or in equal remaining shares."""
    soc = initial
    meter = []
    reference = target + np.sum(np.where(original < 0, original * ETA, original / ETA))
    for t, scheduled in enumerate(original):
        left = len(original) - t - 1
        minimum = max(0., target - 5 * ETA * left)
        maximum = min(40., target + 5 / ETA * left)
        change = -scheduled * (ETA if scheduled < 0 else 1 / ETA)
        proposed = soc + change
        if spread:
            proposed -= (soc - reference) / (left + 1)
            minimum = max(minimum, soc - 5 / ETA)
            maximum = min(maximum, soc + 5 * ETA)
        reference += change
        end = min(maximum, max(minimum, proposed))
        power = (soc - end) * (ETA if soc >= end else 1 / ETA)
        if abs(power) > 5.000001:
            raise ValueError("Insufficient time to recover charge")
        meter.append(power)
        soc = end
    return np.array(meter)


@dataclass(frozen=True)
class Account:
    start: int
    program: np.ndarray
    reserves_up: np.ndarray
    reserves_down: np.ndarray
    original_import: np.ndarray
    original_export: np.ndarray
    activation: np.ndarray
    price_up: np.ndarray
    price_down: np.ndarray
    initial: float
    target: float
    imbalance: float
    costs: float
    net: float
    fees: float


def account(rows, gate):
    fields = ("scheduled_mwh", "award_up_mw", "award_down_mw", "imported_mwh", "exported_mwh")
    return Account(gate.recovery, *(rows[f].to_numpy() for f in fields),
                   (rows.delivered_up_mwh - rows.delivered_down_mwh).to_numpy(),
                   rows.imbalance_up.to_numpy(), rows.imbalance_down.to_numpy(), rows.opening_mwh.iat[0],
                   rows.closing_mwh.iat[0], rows.cash_Imbalance.sum(), rows["cash_Battery costs"].sum(),
                   rows.net_eur.sum(), rows.final_import_fee_eur.sum())


def settle(a, awards, prices, *, spread=False):
    """Freeze the A account's other trades and calls. Price scheduled energy once and debit delivery."""
    start = a.start
    step = awards @ SIGN
    if ((awards < 0).any() or (awards > TRANCHE_MW).any() or (awards.min(axis=1) > 0).any()
            or not np.array_equal(awards, np.floor(awards))):
        raise ValueError("Unexpected mFRR assignment")
    if step[start-1:].any() or not np.isfinite(prices[awards > 0]).all():
        raise ValueError("Unpriced assignment or mFRR ramp entering recovery")
    buy, sell, low, high = shape(a.program, step, a.reserves_up, a.reserves_down)
    imported = a.original_import + buy
    exported = a.original_export + sell
    energy = a.initial + np.cumsum(ETA * imported - exported / ETA)
    begin = np.r_[a.initial, energy[:-1]]
    plain = (a.reserves_up + a.reserves_down == 0) & (np.arange(len(step)) < start)
    if (np.any(begin[plain] + low[plain] < -1e-6) or np.any(begin[plain] + high[plain] > 40.000001)
            or energy[:start].min() < -1e-6 or energy[:start].max() > 40.000001):
        raise ValueError("Activation exhausts battery energy")
    old = a.original_export[start:] - a.original_import[start:]
    new = recover(energy[start-1], a.target, old, spread)
    imported[start:], exported[start:] = np.maximum(-new, 0.), np.maximum(new, 0.)
    energy = a.initial + np.cumsum(ETA * imported - exported / ETA)
    if (abs(energy[-1] - a.target) > 1e-6 or min(imported.min(), exported.min()) < -1e-6
            or energy.min() < -1e-6 or energy.max() > 40.000001 or (imported + exported).max() > 5.000001):
        raise ValueError("Meter or handoff failed")
    # The change in PTR energy relative to the square PC2 program is an explicit
    # settlement adjustment under the modeled tracking election. Never sell it again.
    ptr = sell - buy - .25 * step
    deviation = exported - imported - a.program - a.activation - .25 * step - ptr
    deviation[np.abs(deviation) < 1e-8] = 0.
    if np.abs(deviation[:start]).sum() > 1e-6 or abs(ptr.sum()) > 1e-7:
        raise ValueError("Unexplained energy before closing")
    imbalance = np.where(deviation > 0, a.price_up, a.price_down) * deviation
    cash = (np.where(awards > 0, prices, 0.) * awards * SIGN * .25).sum(axis=0)
    costs = -a.fees - WEAR * exported.sum()
    delta = cash.sum() + imbalance.sum() - a.imbalance + costs - a.costs
    if not np.isfinite(delta):
        raise ValueError("Invalid cash settlement")
    return dict(mfrr_up_eur=cash[0], mfrr_down_eur=cash[1], mfrr_cash_eur=cash.sum(),
                up_mwh=awards[:, 0].sum() / 4, down_mwh=awards[:, 1].sum() / 4,
                recovery_delta_mwh=np.abs(new - old).sum(), recovery_delta_eur=imbalance.sum() - a.imbalance,
                wear_delta_eur=costs - a.costs, ptr_absolute_mwh=np.abs(ptr).sum(),
                minimum_quarter_mwh=energy.min(), maximum_quarter_mwh=energy.max(), closing_mwh=energy[-1],
                baseline_eur=a.net, gain_eur=delta, net_eur=a.net + delta)


def inputs():
    data = control()
    receipt = json.loads((POSITIONS / "audit.json").read_bytes())
    if (receipt["orders_sha256"] != fingerprint(POSITIONS / "orders.csv")
            or receipt["control_sha256"] != fingerprint(CONTROL / "quarters.csv")):
        raise ValueError("Unverified auction ledger")
    orders = pd.read_csv(POSITIONS / "orders.csv", parse_dates=["delivery_utc"])
    data = data.merge(orders, on=["date", "delivery_utc"], validate="one_to_one")
    observed = checked(MARKET / "quarterly.csv", json.loads((MARKET / "evidence.json").read_bytes())["outputs_sha256"])
    observed["delivery_utc"] = pd.to_datetime(observed.delivery_utc, utc=True)
    paired = observed.loc[observed.date.isin(data.date)].set_index(["delivery_utc", "side"])
    if len(data) != 26976 or len(paired) != 2 * len(data) or not paired.index.is_unique:
        raise ValueError("The scheduled archive does not cover the control")
    for direction in ("up", "down"):
        matched = paired.xs(direction, level="side").loc[data.delivery_utc]
        for field in ("active", "usable", "marginal_eur_mwh", "residual_mw", "local_mwh"):
            data[f"{direction}_{field}"] = matched[field].to_numpy()
    return data


def tape(group):
    def matrix(field):
        return group[[f"up_{field}", f"down_{field}"]].to_numpy()
    usable = matrix("usable")
    prices = matrix("marginal_eur_mwh")
    active = matrix("active")
    missing = (active & ~usable).sum()
    volume = np.floor(4 * np.where(usable, matrix("local_mwh"), 0.) + 1e-8).astype(int)
    depth = np.where(usable, matrix("residual_mw"), 0.).astype(int)
    if (not np.isfinite(prices[usable]).all() or (volume < 0).any() or (depth < 0).any()
            or np.any(usable.all(axis=1) & (prices[:, 0] != prices[:, 1]))):
        raise ValueError("Invalid scheduled volumes or prices")
    return prices, volume, depth, int(missing)
