"""First-stage storage reduction offers and a separate historical Phase 2 execution model."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from experiments.balancing_archive_audit import SIGN
from experiments.phase2_entry import limits
from experiments.phase2_evidence import prorate


ETA = .95
EPS = 1e-8
MWH_TICK = .025  # assumed tenth of a MW for the first block
PRICING = ("defensive", "spread", "replacement")
FILL = ("verified", "ordinary", "prorata", "half")


@dataclass(frozen=True)
class Ladder:
    side: str
    committed: float
    first: float
    price: float
    defensive: float


def inventory(program, opening):
    return opening - np.cumsum(np.maximum(program, 0.) / ETA + np.minimum(program, 0.) * ETA)


def allocate(program, opening, closing, prices, *, budget=2., tranche=1.25):
    """Protect every combination of independently divisible first blocks.

    A sale buyback leaves more stored energy. A cancelled purchase leaves less.
    For each direction assign the limited risk budget in price priority, using
    the tightest remaining inventory constraint over the rest of the day.
    """
    if (program.ndim != 1 or len(program) < 9 or program.shape != prices.shape
            or not np.isfinite([*program, *prices, opening, closing, budget, tranche]).all()
            or np.abs(program).max() > 5. + EPS or not 0 <= budget <= 2.
            or not 0 <= tranche <= 1.25 or not 0 <= opening <= 40. or not 0 <= closing <= 40.):
        raise ValueError("Invalid 20 MW / 40 MWh reduction inputs")
    baseline = inventory(program, opening)
    if baseline.min() < -1e-6 or baseline.max() > 40. + 1e-6 or abs(baseline[-1] - closing) > 1e-6:
        raise ValueError("Expected feasible wholesale positions and matched closing charge")
    size = np.zeros(len(program))
    for sign in (-1, 1):
        # Protect the five- and eight-quarter recovery windows, whether
        # reserve is subsequently awarded or not.
        headroom = baseline.copy() if sign == 1 else 40. - baseline
        cost = ETA if sign == 1 else 1. / ETA
        for quarters in (5, 8):
            idx = len(program) - quarters - 1
            if sign == 1:
                margin = baseline[idx] - closing + 5. * quarters * ETA
            else:
                margin = closing + 5. * quarters / ETA - baseline[idx]
            headroom[idx] = min(headroom[idx], margin)
        headroom[-1] = min(headroom[-1], budget)
        # Prefer buying back low-priced sales and cancelling expensive purchases.
        # The competing book and future intraday and reserve results are unknown.
        for t in np.argsort(-sign * prices, kind="stable"):
            if t >= len(program) - 8 or -sign * program[t] < MWH_TICK - EPS:
                continue
            available = min(tranche, -sign * program[t], headroom[t:].min() / cost)
            size[t] = max(0., np.floor((available + EPS) / MWH_TICK) * MWH_TICK)
            headroom[t:] -= size[t] * cost
    return size


def offer(program, opening, closing, prices, method, *, budget=2., tranche=1.25):
    """Use only the confirmed DA program and prices at the initial schedule deadline."""
    if method not in PRICING:
        raise ValueError("Unknown Phase 2 pricing")
    sizes = allocate(program, opening, closing, prices, budget=budget, tranche=tranche)
    floor, ceiling = limits(prices.min() < 1.)
    anchor = prices[-4:].mean()
    bids = []
    for pos, px, qty in zip(program, prices, sizes, strict=True):
        if abs(pos) <= EPS:
            bids.append(None)
            continue
        side = "up" if pos < 0 else "down"
        defensive = ceiling if pos < 0 else floor
        limit = px + 15. * SIGN[side]
        if method == "replacement":
            # Replacing a cancelled purchase at close costs approximately one
            # imported MWh per MWh. Re-exporting the avoided sale replaces its
            # wear. Require a further cushion for recovery and lost flexibility.
            limit = max(limit, anchor + 30.) if pos < 0 else min(limit, anchor - 30.)
        limit = round(min(ceiling, max(floor, limit)), 2)
        if method == "defensive" or limit == defensive:
            qty = 0.
        bids.append(Ladder(side, abs(pos), min(qty, abs(pos)), limit if qty else defensive, defensive))
    return bids


@dataclass(frozen=True)
class Outcome:
    side: str
    verified: tuple
    ordinary: tuple
    ties: tuple


def outcomes(group):
    """Load ex-post evidence separately from order construction."""
    if not group.phase2_status.eq("checked").all():
        raise ValueError("Cannot settle unchecked Phase 2 days")
    return [Outcome(row.side, *(tuple(json.loads(getattr(row, key))) for key in ("curve", "ordinary_curve", "ties")))
            for row in group.itertuples(index=False)]


def execute(bid, market, model):
    """Estimate displaced MWh once per ladder, at the entrant's own block prices."""
    if model not in FILL:
        raise ValueError("Unknown Phase 2 execution model")
    if bid is None or market.side != bid.side:
        return 0., 0., 0.
    sign = SIGN[bid.side]
    if (not 0 <= bid.first <= bid.committed <= 5. + EPS
            or sign * (bid.defensive - bid.price) < -EPS
            or not np.isfinite([bid.price, bid.defensive]).all()):
        raise ValueError("Invalid Phase 2 ladder")
    book = market.verified if model == "verified" else market.ordinary
    fraction = .5 if model == "half" else 1.
    filled = []
    for quantity, price in ((bid.first, bid.price), (bid.committed - bid.first, bid.defensive)):
        if quantity <= EPS:
            filled.append(0.)
            continue
        better = sum(q for px, q in book if sign * (px - price) > EPS)
        residual = max(0., better - sum(filled))
        qty = min(quantity, residual)
        if model == "prorata" and qty + EPS < quantity:
            # Earlier blocks first consume worse-priced awards, then any
            # available at this tie. Never re-use the displaced volume.
            used = max(0., sum(filled) - better)
            ties = [(p, max(0., min(q, offered) - used), offered) for p, q, offered in market.ties]
            qty = prorate(quantity, qty, price, ties)
        filled.append(qty)
    first, rest = filled
    if rest > EPS and first < bid.first - EPS:
        raise ValueError("Second block assigned before better first block")
    # The half-fill stress reduces the entire assignment in order of price priority.
    total = fraction * (first + rest)
    first = min(first, total)
    return sign * total, sign * (first * bid.price + (total - first) * bid.defensive), total - first


def clearing(rows, orders, market, model):
    fills = np.asarray([execute(b, m, model) for b, m in zip(orders, market, strict=True)])
    program = rows.da_mwh.to_numpy()
    signed = fills[:, 0]
    if np.any(np.abs(signed) > np.abs(program) + EPS) or np.any(signed * program > EPS):
        raise ValueError("Award exceeded a day-ahead reduction")
    return pd.DataFrame(dict(phase2_mwh=signed, phase2_cash=fills[:, 1], defensive_mwh=fills[:, 2],
                             first_block=[b.first if b else 0. for b in orders],
                             first_price=[b.price if b else np.nan for b in orders],
                             residual_block=[b.committed - b.first if b else 0. for b in orders],
                             defensive_price=[b.defensive if b else np.nan for b in orders]))
