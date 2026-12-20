"""Storage-only reserve hindsight. The sole DA transaction transfers the required handoff."""

from dataclasses import dataclass
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.afrr_energy import EnergyPriceLimits, effective_price_profile, price_offers
from bess_optimizer.dispatch import Battery, TradingCosts
from bess_optimizer.reserve_activation import activation_ledger
from experiments.recovery_single_call import ETA, LATE, change


FEE = .0407
WEAR = 5.
SHIFT = np.array([.25 / ETA, .25 * ETA])
EPS = 1e-7
GUARDS = ("original", "reachable", "firm")
POLICIES = ("matched", "midpoint")


@dataclass(frozen=True)
class Day:
    label: str
    battery: Battery
    first: int
    end: int
    timeline: pd.DatetimeIndex
    da: np.ndarray
    da_price: np.ndarray
    settlement: np.ndarray
    quotes: np.ndarray
    fractions: np.ndarray
    rates: np.ndarray
    repeat: np.ndarray
    book_quote: np.ndarray
    payments: np.ndarray
    public: np.ndarray
    eligible: bool

    @property
    def margins(self):
        target = self.battery.target_soc_mwh
        return np.maximum(0., np.minimum([target, 40.-target], [LATE*5.*ETA, LATE*5./ETA]))

    @property
    def transfer(self):
        return float(self.da @ self.da_price - FEE * np.maximum(0., -self.da).sum()
                     - WEAR * np.maximum(0., self.da).sum())


def handoff(n, initial, target):
    """Shortest constant-direction DA delivery. No round-trip wholesale trading."""
    if n <= LATE or not 0 <= initial <= 40. or not 0 <= target <= 40.:
        raise ValueError("Invalid delivery horizon or endpoints")
    delta = initial - target
    ac = delta * (ETA if delta >= 0 else 1./ETA)
    plan = np.sign(ac) * np.clip(abs(ac) - 5. * np.arange(n), 0., 5.)
    plan[np.abs(plan) < 1e-10] = 0.
    if abs(initial + change(plan).sum() - target) > EPS or np.any(plan[-LATE:]):
        raise ValueError("Insufficient time to hand off inventory")
    return plan


def energy_limits(prices):
    """Static mandatory energy prices from a known DA replacement mark.

    Price a one-MW offer from zero. At an idle baseline and with a flat
    discharge wear rate the result is invariant to the awarded MW.
    """
    marks = np.tile(prices[-LATE:, None], (1, 2))
    limits, _, _ = price_offers(np.zeros(1), np.ones((1, 2)), Battery(), TradingCosts(wear_eur_mwh_discharged=WEAR),
                                marks, EnergyPriceLimits(-1000., 1000.))
    if limits[0, 0] <= limits[0, 1]:
        mid = round(float(limits.mean()), 2)
        limits[0] = [min(1000., mid+.01), max(-1000., mid-.01)]
    return np.round(np.broadcast_to(limits, (len(prices), 2)), 2)


def prepare(rows, books, policy):
    if (policy not in POLICIES or rows.date.nunique() != 1 or rows.status.nunique() != 1
            or rows.opening_mwh.nunique() != 1 or rows.closing_mwh.nunique() != 1):
        raise ValueError("Unrecognized inventory policy or date")
    label = rows.date.iat[0]
    opening, closing = (20., 20.) if policy == "midpoint" else (rows.opening_mwh.iat[0], rows.closing_mwh.iat[0])
    asset = Battery(initial_soc_mwh=opening, terminal_soc_mwh=closing)
    plan = handoff(len(rows), opening, closing)
    first, end = int(np.count_nonzero(plan)), len(rows)-LATE
    da_price = rows.price_eur_mwh.to_numpy()
    quotes = energy_limits(da_price)
    profile, rates, repeat, imbalance = (rows[[f"{name}_up", f"{name}_down"]].to_numpy(dtype=float)
                                        for name in ("profile", "rate", "duty", "imbalance"))
    if (not np.isfinite([profile, rates, repeat, imbalance]).all() or not np.isfinite(da_price).all()
            or np.min(profile) < 0 or np.max(profile.sum(axis=1)) > 1+EPS
            or repeat.min() < 0 or repeat.max() > 1.):
        raise ValueError("Invalid duty or price observation")
    accepted, _ = effective_price_profile((profile, rates), quotes)
    book_quote, cents, public = books
    if (book_quote.shape != (len(rows), 2, 21) or cents.shape != book_quote.shape
            or public.shape != profile.shape or (cents < 0).any() or (book_quote < 0).any()
            or (book_quote[:, :, 0] != 0).any() or np.any((cents > 0) != (book_quote > 0))
            or ((np.diff(book_quote[:, :, 1:], axis=2) > 0)).any()):
        raise ValueError("Invalid capacity price frontier")
    return Day(label, asset, first, end, pd.DatetimeIndex(rows.delivery_utc), plan, da_price, imbalance, quotes,
               accepted, rates, repeat, book_quote / 100., cents / 100., public, rows.status.iat[0] != "position unconfirmed")


def recovery_knots(settlement):
    """Cash vs. stored-energy error. The control restores as late as physically possible."""
    increments = settlement[-LATE:][::-1]
    paid = -5. * np.cumsum(increments[:, 1])
    earned = 5. * np.cumsum(increments[:, 0] - WEAR)
    widths = 5. * np.arange(1, LATE+1)
    return np.r_[-widths[::-1] * ETA, 0., widths / ETA], np.r_[paid[::-1], 0., earned]


def build(day, guard, env, seconds):
    """One divisible block per direction. No reliance on a later offsetting order."""
    if guard not in GUARDS or not day.eligible:
        raise ValueError("Unrecognized guard or no capacity access")
    model = gp.Model(env=env)
    model.Params.OutputFlag = 0
    model.Params.Threads = 1
    model.Params.IntFeasTol = 1e-9
    model.Params.FeasibilityTol = 1e-9
    model.Params.MIPGap = 1e-6
    model.Params.MIPGapAbs = .004
    model.Params.TimeLimit = seconds
    totals = [gp.LinExpr(), gp.LinExpr()]
    worst = model.addVars(2, lb=0., ub=day.margins.tolist(), name="extra")
    cash = gp.LinExpr()
    energy = gp.LinExpr()
    q = {}
    lo, hi = -day.margins[0], day.margins[1]
    observed = [gp.LinExpr(), gp.LinExpr()]
    residual = model.addVars(2, lb=0., ub=day.margins.tolist(), name="actual_extra")
    for t in range(day.first, day.end):
        for j in (0, 1):
            bound = min(day.margins[j], 2. if guard == "original" else 40.)
            max_mw = min(np.count_nonzero(day.book_quote[t, j]), int(np.floor(bound / SHIFT[j] + EPS)))
            mw = model.addVar(ub=int(max_mw), vtype=gp.GRB.INTEGER, name=f"mw{t}_{j}")
            q[t, j] = mw
            if max_mw:
                points = day.payments[t, j, :max_mw+1]
                breaks = np.flatnonzero(np.abs(np.diff(points, 2)) > EPS) + 1
                if len(breaks):
                    xs = np.r_[0, breaks, max_mw]
                    value = model.addVar(ub=float(points.max()))
                    model.addGenConstrPWL(mw, value, xs.tolist(), points[xs].tolist())
                    cash += value
                else:
                    cash += points[1] * mw
            fraction = 1. if guard == "firm" else day.repeat[t, j]
            totals[j] += (fraction * SHIFT[j]) * mw
            if guard != "firm":
                model.addConstr(worst[j] >= (1.-fraction)*SHIFT[j]*mw)
                model.addConstr(residual[j] >= (1.-day.fractions[t, j])*SHIFT[j]*mw)
            observed[j] += (day.fractions[t, j] * SHIFT[j]) * mw
            income = day.rates[t, j] - WEAR if j == 0 else -day.rates[t, j]
            energy += .25 * day.fractions[t, j] * income * mw
        model.addConstr(q[t, 0] + q[t, 1] <= 20)
    for j in (0, 1):
        model.addConstr(totals[j] + worst[j] <= day.margins[j])
        # Retrospective delivery check without counting any offsetting calls.
        model.addConstr(observed[j] + residual[j] <= day.margins[j])
        if guard == "original":
            model.addConstr(totals[j] <= 2.)
    inventory = model.addVar(lb=lo, ub=hi)
    model.addConstr(inventory == observed[1] - observed[0])
    model.setObjective(cash, gp.GRB.MAXIMIZE)
    return model, q, cash, energy, inventory


def revenue(day, awards):
    rows = np.arange(len(awards))[:, None]
    return day.payments[rows, np.arange(2), awards]


def validate(day, guard, awards):
    """Independent constraints on nominal, every isolated full call and cumulative stress."""
    if (guard not in GUARDS or awards.shape != day.fractions.shape or not np.issubdtype(awards.dtype, np.integer)
            or (awards < 0).any() or (awards.sum(axis=1) > 20).any()
            or awards[:day.first].any() or awards[day.end:].any()
            or (not day.eligible and awards.any()) or np.any((awards > 0) & (revenue(day, awards) <= 0.))):
        raise ValueError("Invalid offer size, price or eligibility")
    shifts = awards * SHIFT
    repeated = shifts * day.repeat
    exposure = repeated.sum(axis=0) + (shifts - repeated).max(axis=0)
    if (np.any(exposure > day.margins + EPS)
            or (guard == "original" and max(shifts.max(), repeated.sum(axis=0).max()) > 2. + EPS)
            or (guard == "firm" and np.any(shifts.sum(axis=0) > day.margins + EPS))):
        raise ValueError("Reserve delivery stress failed")
    actual = day.fractions * shifts
    if np.any(actual.sum(axis=0) + (shifts - actual).max(axis=0) > day.margins + EPS):
        raise ValueError("Insufficient recovery after realized calls and one full call")
    balance = day.battery.target_soc_mwh + np.cumsum(actual[:, 1] - actual[:, 0])
    before = np.r_[day.battery.target_soc_mwh, balance[:-1]]
    if np.min(before - shifts[:, 0]) < -EPS or np.max(before + shifts[:, 1]) > 40. + EPS:
        raise ValueError("A full call after earlier activation exhausts inventory")
    return exposure


def settle(day, guard, awards):
    exposure = validate(day, guard, awards)
    data = pd.DataFrame(dict(scheduled_mwh=day.da, delivery_utc=day.timeline, imbalance_up=day.settlement[:, 0],
                             imbalance_down=day.settlement[:, 1]))
    costs = TradingCosts(wear_eur_mwh_discharged=WEAR)
    metrics = None
    for order in (False, True):
        status, meter = activation_ledger(data, awards, (day.fractions, day.rates), day.battery, costs, day.end,
                                          export_first=order)
        if not status["fully_delivered"]:
            raise ValueError("Observed activation or handoff failed")
        if metrics is not None and not np.allclose(meter.soc_mwh, metrics.soc_mwh, rtol=0., atol=EPS):
            raise ValueError("Activation order changed delivered energy")
        metrics = meter
    payments = revenue(day, awards)
    activation = awards * day.fractions * .25
    cash = activation * day.rates * np.array([1., -1.])
    if not np.allclose(cash.sum(axis=1), meter.activation_eur, rtol=0., atol=EPS):
        raise ValueError("Activation cash differs from meter")
    repair = meter.deviation_mwh.iloc[day.end:].to_numpy()
    imbalance = float(meter.imbalance_eur.sum())
    wear = -float(meter.wear_eur.iloc[day.first:].sum())
    net = float(payments.sum() + cash.sum() + imbalance + wear)
    incremental = (activation.sum() + abs(repair).sum()) * 10.
    all_full = (awards * SHIFT).sum(axis=0)
    return dict(capacity_eur=float(payments.sum()), energy_eur=float(cash.sum()), imbalance_eur=imbalance, wear_eur=wear,
                up_capacity_eur=float(payments[:, 0].sum()), down_capacity_eur=float(payments[:, 1].sum()),
                up_energy_eur=float(cash[:, 0].sum()), down_energy_eur=float(cash[:, 1].sum()),
                net_eur=net, transfer_eur=float(day.transfer), including_transfer_eur=net+float(day.transfer),
                stressed_eur=net-float(incremental), activated_mwh=float(activation.sum()),
                up_mwh=float(activation[:, 0].sum()), down_mwh=float(activation[:, 1].sum()),
                recovery_mwh=float(abs(repair).sum()), recovery_import_mwh=float(np.maximum(-repair, 0.).sum()),
                recovery_export_mwh=float(np.maximum(repair, 0.).sum()), up_mw_quarters=int(awards[:, 0].sum()),
                down_mw_quarters=int(awards[:, 1].sum()), firm=bool((all_full <= day.margins + EPS).all()),
                up_stress_mwh=float(exposure[0]), down_stress_mwh=float(exposure[1]),
                missed_mwh=float(status["missed_mwh"]), terminal_error_mwh=abs(float(status["terminal_error_mwh"])))



def screens(day):
    """Fixed procurement, idle intervals and 20 MW aggregate. No energy constraints."""
    active = slice(day.first, day.end) if day.eligible else slice(0, 0)
    paid = day.payments[active]
    best = paid[:, 0] + np.maximum.accumulate(paid[:, 1], axis=1)[:, ::-1]
    return dict(published_eur=float(20 * np.maximum(day.public[active].max(axis=1), 0.).sum()),
                displaced_eur=float(best.max(axis=1).sum()), service_quarters=len(paid))


def solve(day, guard, env, seconds=1.):
    """Return both incumbents, independently replayed ledgers and solver bounds."""
    started = perf_counter()
    empty = np.zeros_like(day.fractions, dtype=int)
    if seconds <= 0 or not np.isfinite(seconds):
        raise ValueError("Invalid optimizer time budget")
    if not day.eligible:
        metrics = settle(day, guard, empty)
        return {key: (empty, dict(metrics, upper_eur=0., seconds=perf_counter()-started, status="no access"))
                for key in ("gross", "net")}
    model, q, cash, energy, inventory = build(day, guard, env, seconds)
    try:
        results = {}
        for objective, field in (("gross", "capacity_eur"), ("net", "net_eur")):
            if objective == "net":
                started = perf_counter()
                knots, curve = recovery_knots(day.settlement)
                adjust = model.addVar(lb=float(curve.min()), ub=float(curve.max()))
                model.addGenConstrPWL(inventory, adjust, knots.tolist(), curve.tolist())
                model.setObjective(cash + energy + adjust, gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status not in (gp.GRB.OPTIMAL, gp.GRB.TIME_LIMIT):
                raise ValueError(f"{day.label} solver status {model.Status}")
            awards = empty.copy()
            if model.SolCount:
                for key, var in q.items():
                    awards[key] = round(var.X)
            metrics = settle(day, guard, awards)
            if model.SolCount and abs(metrics[field] - model.ObjVal) > .002:
                raise ValueError(f"{day.label} {objective} objective failed reconciliation "
                                 f"{model.ObjVal} vs {metrics[field]}")
            if objective == "net":
                if results["gross"][1][field] > metrics[field]:
                    awards, metrics = results["gross"]
                if metrics[field] < 0:
                    awards, metrics = empty, settle(day, guard, empty)
            bound = model.ObjBound
            if (not np.isfinite(bound) or bound > 1e12 or bound < metrics[field] - .002):
                raise ValueError("Invalid optimization bound")
            results[objective] = (awards, dict(metrics, upper_eur=float(max(bound, metrics[field])),
                                               seconds=perf_counter()-started,
                                               status="optimal" if model.Status == gp.GRB.OPTIMAL else "time limit"))
        return results
    finally:
        model.dispose()
