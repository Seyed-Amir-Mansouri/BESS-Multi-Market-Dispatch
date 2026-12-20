"""Read-only review of closing decisions. There is deliberately no order or dispatch interface."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from time import perf_counter

import numpy as np

from bess_optimizer.market import MADRID
from experiments import recovery_dispatch as repair


@dataclass(frozen=True)
class Snapshot:
    asset: str
    delivery: datetime
    position_receipt: datetime
    meter_at: datetime
    meter_receipt: datetime
    final_position: bool
    obligations_clear: bool
    correction_permitted: bool
    window: repair.Window


@dataclass(frozen=True)
class Advice:
    status: str
    reason: str
    mwh: float | None = None


def utc(t):
    if not isinstance(t, datetime) or t.utcoffset() is None or t != t:
        raise ValueError("Check timestamp and UTC offset")
    return t.astimezone(timezone.utc)


def review(snapshot, *, as_of, asset, delivery, max_age, budget, policy=repair.distributed, clock=perf_counter):
    """Assess one confirmed snapshot. An unavailable meter never means an idle plant."""
    start = clock()
    try:
        if not isinstance(snapshot, Snapshot) or not isinstance(snapshot.window, repair.Window):
            return Advice("hold", "Obtain the confirmed position and meter")
        if (not isinstance(max_age, timedelta) or not 0. < max_age.total_seconds() < np.inf
                or not np.isfinite(budget) or budget <= 0.):
            return Advice("hold", "Supply the operator freshness and decision limits")
        gate, now = utc(delivery), utc(as_of)
        if (not isinstance(asset, str) or not asset.strip() or asset != snapshot.asset or
                utc(snapshot.delivery) != gate or gate.minute % 15 or gate.second or gate.microsecond):
            return Advice("hold", "Check the asset and delivery quarter")
        if snapshot.final_position is not True or utc(snapshot.position_receipt) > now:
            return Advice("hold", "Reconcile positions and all pending fills")
        if snapshot.obligations_clear is not True or snapshot.correction_permitted is not True:
            return Advice("hold", "Confirm release from service and authority to correct the schedule")
        if not now-max_age <= utc(snapshot.meter_at) <= utc(snapshot.meter_receipt) <= now:
            return Advice("hold", "Refresh telemetry and check receipt order")
        remaining = (gate-now).total_seconds()
        if remaining <= 0.:
            return Advice("hold", "Delivery has started. Escalate to the operator")
        w = snapshot.window
        if not isinstance(w.schedule, np.ndarray):
            return Advice("hold", "Check the remaining AC energy schedule")
        end = (gate+timedelta(minutes=15*len(w.schedule))).astimezone(MADRID)
        if end.hour or end.minute:
            return Advice("hold", "Supply every remaining quarter up to Madrid midnight")
        fallback = repair.backup(w)
        try:
            proposal = float(policy(repair.Window(w.soc, w.target, w.schedule.copy())))
            if not np.isfinite(proposal) or abs(proposal) > 5.+repair.EPS:
                raise ValueError("Invalid AC energy")
            rest = repair.backup(w.remaining(proposal)) if len(w.schedule) > 1 else []
            repair.verify(w, np.r_[proposal, rest])
            advice = Advice("review", "Verified one-way correction", proposal)
        except (ValueError, RuntimeError, TypeError, ArithmeticError, TimeoutError):
            advice = Advice("fallback", "Planner failed. Review the verified backup", float(fallback[0]))
        elapsed = clock()-start
        if not np.isfinite(elapsed) or elapsed < 0. or elapsed >= remaining:
            return Advice("hold", "Recheck the clock and delivery deadline")
        if now+timedelta(seconds=elapsed)-utc(snapshot.meter_at) > max_age:
            return Advice("hold", "Refresh telemetry before reviewing this decision")
        if elapsed > budget:
            return Advice("fallback", "Decision budget exceeded. Review the verified backup", float(fallback[0]))
        return advice
    except (ValueError, ArithmeticError, TypeError) as error:
        return Advice("hold", f"Check telemetry and charge feasibility. {error}")
