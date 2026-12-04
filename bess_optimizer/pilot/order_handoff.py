"""Reconcile continuous-intraday position changes from two complete order snapshots."""

import json
from dataclasses import dataclass
from datetime import date
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from bess_optimizer.market import Market

from .continuous import WORKING, session
from .intraday import EPSILON, POSITION_FIELDS, QUARTER_HOURS, position_snapshot
from .schedule import utc_timestamp


OPEN = frozenset({"submission_pending", "working", "cancel_pending"})
CLOSED = frozenset({"filled", "cancelled", "expired", "rejected"})
SIDES = {"buy": -1, "sell": 1}
SCOPE = "position_scope"
REVISION = "position_revision"
POSITION_AS_OF = "position_as_of_utc"
CURSOR = "venue_sequence"
POSITION_FILE = "positions.csv"
ORDER_FILE = "order-state.json"


@dataclass(frozen=True)
class Order:
    delivery: pd.Timestamp
    side: str
    filled_mw: float
    remaining_mw: float
    status: str


@dataclass(frozen=True)
class Snapshot:
    day: date
    scope: str
    revision: str
    sequence: int
    received: pd.Timestamp
    reopened: pd.Timestamp
    orders: dict[str, Order]


def snapshot_from(payload):
    source = json.loads(payload)
    if source.get("schema_version") != 1 or source.get("kind") != "continuous_order_state":
        raise ValueError("Use a supported continuous order-state snapshot")
    day = date.fromisoformat(source["delivery_date"])
    scope, revision, sequence = source[SCOPE], source[REVISION], source[CURSOR]
    if any(not isinstance(value, str) or not value.strip() for value in (scope, revision)) or type(sequence) is not int or sequence < 0:
        raise ValueError("An order-state snapshot needs a position scope, revision and nonnegative integer venue sequence")
    received, reopened = (utc_timestamp(source[key]) for key in ("received_utc", "reopened_utc"))
    if reopened > received:
        raise ValueError("The order-state receipt precedes the confirmed reopening")
    orders = {}
    timeline = set(Market.DAY_AHEAD.periods(day))
    for row in source["orders"]:
        identifier, side, status = (row[key] for key in ("order_id", "side", "status"))
        delivery = utc_timestamp(row["delivery_utc"])
        filled, remaining = (float(row[key]) for key in ("filled_mw", "remaining_mw"))
        if not isinstance(identifier, str) or not identifier.strip() or identifier in orders:
            raise ValueError("Use one row per nonempty venue order ID")
        if (delivery not in timeline or side not in SIDES or not isfinite(filled) or not isfinite(remaining)
                or min(filled, remaining) < 0. or status not in OPEN | CLOSED):
            raise ValueError(f"{identifier}: invalid product, order size, side or state")
        if ((status in OPEN and remaining <= 0.) or (status in CLOSED and remaining != 0.)
                or (status in {"rejected", "submission_pending"} and filled != 0.)
                or (status == "filled" and filled <= 0.)):
            raise ValueError(f"{identifier}: filled and working quantities disagree with the order state")
        orders[identifier] = Order(delivery, side, filled, remaining, status)
    return Snapshot(day, scope, revision, sequence, received, reopened, orders)


def working_quantities(orders, timeline):
    data = pd.DataFrame(0., index=timeline, columns=WORKING)
    for order in orders.values():
        if order.remaining_mw and order.delivery in timeline:
            column = "pending_buy_mw" if order.side == "buy" else "pending_sell_mw"
            data.at[order.delivery, column] += order.remaining_mw
    return data


def fill_deltas(previous, current):
    if previous.keys() - current.keys():
        raise ValueError("The latest order state lost previously observed order IDs; include terminal orders")
    fills = []
    for identifier, order in current.items():
        prior = previous.get(identifier)
        if prior is not None and ((prior.delivery, prior.side) != (order.delivery, order.side)
                                  or (prior.status in CLOSED and prior.status != order.status)
                                  or order.filled_mw < prior.filled_mw):
            raise ValueError(f"{identifier}: changed order identity, reopened terminal state, or regressed fill quantity")
        delta = order.filled_mw - (prior.filled_mw if prior else 0.)
        if delta:
            fills.append({"order_id": identifier, "delivery_utc": order.delivery.isoformat(), "side": order.side,
                          "delta_fill_mw": delta, "net_delta_mwh": SIDES[order.side] * delta * QUARTER_HOURS})
    return fills


def reconciled_positions(baseline, preceding, current, now, max_age):
    previous, latest = snapshot_from(preceding), snapshot_from(current)
    if (previous.day, previous.scope, previous.revision, previous.reopened) != (
            latest.day, latest.scope, latest.revision, latest.reopened):
        raise ValueError("Start a fresh position baseline after a position revision, scope, delivery day or reopening change")
    if not previous.received < latest.received <= now or latest.sequence < previous.sequence:
        raise ValueError("Require increasing observation times, a nondecreasing venue sequence, and a current receipt")
    if latest.sequence == previous.sequence and latest.orders != previous.orders:
        raise ValueError("Different order states share the same venue sequence")
    if not isfinite(max_age) or max_age <= 0. or now - previous.received >= pd.Timedelta(seconds=max_age):
        raise ValueError("The reconciled-position baseline is outside its freshness limit")
    timeline, last_gate, _, earliest = session(latest.day, now)
    if previous.received < max(earliest, latest.reopened) or latest.reopened < last_gate:
        raise ValueError("Rebase confirmed positions after the latest auction reopening or reserve boundary")

    identity = pd.read_csv(BytesIO(baseline), usecols=[SCOPE, REVISION, POSITION_AS_OF], dtype=str)
    position_times = identity[POSITION_AS_OF].map(utc_timestamp).unique()
    if len(position_times) != 1 or not previous.received <= position_times[0] <= now:
        raise ValueError("Use one baseline position as-of time after its receipt and at or before this review")
    old_timeline, _, _, _ = session(previous.day, position_times[0])
    fields = [*POSITION_FIELDS, *WORKING, CURSOR]
    rows = position_snapshot(baseline, old_timeline, latest.received, previous.received, fields=fields)
    if not (rows["received_utc"].eq(previous.received).all() and rows[CURSOR].eq(previous.sequence).all()
            and identity[SCOPE].eq(previous.scope).all() and identity[REVISION].eq(previous.revision).all()):
        raise ValueError("The position baseline does not belong to the previous order snapshot")
    previous_working = working_quantities(previous.orders, old_timeline)
    if (rows[WORKING].lt(0.).any().any()
            or not np.allclose(rows[WORKING], previous_working, atol=EPSILON, rtol=0.)):
        raise ValueError("Baseline working MW differs from the previous confirmed order state")

    fills = fill_deltas(previous.orders, latest.orders)
    working = working_quantities(latest.orders, timeline)
    updated = rows.loc[timeline].copy()
    for fill in fills:
        delivery = pd.Timestamp(fill["delivery_utc"])
        if delivery in timeline:
            updated.at[delivery, "committed_mwh"] += fill["net_delta_mwh"]
    updated[WORKING] = working
    updated["received_utc"] = latest.received
    updated[CURSOR] = latest.sequence
    updated[SCOPE] = latest.scope
    updated[REVISION] = latest.revision
    updated[POSITION_AS_OF] = now
    if not np.isfinite(updated[["committed_mwh", *WORKING]]).all().all():
        raise ValueError("Reconciled positions must remain finite")
    unresolved = [key for key, order in latest.orders.items() if order.remaining_mw and order.delivery not in timeline]
    report = {"kind": "continuous_position_reconciliation", "schema_version": 1, "delivery_date": latest.day.isoformat(),
              SCOPE: latest.scope, REVISION: latest.revision, "previous_venue_sequence": previous.sequence, CURSOR: latest.sequence,
              "previous_received_utc": previous.received.isoformat(), "received_utc": latest.received.isoformat(),
              POSITION_AS_OF: now.isoformat(),
              "remaining_quarters": len(updated), "open_orders": sum(order.remaining_mw > 0. for order in latest.orders.values()),
              "pending_cancel_orders": sum(order.status == "cancel_pending" for order in latest.orders.values()),
              "fill_deltas": fills, "unresolved_orders_outside_remaining_quarters": unresolved}
    return updated.rename_axis("delivery_utc").reset_index(), report


def reconcile_for_review(args):
    if args.output.exists():
        raise ValueError("Choose a fresh position reconciliation directory")
    now = pd.Timestamp.now(tz="UTC")
    if args.as_of:
        snapshot = utc_timestamp(args.as_of)
        if snapshot > now:
            raise ValueError("Use a current or historical reconciliation snapshot")
        now = snapshot
    sources = {"positions": args.positions.read_bytes(), "previous_orders": args.previous_orders.read_bytes(),
               "current_orders": args.current_orders.read_bytes()}
    positions, report = reconciled_positions(sources["positions"], sources["previous_orders"], sources["current_orders"],
                                             now, args.max_position_age_seconds)
    files = {POSITION_FILE: positions.to_csv(index=False, lineterminator="\n").encode(),
             ORDER_FILE: sources["current_orders"]}
    report["input_sha256"] = {name: sha256(value).hexdigest() for name, value in sources.items()}
    report["output_sha256"] = {name: sha256(value).hexdigest() for name, value in files.items()}
    files["evidence.json"] = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as work:
        staged = Path(work) / "positions"
        staged.mkdir()
        for name, value in files.items():
            (staged / name).write_bytes(value)
        staged.rename(args.output)
    return report
