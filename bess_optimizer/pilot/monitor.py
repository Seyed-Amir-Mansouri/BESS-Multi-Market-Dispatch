"""Verify one delivery day's shadow evidence and check selected current decisions."""

import json
from hashlib import sha256

import pandas as pd

from .balancing import balancing_status
from .capacity import capacity_status
from .continuous import continuous_status, session
from .intraday import intraday_status
from .order_handoff import CURSOR, ORDER_FILE, POSITION_AS_OF, POSITION_FILE, REVISION, SCOPE, snapshot_from
from .schedule import plan_status, utc_timestamp


READERS = {"day-ahead": plan_status, "ida1": intraday_status, "ida2": intraday_status, "ida3": intraday_status,
           "capacity": capacity_status, "balancing-backup": balancing_status,
           "balancing-rolling": balancing_status, "continuous": continuous_status}
POSITIONS = "continuous-positions"
ARTIFACTS = (*READERS, POSITIONS)
DECISION_LABELS = {"ida1": ("market", "IDA1"), "ida2": ("market", "IDA2"), "ida3": ("market", "IDA3"),
                   "balancing-backup": ("mode", "backup"), "balancing-rolling": ("mode", "rolling")}
REVIEWABLE = "ready_for_shadow_review"
INVALID = (OSError, KeyError, TypeError, ValueError, RuntimeError, IndexError, AttributeError, OverflowError)


def load_report(path):
    payload = path.read_bytes()
    report = json.loads(payload)
    if not isinstance(report, dict):
        raise ValueError("Expected a JSON evidence object")
    return report, sha256(payload).hexdigest()


def position_evidence(directory, delivery_day, now):
    report, digest = load_report(directory / "evidence.json")
    positions_sha = sha256((directory / POSITION_FILE).read_bytes()).hexdigest()
    orders = (directory / ORDER_FILE).read_bytes()
    order = snapshot_from(orders)
    as_of = utc_timestamp(report[POSITION_AS_OF])
    if (report.get("kind") != "continuous_position_reconciliation" or report.get("schema_version") != 1
            or report["delivery_date"] != delivery_day or order.day.isoformat() != delivery_day
            or (report[SCOPE], report[REVISION], report[CURSOR]) != (order.scope, order.revision, order.sequence)
            or not utc_timestamp(report["previous_received_utc"]) < order.received == utc_timestamp(report["received_utc"]) <= as_of <= now
            or report["output_sha256"] != {ORDER_FILE: sha256(orders).hexdigest(), POSITION_FILE: positions_sha}
            or report["input_sha256"]["current_orders"] != report["output_sha256"][ORDER_FILE]):
        raise ValueError("The reconciled positions and venue snapshot do not match the saved evidence for this review")
    timeline, _, _, _ = session(order.day, as_of)
    unresolved = [key for key, entry in order.orders.items() if entry.remaining_mw and entry.delivery not in timeline]
    if report["remaining_quarters"] != len(timeline) or report["unresolved_orders_outside_remaining_quarters"] != unresolved:
        raise ValueError("Unresolved venue orders do not reconcile to the remaining delivery schedule")
    return {"status": "verified_evidence", "sha256": digest, "positions_sha256": positions_sha, CURSOR: order.sequence,
            "as_of_utc": as_of.isoformat(), "received_utc": order.received.isoformat(), "position_scope": order.scope,
            "unresolved_orders_outside_remaining_quarters": unresolved}


def decision_evidence(stage, path, now, plan, plan_digest, capacity):
    report, digest = load_report(path)
    if stage in DECISION_LABELS:
        field, value = DECISION_LABELS[stage]
        if report.get(field) != value:
            raise ValueError(f"Expected {value} evidence")
    health = READERS[stage](report, now)
    snapshot = utc_timestamp(report["as_of_utc"])
    if snapshot > now:
        raise ValueError("This decision snapshot is later than the review")
    links = report["input_sha256"]
    if (report["delivery_date"] != plan["delivery_date"] or links["plan"] != plan_digest
            or links["asset_config"] != plan["asset_sha256"] or snapshot < utc_timestamp(plan["as_of_utc"])):
        raise ValueError("Decision evidence does not belong to this day-ahead plan and asset")
    if stage.startswith("balancing-"):
        if (capacity.get("sha256") != links["capacity"] or "as_of_utc" not in capacity
                or utc_timestamp(capacity["as_of_utc"]) >= snapshot):
            raise ValueError("Supply the earlier capacity preview used to produce these balancing quotes")
    if type(report["historical_snapshot"]) is not bool:
        raise ValueError("Expected a boolean snapshot provenance marker")
    evidence = {**health, "as_of_utc": snapshot.isoformat(), "sha256": digest, "historical_snapshot": report["historical_snapshot"]}
    if stage == "continuous":
        evidence["positions_sha256"] = links["positions"]
    return evidence


def monitor_delivery(args):
    historical = args.as_of is not None
    wall_clock = pd.Timestamp.now(tz="UTC")
    now = utc_timestamp(args.as_of) if historical else wall_clock
    if now > wall_clock:
        raise ValueError("The delivery monitor requires a current or historical review time")
    active = set(args.active)
    required = {*args.require, *active, "day-ahead"}
    stages = {}
    invalid, alerts = [], []
    delivery_day = None
    plan = plan_digest = None
    for stage in ARTIFACTS:
        path = args.plan if stage == "day-ahead" else getattr(args, stage.replace("-", "_"))
        row = stages[stage] = {"required": stage in required, "active": stage in active}
        if path is None:
            row["status"] = "missing" if stage in required else "not_supplied"
            if stage in required:
                alerts.append(stage)
            continue
        row["path"] = str(path)
        try:
            if stage == "day-ahead":
                plan, plan_digest = load_report(path)
                health = plan_status(plan, now)
                if health["status"] == "future_snapshot":
                    raise ValueError("This day-ahead plan is later than the review")
                origin = plan.get("historical_snapshot")
                if origin is not None and type(origin) is not bool:
                    raise ValueError("Expected a boolean snapshot provenance marker")
                delivery_day = plan["delivery_date"]
                row.update(health, sha256=plan_digest, as_of_utc=plan["as_of_utc"], historical_snapshot=origin)
            elif delivery_day is None:
                raise ValueError("Verify the day-ahead plan before linking later evidence")
            elif stage == POSITIONS:
                row.update(position_evidence(path, delivery_day, now))
            else:
                row.update(decision_evidence(stage, path, now, plan, plan_digest, stages.get("capacity", {})))
        except INVALID as error:
            row.update(status="invalid_evidence", reason=str(error))
            invalid.append(stage)
            continue
        if row.get("delivery_blocker") or row.get("quote_exceptions") or row.get("unresolved_orders_outside_remaining_quarters"):
            alerts.append(stage)
        elif stage in active:
            if stage == "day-ahead" and row["status"] == REVIEWABLE and not historical and row["historical_snapshot"] is not False:
                row["status"] = "historical_snapshot" if row["historical_snapshot"] else "snapshot_origin_unrecorded"
            allowed = {REVIEWABLE, "historical_snapshot"} if historical else {REVIEWABLE}
            if row["status"] not in allowed:
                alerts.append(stage)

    continuous, positions = stages["continuous"], stages[POSITIONS]
    if "positions_sha256" in continuous:
        state = positions["status"]
        if state == "missing":
            continuous.update(status="positions_unavailable", reason="Supply the required reconciled positions")
        elif (state == "invalid_evidence" or (state == "verified_evidence"
              and (continuous["positions_sha256"] != positions["positions_sha256"]
                   or utc_timestamp(positions["as_of_utc"]) > utc_timestamp(continuous["as_of_utc"])))):
            continuous.update(status="invalid_evidence", reason="Preview is not linked to the supplied verified positions")
            invalid.append("continuous")
    code = 1 if invalid else 2 if alerts else 0
    result = {"schema_version": 1, "kind": "owner_delivery_monitor", "delivery_date": delivery_day,
              "checked_utc": now.isoformat(), "historical_review": historical,
              "status": {0: "checks_passed", 1: "invalid_evidence", 2: "action_required"}[code],
              "invalid_stages": invalid, "alert_stages": alerts, "stages": stages}
    return result, code
