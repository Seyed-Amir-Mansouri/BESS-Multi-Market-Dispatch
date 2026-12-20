"""Create an untouched calendar or screen externally attested offline evidence."""
import argparse
from datetime import date, datetime, time, timedelta, timezone
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import (MADRID, Market, afrr_capacity_times, afrr_backup_deadline,
                                   continuous_gate)
from experiments import multistage_archive as evidence
from experiments import recovery_forward as criteria

FIELDS = ["date", "state", "reason", "manifest_digest", "decisions_digest", "outcomes_digest"]
LOCKED = ["control", "candidate", "fees", "gates", "fills", "sources", "fallback", "access", "code", "approval"]
DIGEST = re.compile("[0-9a-f]{64}")


def rules():
    spec = json.loads(evidence.PROTOCOL.read_bytes())["prospective"]
    if (spec["dates"] != ["2028-03-01", "2028-05-31"] or spec["reserved_days"] != 92
            or spec["minimum_complete_days"] != 60 or spec["minimum_months"] != 3 or spec["candidate_limit"] != 1):
        raise ValueError("Unexpected prospective reservation")
    return spec


def blank():
    days = pd.date_range(*rules()["dates"], freq="D").strftime("%Y-%m-%d")
    frame = pd.DataFrame("", index=range(len(days)), columns=FIELDS)
    frame["date"] = days
    frame["state"] = "unobserved"
    return frame


def timestamp(raw):
    t = pd.Timestamp(raw)
    if pd.isna(t) or t.tzinfo is None:
        raise ValueError("Missing timezone or timestamp")
    return t.tz_convert("UTC")


def gates(day):
    """Project calendar. Reconfirm this template before any prospective trial."""
    slots = Market.DAY_AHEAD.periods(day)
    keys = {m.value: m.auction_gate(day) for m in Market}
    keys.update(capacity=afrr_capacity_times(day)[0], backup=afrr_backup_deadline(day),
                initial=datetime.combine(day-timedelta(days=1), time(22, 55), MADRID))
    for i, t in enumerate(slots):
        keys[f"continuous-{i}"] = continuous_gate(t)
        keys[f"scheduled-{i}"] = t-timedelta(minutes=27)
        if i >= len(slots)-5:
            keys[f"recovery-{i}"] = t
    return {k: timestamp(v) for k, v in keys.items()}


def load(path, digest):
    if not DIGEST.fullmatch(digest):
        raise ValueError("Invalid evidence fingerprint")
    return json.loads(evidence.verified(path, digest).read_bytes())


def manifest(folder, digest):
    spec = load(folder/"manifest.json", digest)
    first = date.fromisoformat(rules()["dates"][0])
    lock = timestamp(spec["locked_at"])
    if (lock >= timestamp(Market.DAY_AHEAD.auction_gate(first))
            or spec["protocol"] != fingerprint(evidence.PROTOCOL)
            or spec["asset"] != [20, 40, 2] or spec["candidate"] == spec["control"]
            or spec["development_qualified"] is not True or spec["operator_review_only"] is not True):
        raise ValueError("Invalid identity, eligibility or pre-registration time")
    for key in LOCKED:
        evidence.verified(folder/(key+".json"), spec[key])
    return lock


def chronology(day, data, lock, recorded):
    schedule = gates(day)
    if set(data) != {"control", "candidate"}:
        raise ValueError("Missing matched decision logs")
    for entries in data.values():
        if set(entries) != set(schedule):
            raise ValueError("Missing decision or explicit abstention")
        for key, gate in schedule.items():
            entry = entries[key]
            entered = timestamp(entry["decided"])
            if (not lock <= entered < gate or entered > recorded or timestamp(entry["latest_receipt"]) > entered
                    or entry["action"] not in {"hold", "review", "fallback"}
                    or not DIGEST.fullmatch(entry["snapshot"])
                    or not DIGEST.fullmatch(entry["decision"])):
                raise ValueError("Late decision, future input or missing evidence")
            if entry["action"] != "hold" and entry["commitments_verified"] is not True:
                raise ValueError("Unconfirmed open positions or service obligations")


def outcome(data, row, as_of):
    end = pd.Timestamp(date.fromisoformat(row.date)+timedelta(days=1), tz=MADRID)
    if (data["date"] != row.date or data["manifest_digest"] != row.manifest_digest
            or data["decisions_digest"] != row.decisions_digest
            or not end <= timestamp(data["settled_at"]) <= as_of
            or not all(data[k] is True for k in ("matching_inputs", "clock_audit", "real_fills_only",
                                                  "physical_audit", "feasible", "fallback_audit", "no_leakage"))
            or not DIGEST.fullmatch(data["reconciliation"])):
        raise ValueError("Missing matched closure, clock or execution evidence")
    keys = criteria.VALUES+["control_hindsight_low", "control_hindsight_high",
                            "trial_hindsight_low", "trial_hindsight_high"]
    if not all(type(data[k]) in (float, int) and np.isfinite(data[k]) for k in keys):
        raise ValueError("Missing or invalid numerical outcome")
    for name in ("control", "trial"):
        if not data[name+"_eur"]-.02 <= data[name+"_hindsight_low"] <= data[name+"_hindsight_high"]:
            raise ValueError("Recheck physical witnesses and upper bounds")
    if data["common_domain"] is True:
        if any(data["control_hindsight_"+k] != data["trial_hindsight_"+k] for k in ("low", "high")):
            raise ValueError("Use pooled witnesses for identical actions")
        narrowing = data["trial_eur"]-data["control_eur"]
    elif data["common_domain"] is False:
        narrowing = ((data["control_hindsight_low"]-data["control_eur"])
                     -(data["trial_hindsight_high"]-data["trial_eur"]))
    else:
        raise ValueError("Action set comparison missing")
    return dict(date=row.date, narrowing=narrowing, **{k: data[k] for k in criteria.VALUES})


def evaluate(folder, frame, as_of):
    template = blank()
    if (list(frame.columns) != FIELDS or list(frame.date) != list(template.date) or frame.isna().any().any()
            or not frame.state.isin(["unobserved", "complete", "excluded"]).all()):
        raise ValueError("Keep the full 92-date register in order")
    excluded = frame.state.eq("excluded")
    if (frame.loc[excluded, "reason"].str.strip().eq("").any()
            or frame.loc[~excluded, "reason"].str.strip().ne("").any()):
        raise ValueError("Document every exclusion")
    complete = frame[frame.state.eq("complete")]
    open_days = frame.state.eq("unobserved")
    result = dict(status="unvalidated", approved=False, complete=len(complete),
                  excluded=int(excluded.sum()), unobserved=int(open_days.sum()))
    if open_days.all():
        return result
    registered = frame[~open_days]
    if registered.manifest_digest.nunique() != 1:
        raise ValueError("Only one registered comparison is permitted")
    now = timestamp(as_of)
    locked = manifest(folder, registered.manifest_digest.iat[0])
    if locked > now:
        raise ValueError("Manifest dated in the future")
    pairs = []
    for row in registered.itertuples():
        path = folder/row.date
        decision = load(path/"decisions.json", row.decisions_digest)
        if (decision["date"] != row.date or decision["manifest_digest"] != row.manifest_digest
                or decision["state"] != row.state or decision["reason"] != row.reason
                or not locked <= timestamp(decision["recorded_at"]) <= now):
            raise ValueError("Inconsistent decision evidence")
        if row.state == "excluded":
            if (not DIGEST.fullmatch(decision["outage_evidence"]) or row.outcomes_digest
                    or decision["objective_outage"] is not True):
                raise ValueError("Document an external exclusion with no economic selection")
            continue
        recorded = timestamp(decision["recorded_at"])
        chronology(date.fromisoformat(row.date), decision["logs"], locked, recorded)
        data = load(path/"outcomes.json", row.outcomes_digest)
        if recorded >= timestamp(data["settled_at"]):
            raise ValueError("Decision register must predate reconciliation")
        pairs.append(outcome(data, row, now))
    spec = rules()
    if (open_days.any() or len(pairs) < spec["minimum_complete_days"]
            or complete.date.str[:7].nunique() < spec["minimum_months"]):
        return result
    if now < pd.Timestamp(date.fromisoformat(spec["dates"][1])+timedelta(days=1), tz=MADRID):
        raise ValueError("Prospective period still open")
    days = pd.DataFrame(pairs)
    screen = criteria.screens(days)
    if days.narrowing.sum() <= 0.:
        screen["failed"].append("smaller matched hindsight gap not established")
    result.update(screen, gap_improvement_floor_eur=float(days.narrowing.sum()),
                  status="failed screens" if screen["failed"] else "independent review required")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--init", type=Path)
    mode.add_argument("--check", type=Path)
    args = parser.parse_args()
    if args.init:
        blank().to_csv(args.init, index=False, mode="x")
    else:
        index = pd.read_csv(args.check, dtype=str, keep_default_na=False)
        print(json.dumps(evaluate(args.check.parent, index, datetime.now(timezone.utc)), indent=2))
