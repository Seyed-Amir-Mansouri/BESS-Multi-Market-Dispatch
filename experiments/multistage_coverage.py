"""Separate historical outcomes, available confirmation and event evidence."""

import argparse
from datetime import date, timedelta
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_history import report_times
from bess_optimizer.market import Market, afrr_capacity_times
from experiments import multistage_archive as evidence
from experiments import recovery_coord_plan as policy


def before(timestamp, gate):
    stamp = pd.Timestamp(timestamp)
    if pd.isna(stamp):
        return False
    if stamp.tzinfo is None:
        raise ValueError("Missing timezone on public receipt")
    return stamp < gate


def ida1(day, frame, da_known):
    """Treat the volume report as a public proxy, never private confirmation."""
    timeline = pd.DatetimeIndex(Market.IDA1.periods(day))
    actual = pd.DatetimeIndex(pd.to_datetime(frame.delivery_utc, utc=True))
    gate = Market.IDA1.intraday_gate(day)
    if (not actual.equals(timeline) or not frame.duration_minutes.eq(15).all()
            or not frame.status.isin(["cleared", "cancelled"]).all()):
        raise ValueError("Incomplete or unexpected IDA1 grid")
    cleared = frame[frame.status == "cleared"]
    fields = cleared[["price_eur_mwh", "cleared_buy_mw", "cleared_sell_mw"]]
    if not np.isfinite(fields.to_numpy()).all() or (fields.iloc[:, 1:] < 0.).any().any():
        raise ValueError("Invalid IDA1 price or volume")
    issue = report_times(cleared.volume_report_issued_at)
    # A timestamp at the gate has only minute precision. Do not infer a fill
    # confirmation from it or any apparently earlier publication.
    published = issue.max() if len(issue) and issue.gt(gate).all() else pd.NaT
    return dict(ida1_cleared_quarters=len(cleared), da_before_ida1=before(da_known, gate),
                ida1_unusable_clock=bool(len(issue) and pd.isna(published)),
                ida1_report_before_capacity=before(published, afrr_capacity_times(day)[0]))


def session_days(path):
    """Inspect archive membership only. Never infer fills from file coverage."""
    kind, month = path.stem.split("_")
    pattern = re.compile(rf"{kind}_({month}\d{{2}})\.\d+")
    dates = set()
    with ZipFile(path) as archive:
        for member in archive.namelist():
            match = pattern.fullmatch(member)
            if not match:
                raise ValueError("Unexpected event archive member")
            dates.add(date.fromisoformat(match[1]))
    return kind, dates


def paired(day, sessions):
    required = {day-timedelta(days=1), day}
    return all(required <= sessions[kind] for kind in ("orders", "trades"))


def event_sets(root, rules):
    source = root / "runs/continuous_event_replay" / rules["event_study"]
    for key, digest in rules["event_sha256"].items():
        evidence.verified(source/key, digest)
    index = json.loads((source / "event-audit/inputs.json").read_bytes())
    sessions = {"orders": set(), "trades": set()}
    for key, digest in index["archives_sha256"].items():
        path = evidence.verified(evidence.local_path(root, key), digest)
        kind, dates = session_days(path)
        sessions[kind].update(dates)
    overlap = pd.read_csv(source / "verified-price-overlap.csv").set_index("date")
    coverage = pd.read_csv(source / "event-audit/coverage.csv").set_index("date")
    if not coverage.index.is_unique or not coverage.index.equals(overlap.index):
        raise ValueError("Unmatched price and event days")
    valid = (overlap.verified_overlap & overlap.both_trade_sessions
             & overlap.post_ida3_matched_prices.gt(0) & coverage.order_sessions.eq(2)
             & coverage.trade_sessions.eq(2) & coverage.order_timed_pre_gate.gt(0)
             & coverage.trade_timed_pre_gate.gt(0))
    return sessions, set(overlap.index[valid])


def independent_room(tape):
    """Separate power and energy limits on a single 1 MW bid on the signed DA plan.

    An eligible quarter can accommodate this one call with no other awards.
    These opportunities are mutually dependent and cannot be summed as bids.
    """
    plan = tape["signed"]
    endpoints = tape["endpoints"]
    soc = policy.trajectory(plan, endpoints)
    if abs(soc[-1]-endpoints[1]) > policy.TOL or soc.min() < -policy.TOL or soc.max() > 40.+policy.TOL:
        raise ValueError("Invalid signed SOC trajectory")
    margin = policy.free(plan, endpoints, np.zeros((policy.N, 2)))
    energy = np.minimum.accumulate(margin[::-1], axis=0)[::-1] >= policy.STRESS-policy.TOL
    power = policy.power_room(plan)[:policy.STOP] >= 1.-policy.TOL
    result = {"empty_close": endpoints[1] <= policy.TOL}
    for j, name in enumerate(("up", "down")):
        result[name+"_power_slots"] = int(power[:, j].sum())
        result[name+"_one_mw_slots"] = int((energy[:, j] & power[:, j]).sum())
    return result


def audit(root):
    rules, days, receipts = evidence.checked_study(root)
    base, ref = evidence.controls(root, rules, days)
    programs = evidence.control_programs(root, base, days)
    sessions, comparison = event_sets(root, rules)
    omie = pd.read_csv(root / "runs/two_day_results/inputs/omie.csv", low_memory=False)
    auctions = omie[(omie.market == "IDA1") & omie.delivery_date.isin(days)].groupby("delivery_date")
    rows = []
    for label, period in days.items():
        day = date.fromisoformat(label)
        tape = evidence.tape(root, receipts, period, label)
        eligible = before(tape["da_known"], afrr_capacity_times(day)[0])
        if eligible != (tape["status"] != "position unconfirmed"):
            raise ValueError("Capacity clock and receipt disagree")
        paired_archive = paired(day, sessions)
        if label in comparison and not paired_archive:
            raise ValueError("Missing prior or delivery-day archive")
        control = independent_room(dict(signed=programs[label], endpoints=tape["endpoints"]))
        c_room = {"c_"+key: value for key, value in control.items() if key != "empty_close"}
        rows.append(dict(date=label, period=period, capacity_position_confirmed=eligible,
                         ida2_forecast=tape["ida2_enabled"], ida3_forecast=tape["ida3_enabled"],
                         paired_event_archives=paired_archive, september_event_check=label in comparison,
                         **ida1(day, auctions.get_group(label), tape["da_known"]), **independent_room(tape),
                         **c_room))
    dates = pd.DataFrame(rows)
    both = dates.ida1_cleared_quarters.eq(96) & dates.da_before_ida1 & dates.ida1_report_before_capacity
    summary = dict(days=len(days), design=dates.period.eq("design").sum(), rolling=dates.period.eq("rolling").sum(),
                   ida1_cleared=dates.ida1_cleared_quarters.eq(96).sum(),
                   ida1_cancelled=dates.ida1_cleared_quarters.eq(0).sum(),
                   ida1_da_confirmed_cleared=(dates.da_before_ida1 & dates.ida1_cleared_quarters.eq(96)).sum(),
                   ida1_confirmed_chain=both.sum(), paired_and_chain=(dates.paired_event_archives & both).sum(),
                   september_and_chain=(dates.september_event_check & both).sum())
    for key in dates.select_dtypes(include="bool"):
        summary[key] = int(dates[key].sum())
    for direction in ("up", "down"):
        power = dates[direction+"_power_slots"]
        slots = dates[direction+"_one_mw_slots"]
        eligible = dates.loc[dates.capacity_position_confirmed]
        c_slots = eligible["c_"+direction+"_one_mw_slots"]
        summary.update({direction+"_power_only_quarters": power.sum(),
                        direction+"_individually_feasible_quarters": slots.sum(),
                        "c_"+direction+"_confirmed_power_slots": eligible["c_"+direction+"_power_slots"].sum(),
                        "c_"+direction+"_confirmed_feasible_slots": c_slots.sum(),
                        "c_"+direction+"_confirmed_days_without_room": c_slots.eq(0).sum(),
                        direction+"_confirmed_days_without_room":
                            (dates.capacity_position_confirmed & slots.eq(0)).sum()})
    prior = base.loc["coord-original"]
    lower = ref.loc["coord-original"]
    gap = (lower.net_eur - prior.net_eur).sum()
    delta = (lower[evidence.CASH] - prior[evidence.CASH]).sum()
    evidence.close(gap, delta.sum())
    print(json.dumps({k: int(v) for k, v in summary.items()}, indent=2))
    print("Prior coordinated version against its feasible hindsight schedule (EUR)")
    print(delta.round(2).to_string())
    print(f"Net gap {gap:,.2f}. aFRR attribution {(delta.capacity+delta.energy_cash)/gap:.2%}")
    return dates


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path, help="Workspace containing the original runs directory")
    parser.add_argument("--dates", type=Path, help="Optional new, previously unused CSV path")
    args = parser.parse_args()
    frame = audit(args.archive.resolve())
    if args.dates:
        frame.to_csv(args.dates, index=False, mode="x", lineterminator="\n")
