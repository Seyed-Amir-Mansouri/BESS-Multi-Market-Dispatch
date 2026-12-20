"""Date Phase 2 submissions and measure the replacement value of single reduction blocks.

The reported spreads use the cleared DA price as a valuation mark. They are
neither realized replacement trades nor incremental battery profits.
"""

import argparse
from datetime import date
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import afrr_capacity_times, MADRID
from experiments.balancing_archive_audit import local_day, SIGN
from experiments.mfrr_positions import CONTROL, checked, control
from experiments.phase2_clocks import load_day
from experiments.phase2_evidence import estimate, STUDY


BOOK = STUDY / "phase2-v3"
OUTPUT = STUDY / "phase2-entry-v3"
SCREENS = ("program", "all_ordinary", "prorata")
LAGS = (1, 5, 10, 15, 30)
EPS = 1e-8


def timestamp(value):
    stamp = pd.Timestamp(value)
    if pd.isna(stamp):
        return pd.NaT
    if stamp.tz is None:
        raise ValueError("Expected an offset-aware report timestamp")
    return stamp.tz_convert("UTC")


def submission(day, base, version, da_issue, lag, private):
    """First gate only. No PDVP, final book or future bids may influence entry."""
    if lag < 0:
        raise ValueError("Negative receipt delay")
    issued = timestamp(base)
    opening = (pd.Timestamp(day) - pd.Timedelta(days=1)).replace(hour=12).tz_localize(MADRID)
    if version != 1 or pd.isna(issued) or issued < opening or issued.tz_convert(MADRID).date() != opening.date():
        return pd.NaT, pd.NaT, False
    # In the private sensitivity, the cleared position and DA price are
    # assumed available with the first PDBF. Neither is in the public XML.
    position = issued if private else timestamp(da_issue)
    deadline = issued + pd.Timedelta(minutes=15)
    if pd.isna(position):
        return deadline, pd.NaT, False
    receipt = max(issued, position) + pd.Timedelta(minutes=lag)
    return deadline, receipt, bool(receipt + pd.Timedelta(minutes=2) < deadline)


def reserve_receipt(day, result, version, lag):
    """Second decision, made after submission. Require a first-version result."""
    if lag < 0:
        raise ValueError("Negative receipt delay")
    received = timestamp(result) + pd.Timedelta(minutes=lag)
    gate = pd.Timestamp(afrr_capacity_times(day)[0]).tz_convert("UTC")
    return received, gate, bool(version == 1 and received + pd.Timedelta(minutes=2) < gate)


def timing(day, report, da_issue):
    rows = []
    for lag in LAGS:
        received, gate, timely = reserve_receipt(day, report["totalpdvp_issue"], report["totalpdvp_version"], lag)
        for private in (False, True):
            deadline, available, submit = submission(
                day, report["totalpdbf_issue"], report["totalpdbf_version"], da_issue, lag, private)
            if pd.notna(deadline) and timestamp(report["totalpdvp_issue"]) < deadline:
                raise ValueError("Revised schedule issued before the modeled bid deadline")
            rows.append(dict(date=str(day), lag_minutes=lag, access="private" if private else "public",
                             close_utc=deadline, known_utc=available, submit=submit, pdvp_utc=received,
                             reserve_gate_utc=gate, reserve_ready=timely, both=submit and timely))
    return rows


def limits(negative):
    """Study price band, subject to provider checks before any use."""
    return (-100. if negative else 0.), 500.


def price(da, side, margin, negative):
    """Fixed margin to the DA mark. All inputs are observable by the bid deadline."""
    floor, ceiling = limits(negative)
    if not np.isfinite(da) or not np.isfinite(margin) or margin < 0:
        raise ValueError("Invalid bid inputs")
    return round(min(ceiling, max(floor, da + SIGN[side] * margin)), 2)


def best_prices(curves, negative):
    """Include both sides of each tie as the estimated share can jump either way."""
    floor, ceiling = limits(negative)
    candidates = {floor, ceiling}
    for key in ("curve", "ordinary_curve", "ties"):
        for rate, *_ in curves[key]:
            if abs(rate - round(rate, 2)) > EPS:
                raise ValueError("Non-cent price requires a different tick search")
            for px in (rate, round(rate - .01, 2), round(rate + .01, 2)):
                if floor <= px <= ceiling:
                    candidates.add(px)
    return sorted(candidates)


def screen(side, da, program, negative, mean, curves, cap=1.25):
    """Score only a first reduction block of up to 5 MW. No incremental sale or purchase."""
    sign = SIGN[side]
    volume = min(-sign * program, cap)
    if volume <= EPS or not np.isfinite([volume, program, da, mean]).all():
        raise ValueError("Expected a priced reduction against the signed program")

    def assignments(px, amount):
        return estimate(side, px, amount, mean, curves, reducing=True, program=program)

    # A separate diagnostic values a single defensive block covering the full
    # DA position. It is not added to the 5 MW first-block sensitivities.
    defensive = limits(negative)[int(side == "up")]
    tail = assignments(defensive, abs(program))
    prices = {"five": price(da, side, 5., negative), "fifteen": price(da, side, 15., negative)}
    result = dict(available_mwh=volume, defensive_price=defensive)
    for name in SCREENS:
        result[f"{name}_defensive_mwh"] = tail[name]
        result[f"{name}_best_eur"] = 0.
        result[f"{name}_best_price"] = None
    for method, px in prices.items():
        qty = assignments(px, volume)
        result[f"{method}_price"] = px
        for name in SCREENS:
            result[f"{name}_{method}_mwh"] = qty[name]
            result[f"{name}_{method}_cash"] = sign * qty[name] * px
            result[f"{name}_{method}_eur"] = sign * qty[name] * (px - da)
    for px in best_prices(curves, negative):
        qty = assignments(px, volume)
        for name in SCREENS:
            spread = sign * qty[name] * (px - da)
            if spread > result[f"{name}_best_eur"]:
                result[f"{name}_best_eur"] = spread
                result[f"{name}_best_price"] = px
    return result


def trajectory(schedule, opening, closing):
    """Physical diagnostic only, without later trades, reserve or repair."""
    plan = np.asarray(schedule, dtype=float)
    if (not len(plan) or not np.isfinite(plan).all() or np.max(np.abs(plan)) > 5. + EPS
            or not np.isfinite([opening, closing]).all() or not 0 <= opening <= 40. or not 0 <= closing <= 40.):
        raise ValueError("Invalid 20 MW quarter-hour program")
    stored = opening - np.cumsum(np.maximum(plan, 0.) / .95 + np.minimum(plan, 0.) * .95)
    breach = max(0., -stored.min(), stored.max() - 40.)
    return dict(breach_mwh=float(breach), handoff_error_mwh=float(stored[-1] - closing))


def exposure(rows, records):
    """Reconcile the frozen DA baseline, then change only the screened reductions."""
    lookup = {row["delivery_utc"]: row for row in records}
    opening, closing = rows.opening_mwh.iat[0], rows.closing_mwh.iat[0]
    original = rows.da_mwh.to_numpy()
    baseline = trajectory(original, opening, closing)
    if max(map(abs, baseline.values())) > 1e-5:
        raise ValueError("DA-only dispatch does not reconcile to the battery handoff")
    result = {}
    for name in SCREENS:
        for rule in ("defensive", "five", "fifteen"):
            key = f"{name}_{rule}"
            change = np.array([SIGN[side] * lookup.get(t, {}).get(key + "_mwh", 0.)
                               for t, side in zip(rows.delivery_utc, rows.side, strict=True)])
            if (np.any(np.abs(change) > np.abs(original) + EPS) or np.any(change * original > EPS)):
                raise ValueError("Unexpected change outside the reduction program")
            for k, v in trajectory(original + change, opening, closing).items():
                result[f"{key}_{k}"] = v
    return result


def inputs():
    ledger = json.loads((BOOK / "evidence.json").read_bytes())
    frame = checked(BOOK / "quarterly.csv", ledger["outputs_sha256"])
    frame["delivery_utc"] = pd.to_datetime(frame.delivery_utc, utc=True)
    if (len(frame) != 62392 or frame.duplicated(["delivery_utc", "side"]).any()
            or set(frame.side) != set(SIGN)):
        raise ValueError("Invalid Phase 2 interval coverage")
    frame = frame.loc[frame.status.ne("absent")].rename(columns={"status": "phase2_status"})
    base = control()
    result = base.merge(frame, on=["date", "delivery_utc"], validate="one_to_one")
    if len(result) != len(base) or not np.allclose(result.price_eur_mwh, result.da_eur_mwh, rtol=0, atol=1e-7):
        raise ValueError("Mismatched delivery horizon or day-ahead price")
    return result.sort_values("delivery_utc").reset_index(drop=True)


def daily(rows, report):
    day = date.fromisoformat(rows.date.iat[0])
    if (rows.delivery_utc.tolist() != local_day(day)
            or rows.da_known_at.nunique(dropna=False) != 1):
        raise ValueError(f"{day} incomplete schedule or conflicting confirmation times")
    availability = timing(day, report, rows.da_known_at.iat[0])
    checked_day = rows.phase2_status.eq("checked").all()
    negative = bool(rows.price_eur_mwh.min() < 1.)
    records = []
    for row in rows.itertuples(index=False):
        if row.phase2_status != "checked" or -SIGN[row.side] * row.da_mwh <= EPS:
            continue
        curves = {k: json.loads(getattr(row, k)) for k in ("curve", "regular_curve", "ordinary_curve", "ties")}
        records.append(dict(date=str(day), delivery_utc=row.delivery_utc, side=row.side, checked=checked_day,
                            da=row.price_eur_mwh, da_mwh=row.da_mwh, negative_allowed=negative,
                            **screen(row.side, row.price_eur_mwh, row.da_mwh, negative, row.reported_mean, curves)))
    impact = exposure(rows, records) if checked_day else {}
    for record in availability:
        record.update(checked=checked_day, flagged_quarters=int(rows.phase2_status.ne("checked").sum()),
                      pdbf_issue_utc=timestamp(report["totalpdbf_issue"]), pdbf_version=report["totalpdbf_version"],
                      pdvp_issue_utc=timestamp(report["totalpdvp_issue"]), pdvp_version=report["totalpdvp_version"],
                      da_issue_utc=timestamp(rows.da_known_at.iat[0]), net_eur=rows.net_eur.sum(),
                      capacity_eur=rows["cash_aFRR capacity"].sum(), activation_eur=rows["cash_aFRR energy"].sum(),
                      **impact)
    return availability, records


def run(output):
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    started = perf_counter()
    evidence = inputs()
    windows, records, messages = [], [], {}
    for label, rows in evidence.groupby("date"):
        report = load_day(STUDY / "programs", date.fromisoformat(label))
        messages[label] = {k: v for k, v in report.items() if k.endswith("_sha256")}
        entries, blocks = daily(rows, report)
        windows.extend(entries)
        records.extend(blocks)
    clocks, opportunities = pd.DataFrame(windows), pd.DataFrame(records)
    values = [k for k in opportunities if k.endswith(("_eur", "_mwh", "_cash")) and k != "da_mwh"]
    totals = opportunities.groupby("date")[values].sum()
    summary = []
    for (lag, access), group in clocks.groupby(["lag_minutes", "access"]):
        eligible = group.loc[group.checked & group.submit]
        delayed = eligible.loc[~eligible.reserve_ready]
        sums = totals.reindex(eligible.date, fill_value=0.).sum().to_dict()
        for k in clocks:
            if k.endswith(("_breach_mwh", "_handoff_error_mwh")):
                sums[k.removesuffix("_mwh") + "_days"] = int(eligible[k].abs().gt(1e-5).sum())
        summary.append(dict(lag_minutes=lag, access=access, days=len(group), submit=int(group.submit.sum()),
                            both=int(group.both.sum()), checked_submissions=len(eligible),
                            checked_both=int(eligible.both.sum()), late_after_bid=len(delayed),
                            control_net_eur=eligible.net_eur.sum(), delayed_capacity_eur=delayed.capacity_eur.sum(),
                            delayed_activation_eur=delayed.activation_eur.sum(), **sums))
    output.mkdir(parents=True)
    report = dict(inputs={str(p): fingerprint(p) for p in (Path(__file__), Path(__file__).with_name("phase2_evidence.py"),
                  Path(__file__).with_name("phase2_clocks.py"), CONTROL / "quarters.csv", BOOK / "quarterly.csv")},
                  messages=messages, outputs={})
    for name, table in (("timing", clocks), ("reductions", opportunities), ("summary", pd.DataFrame(summary))):
        path = output / f"{name}.csv"
        table.to_csv(path, index=False)
        report["outputs"][path.name] = fingerprint(path)
    report["seconds"] = perf_counter() - started
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(messages)} dates, {len(opportunities)} priced reduction intervals, {report['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
