"""Reconcile scheduled Spanish mFRR outcomes and measure limits of a price-only replay.

This is retrospective evidence. Neither scoring series nor the historical offer book
is a feature available at a battery bidding gate.
"""

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from io import BytesIO, StringIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from experiments.balancing_archive_audit import (
    DIRECTION, END, MADRID, PARENT, ROOT, SIGN, START, allocations, archive_paths, digest,
    export, load_control, load_tape, local_day, number, read_table, report_date, scheduled_prices, table_layout,
)
from experiments.balancing_public_capture import STUDY, load_prices


SPLIT = date(2026, 5, 1)
EPS = 1e-7
BANDS = ("strict", "inside", "near", "outside")
# The OMIE unit register explicitly lists this pair as storage purchase and sale.
# This small sample does not identify a general probability for new batteries.
STORAGE = {"UPXENC": "purchase", "UPXENV": "sale"}


def precision(raw):
    """Half a displayed decimal place. Printed 0.3 MWh can represent 0.25 MWh."""
    places = len(raw.partition(",")[2])
    if places not in (1, 2, 3):
        raise ValueError(f"Unknown precision for {raw!r}")
    return 0.5 * 10 ** -places


def energy_details(rows, offset):
    """Retain row precision for aggregate checks. Do not snap all awards to integer MW."""
    assigned = allocations(rows, offset, "mfrr")
    errors, direct = {}, {}
    for row in rows[3:]:
        if row[3] == "MFRRFRON":
            continue
        key = DIRECTION[row[0]], row[1], row[2]
        if row[3] == "TERPRO":
            for t in assigned[key]:
                errors[key, t] = precision(row[offset + t])
        elif row[3] == "TERDIR":
            for t, raw in enumerate(row[offset:]):
                q = number(raw)
                if q:
                    old, tol = direct.get((row[1], t), (0., 0.))
                    direct[row[1], t] = old + q, tol + precision(raw)
        else:
            raise ValueError(f"Unknown mFRR assignment {row[3]}")
    return assigned, errors, direct


def reconcile(quantities, system_mwh):
    """Compare raw sums, display tolerances and a separate whole-MW hypothesis."""
    volume = sum(v for v, _ in quantities)
    tolerance = sum(tol for _, tol in quantities)
    grid = sum(round(v * 4) / 4 for v, _ in quantities)
    off_grid = sum(abs(v - round(v * 4) / 4) > tol + EPS for v, tol in quantities)
    if system_mwh is None:
        status = "missing_with_volume" if volume else "blank_inactive"
    elif system_mwh < 0:
        raise ValueError("Negative system volume magnitude")
    elif abs(volume - system_mwh) <= .05 + EPS:
        status = "close"
    elif abs(volume - system_mwh) <= .05 + tolerance + EPS:
        status = "within_display_range"
    else:
        status = "outside_display_range"
    return dict(local_mwh=round(volume, 5), system_mwh=system_mwh, volume_status=status,
                off_grid_awards=off_grid, whole_mw_sum_mwh=grid if not off_grid else None,
                whole_mw_agrees=None if off_grid or system_mwh is None else abs(system_mwh - grid) <= .05 + EPS)


def reference(archive_price, indicator_price):
    if archive_price is None and indicator_price is None:
        return None, "absent"
    if archive_price is None or indicator_price is None or abs(archive_price - indicator_price) > EPS:
        return None, "disputed"
    return archive_price, "verified"


def direction_row(stamp, side, row, archive_price, indicator, quantities):
    price, price_status = reference(archive_price, indicator)
    directional = row[f"mfrr_scheduled_{side}_price"]
    check = reconcile(quantities, row[f"mfrr_scheduled_{side}_mwh"])
    volume = check["local_mwh"]
    active = volume > 0 or bool(check["system_mwh"])
    valued = active and price is not None
    comparable = valued and directional is not None
    usable = (valued and check["volume_status"] in ("close", "within_display_range")
              and volume > 0 and check["system_mwh"] > 0)
    return dict(date=str(stamp.astimezone(MADRID).date()), delivery_utc=stamp.isoformat(), side=side,
                price_status=price_status, i90_eur_mwh=archive_price, esios_2197_eur_mwh=indicator,
                marginal_eur_mwh=price, weighted_eur_mwh=directional, active=active, usable=usable, **check,
                valuation_delta_eur=SIGN[side] * volume * (price - directional) if comparable else None,
                gross_eur=SIGN[side] * price * volume if valued else None,
                at_price_divisible_mw=0., residual_mw=0, outside_price_volume=0)


def books(rows, start, periods):
    offers = defaultdict(list)
    for row in rows[3:]:
        side = DIRECTION[row[0]]
        key = side, row[1], row[3]
        if row[4] not in ("Divisible", "Indivisible") or not row[1] or not row[2]:
            raise ValueError("Unknown mFRR block")
        for t, pos in zip(periods, range(start, len(row), 2), strict=True):
            raw = row[pos]
            if not raw.strip("0.,- "):
                continue
            power = SIGN[side] * number(raw)
            if power <= 0:
                raise ValueError("Wrong offer direction")
            amount = row[pos + 1]
            price = number(amount)
            offers[key, t].append((power, price, precision(amount) if price is not None else None,
                                   row[4] == "Divisible"))
    return offers


def marginal_volume(blocks, q, tol, price, sign):
    """Attribute only the award unexplained by all other price-compatible blocks.

    A binding residual is evidence of same-side quantity at the published margin.
    Linkages, minimum activations and network constraints can still prevent entry.
    """
    exact, others = 0., 0.
    for mw, offer, err, divisible in blocks:
        if offer is None or sign * (price - offer) >= -err - .005 - EPS:
            if offer is not None and divisible and err <= .005 and abs(price - offer) < EPS:
                exact += mw
            else:
                others += mw
    lower = max(0., 4 * (q - tol))
    if lower > exact + others + .05 * len(blocks) + EPS:
        return 0., True
    # Allow for display rounding of other block sizes. At least one further MW
    # will also be left at the observed marginal price after aggregating units.
    return min(exact, max(0., lower - others - .05 * len(blocks))), False


def record_margins(records, offers, assigned, errors):
    for key, series in assigned.items():
        side = key[0]
        for t, q in series.items():
            r = records[side, t]
            if r["marginal_eur_mwh"] is None:
                continue
            mw, invalid = marginal_volume(offers.get((key, t), ()), q, errors[key, t],
                                          r["marginal_eur_mwh"], SIGN[side])
            r["at_price_divisible_mw"] += mw
            r["outside_price_volume"] += int(invalid)
    for r in records.values():
        r["at_price_divisible_mw"] = round(r["at_price_divisible_mw"], 6)
        if r["outside_price_volume"]:
            r["usable"] = False
        if r["usable"]:
            r["residual_mw"] = max(0, math.floor(r["at_price_divisible_mw"] + EPS) - 1)


def bid_band(advantage, tick):
    if advantage >= 1. - EPS:
        return "strict"
    if advantage > tick + .005 + EPS:
        return "inside"
    if advantage < -tick - .005 - EPS:
        return "outside"
    return "near"


def observation(mw, awarded, tol):
    full = mw / 4
    if awarded > full + tol + EPS:
        return "excess", None
    if awarded == 0:
        return "zero", 0.
    if abs(awarded - full) <= tol + EPS:
        return "full", full
    return "partial", awarded


def diagnostics(records, offers, assigned, errors, direct):
    """Measure allocations for simple books, including zero outcomes and missing prices."""
    grouped = defaultdict(Counter)
    for (key, t), blocks in offers.items():
        if len(blocks) != 1:
            continue
        mw, offer, err, divisible = blocks[0]
        if not (divisible and 1 <= mw <= 20 and abs(mw - round(mw)) < EPS and offer is not None):
            continue
        side, unit, kind = key
        r = records[side, t]
        s = SIGN[side]
        price = r["marginal_eur_mwh"]
        band = bid_band(s * (price - offer), err) if price is not None else "unknown"
        depth = "residual" if r["residual_mw"] >= mw else "active" if r["usable"] else "other"
        size = "1" if mw == 1 else "2-5" if mw <= 5 else "6-20"
        # This flag uses outcome data. It is a stratification diagnostic only.
        coactivation = any((unit, t - lag) in direct for lag in (0, 1, 2))
        cell = grouped[side, band, size, kind, depth, coactivation, unit in STORAGE]
        q = assigned.get(key, {}).get(t, 0.)
        outcome, used = observation(mw, q, errors.get((key, t), 0.))
        cell["offered"] += 1
        cell[outcome] += 1
        if used is None:
            continue
        cell["offers_mwh"] += mw / 4
        cell["assigned_mwh"] += used
        if price is not None:
            cell["assigned_eur"] += s * price * used
            cell["full_eur"] += s * price * mw / 4
            cell["abs_full_eur"] += abs(price) * mw / 4
            cell["abs_assigned_eur"] += abs(price) * used
    return [dict(side=s, band=b, size_mw=size, offer_type=kind, depth=depth, direct_now_or_recent=direct,
                 storage_sample=storage,
                 **{k: counts[k] for k in ("offered", "zero", "partial", "full", "excess", "offers_mwh",
                                           "assigned_mwh")},
                 **{k: counts[k] if b != "unknown" else None for k in
                    ("assigned_eur", "full_eur", "abs_full_eur", "abs_assigned_eur")})
            for (s, b, size, kind, depth, direct, storage), counts in sorted(grouped.items())]


def storage_schedule(day, rows, program):
    """Keep schedule blanks explicit, including a unit absent for an entire date."""
    header = rows[3]
    start = header.index("Total") + 1
    labels = [str(t.hour * 4 + t.minute // 15 + 1) for t in
              (stamp.astimezone(MADRID) for stamp in local_day(day))]
    if (header[:2] != ["Unidad de Programación", "Tipo Oferta"] or header[start:] != labels
            or rows[0][start:] != ["Programa (MWh)"] * len(labels)
            or rows[2][start:] != [program] * len(labels)
            or len(rows[1]) != len(header) or any(report_date(x) != day for x in set(rows[1][start:]))):
        raise ValueError(f"{day} invalid {program} header")
    schedule = {}
    for row in rows[4:]:
        if row[0] not in STORAGE:
            continue
        if len(row) != len(header) or row[1] != "17" or row[0] in schedule:
            raise ValueError(f"{day} invalid {program} unit")
        values = [(number(raw), precision(raw)) if raw else (None, None) for raw in row[start:]]
        total = row[start - 1]
        if total:
            difference = abs(sum(q or 0. for q, _ in values) - number(total))
            if difference > precision(total) + sum(tol or 0. for _, tol in values) + EPS:
                raise ValueError(f"{day} inconsistent {program} total")
        schedule[row[0]] = values
    return schedule


def schedule_cap(register, side, power, scheduled):
    """Whole-MW reduction of a signed program. Other limits are checked separately."""
    if (register, side) not in (("purchase", "up"), ("sale", "down")):
        return power
    if scheduled is None:
        return None
    return min(power, max(0, math.floor(-SIGN[side] * scheduled * 4 + EPS)))


def storage_ledger(records, offers, assigned, errors, direct, phfc, p48):
    """Track every observed block group and award of the storage pair, including anomalies."""
    keys = {(key, t) for key, t in offers if key[1] in STORAGE}
    keys.update((key, t) for key in assigned if key[1] in STORAGE for t in assigned[key])
    for key, t in sorted(keys):
        side, unit, kind = key
        r = records[side, t]
        blocks = offers.get((key, t), ())
        power = sum(b[0] for b in blocks)
        q = assigned.get(key, {}).get(t, 0.)
        tol = errors.get((key, t), 0.)
        status, _ = observation(power, q, tol)
        price = r["marginal_eur_mwh"]
        gross = SIGN[side] * price * q if price is not None else None
        before, pre_tol = phfc[unit][t] if unit in phfc else (None, None)
        after, post_tol = p48[unit][t] if unit in p48 else (None, None)
        # A separate sensitivity evaluates empty cells on present schedule rows.
        # Do not silently give missing units zero programs or use P48 to bid.
        diff, matched, conditional = None, None, None
        direct_q, direct_tol = direct.get((unit, t), (0., 0.))
        if unit in phfc and unit in p48:
            diff = (after or 0.) - (before or 0.) - SIGN[side] * q - direct_q
            result = abs(diff) <= (pre_tol or 0.) + (post_tol or 0.) + tol + direct_tol + EPS
            if before is not None and after is not None:
                matched = result
            else:
                conditional = result
        cap = schedule_cap(STORAGE[unit], side, power, before)
        band = None
        if (len(blocks) == 1 and blocks[0][3] and 1 <= power <= 20 and abs(power-round(power)) < EPS
                and price is not None and blocks[0][1] is not None):
            band = bid_band(SIGN[side] * (price - blocks[0][1]), blocks[0][2])
        yield dict(date=r["date"], delivery_utc=r["delivery_utc"], side=side, unit=unit,
                   register=STORAGE[unit], offer_type=kind, blocks=len(blocks), mw=power,
                   all_divisible=all(b[3] for b in blocks) if blocks else None, displayed_mwh=q,
                   status=status, rounding_mwh=tol, marginal_eur_mwh=price, gross_eur=gross,
                   rounding_eur=abs(price) * tol if price is not None else None,
                   evidence=r["usable"], residual_mw=r["residual_mw"], simple_band=band,
                   phfc_mwh=before, p48_mwh=after, phfc_rounding_mwh=pre_tol, p48_rounding_mwh=post_tol,
                   direct=(unit, t) in direct, direct_net_mwh=direct_q, program_diff_mwh=diff,
                   program_matches=matched, blank_zero_matches=conditional,
                   reduction_cap_mw=cap)


def replay_checks(rows):
    """Paired errors on the same recorded strict, simple storage offers, never a new fill."""
    strict = [r for r in rows if r["simple_band"] == "strict" and r["status"] != "excess"]
    checks = Counter(offers=len(strict))
    for r in strict:
        cap = r["reduction_cap_mw"]
        if cap is None:
            checks["missing_cap"] += 1
            checks["missing_cap_award_mwh"] += r["displayed_mwh"]
            continue
        checks["compared"] += 1
        checks["truncated"] += int(cap < r["mw"])
        q = r["displayed_mwh"]
        rate = SIGN[r["side"]] * r["marginal_eur_mwh"]
        checks["actual_eur"] += rate * q
        if r["side"] == "down" and rate > 0 and not q:
            checks["negative_price_misses"] += 1
            checks["negative_price_misses_eur"] += rate * r["mw"] / 4
        for variant, mw in (("full", r["mw"]), ("program", cap), ("depth", min(cap, r["residual_mw"]))):
            error = mw / 4 - q
            checks[f"{variant}_gross_error_eur"] += rate * error
            checks[f"{variant}_abs_error_eur"] += abs(rate * error)
            checks[f"{variant}_abs_error_mwh"] += abs(error)
            checks[f"{variant}_matches"] += int(abs(error) <= r["rounding_mwh"] + EPS)
    return dict(checks)


def storage_summary(rows):
    active = [r for r in rows if r["displayed_mwh"] > 0]
    paired = [r for r in active if r["gross_eur"] is not None]
    return dict(offer_days=len({r["date"] for r in rows if r["blocks"]}),
                assigned_days=len({r["date"] for r in active}), awards=len(active),
                first_assignment=min((r["date"] for r in active), default=None),
                last_assignment=max((r["date"] for r in active), default=None),
                matched_program=sum(r["program_matches"] is True for r in active),
                unmatched_program=sum(r["program_matches"] is False for r in active),
                unavailable_program=sum(r["program_matches"] is None for r in active),
                blank_zero_matches=sum(r["blank_zero_matches"] is True for r in active),
                blank_zero_mismatches=sum(r["blank_zero_matches"] is False for r in active),
                failed_screen=sum(not r["evidence"] or r["status"] == "excess" for r in active),
                unpriced_mwh=sum(r["displayed_mwh"] for r in active if r["gross_eur"] is None),
                priced_mwh=sum(r["displayed_mwh"] for r in paired),
                priced_gross_eur=sum(r["gross_eur"] for r in paired),
                rounding_eur=sum(r["rounding_eur"] for r in paired),
                observations_with_residual=sum(r["residual_mw"] >= 1 for r in paired))


def inspect(job):
    path, day, expected, system, prices = job
    times = local_day(day)
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(f"{day} archive changed since audit")
    with ZipFile(BytesIO(raw)) as archive:
        def table(k):
            rows = read_table(archive, day, k)
            return rows, *table_layout(day, k, rows, len(times))

        margins = scheduled_prices(*table(30))
        units, offset, _ = table(7)
        assigned, errors, direct = energy_details(units, offset)
        offers = books(*table(15))
        phfc, p48 = {}, {}
        if any(key[1] in STORAGE for key, t in offers) or any(key[1] in STORAGE for key in assigned):
            phfc = storage_schedule(day, read_table(archive, day, 36), "PHFC")
            p48 = storage_schedule(day, read_table(archive, day, 2), "P48")
    volumes = defaultdict(list)
    for key, series in assigned.items():
        for t, q in series.items():
            volumes[key[0], t].append((q, errors[key, t]))
    records = {(side, i): direction_row(stamp, side, system[i], margins.get(i), prices[i], volumes[side, i])
               for i, stamp in enumerate(times) for side in SIGN}
    record_margins(records, offers, assigned, errors)
    stats = diagnostics(records, offers, assigned, errors, direct)
    return (list(records.values()), [dict(date=str(day), **r) for r in stats],
            list(storage_ledger(records, offers, assigned, errors, direct, phfc, p48)))


def portfolio(rows):
    counts = Counter()
    for r in rows:
        counts["direction_periods"] += 1
        counts[r["volume_status"]] += 1
        counts["off_grid_awards"] += r["off_grid_awards"]
        if r["whole_mw_agrees"] is not None:
            counts["grid_checked"] += 1
            counts["grid_disagrees"] += int(not r["whole_mw_agrees"])
        if r["side"] == "up":
            counts["quarters"] += 1
            counts[r["price_status"]] += 1
            p = r["marginal_eur_mwh"]
            if p is not None:
                counts["negative_prices"] += int(p < 0)
                counts["zero_prices"] += int(p == 0)
        if r["active"]:
            counts["active"] += 1
            if r["marginal_eur_mwh"] is None:
                counts["active_unpriced"] += 1
                counts["unpriced_mwh"] += r["local_mwh"]
            counts["outside_price_volume"] += r["outside_price_volume"]
            counts["unusable_mwh"] += r["local_mwh"] * (not r["usable"])
        if r["usable"]:
            counts["usable"] += 1
            counts[f"{r['side']}_usable"] += 1
            counts[f"{r['side']}_gross_eur"] += r["gross_eur"]
            counts[f"{r['side']}_mwh"] += r["local_mwh"]
            for size in (1, 5, 20):
                counts[f"{r['side']}_residual_{size}mw"] += int(r["residual_mw"] >= size)
        delta = r["valuation_delta_eur"]
        if delta is not None and abs(r["marginal_eur_mwh"] - r["weighted_eur_mwh"]) > .005 + EPS:
            counts["weighted_differs"] += 1
            counts["abs_valuation_change_eur"] += abs(delta)
            counts["net_valuation_change_eur"] += delta
    return dict(counts)


def aggregate(rows):
    result = Counter()
    for row in rows:
        result.update({k: v for k, v in row.items() if type(v) in (float, int)})
    n = result["offered"] - result["excess"]
    return dict(result, share_zero=result["zero"] / n if n else None,
                share_energy=result["assigned_mwh"] / result["offers_mwh"] if result["offers_mwh"] else None)


def transfer(stats):
    """Retrospective reliability check. Never fit a strategy using later-published unit records."""
    strict = [r for r in stats if r["band"] == "strict"]
    results = []
    for side in SIGN:
        for size in ("1", "2-5", "6-20"):
            group = [r for r in strict if r["side"] == side and r["size_mw"] == size]
            early = aggregate([r for r in group if r["date"] < str(SPLIT)])
            late = aggregate([r for r in group if r["date"] >= str(SPLIT)])
            if early["share_energy"] is None or late["share_energy"] is None:
                continue
            ratio = early["share_energy"]
            results.append(dict(side=side, size_mw=size, early_count=early["offered"], late_count=late["offered"],
                                early_share=ratio, late_share=late["share_energy"],
                                late_actual_gross_eur=late["assigned_eur"],
                                late_full_gross_error_eur=late["full_eur"] - late["assigned_eur"],
                                late_scaled_gross_error_eur=ratio * late["full_eur"] - late["assigned_eur"],
                                late_abs_full_difference_eur=late["abs_full_eur"] - late["abs_assigned_eur"]))
    return results


def inputs(directory, audit, i90, parent):
    report = json.loads((audit / "audit.json").read_bytes())
    raw = (audit / "coverage.csv").read_bytes()
    if (digest(raw) != report["outputs_sha256"]["coverage.csv"]
            or report["start"] != str(START) or report["end"] != str(END)
            or any(digest((parent / name).read_bytes()) != sha
                   for name, sha in report["inputs_sha256"].items())):
        raise ValueError("Mismatched control or archive audit")
    coverage = [r for r in csv.DictReader(StringIO(raw.decode())) if r["archive_present"] == "True"]
    archives = archive_paths(i90, directory / "i90-extra")
    days = [date.fromisoformat(r["date"]) for r in coverage]
    if len(days) != report["full"]["archives"] or len(days) < 325 or days != sorted(archives):
        raise ValueError("Re-audit the complete I90 archive first")
    prices, sources = load_prices(directory)
    tape = load_tape(parent / "audited-capacity-market.csv")
    jobs = []
    for d, meta in zip(days, coverage, strict=True):
        times = local_day(d)
        jobs.append((archives[d], d, meta["sha256"], [tape[t] for t in times], [prices.get(t) for t in times]))
    return jobs, sources, report


def run(directory, audit, i90, parent, output, workers):
    if output.exists():
        raise FileExistsError("Use a new report directory")
    started = perf_counter()
    jobs, sources, audited = inputs(directory, audit, i90, parent)
    control = {str(d) for d in load_control(parent)}
    records, stats, storage = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for period, offers, ledger in pool.map(inspect, jobs):
            records.extend(period)
            stats.extend(offers)
            storage.extend(ledger)
    months = sorted({r["date"][:7] for r in records})
    strict = [r for r in stats if r["band"] == "strict"]
    totals = portfolio(records)
    if (totals["quarters"] != audited["full"]["quarters"]
            or len(records) != 2 * totals["quarters"]
            or sum(r["i90_eur_mwh"] is not None for r in records) != 2 * audited["full"]["mfrr_price_periods"]
            or any(r["offered"] != sum(r[k] for k in ("full", "partial", "zero", "excess")) for r in stats)):
        raise ValueError("Scheduled energy results did not reconcile with archive")
    paired = [r for r in records if r["date"] in control]
    summary = dict(
        scope="Public scheduled outcomes and historical offers only. No simulated battery awards.",
        start=records[0]["date"], end=records[-1]["date"], split=str(SPLIT),
        days=len(jobs), paired_days=len({r["date"] for r in paired}),
        full=totals, paired=portfolio(paired),
        strict_control=aggregate([r for r in strict if r["date"] in control]),
        storage={s: storage_summary([r for r in storage if r["side"] == s]) for s in SIGN},
        storage_total=storage_summary(storage),
        storage_replay={s: replay_checks([r for r in storage if r["side"] == s]) for s in SIGN},
        storage_by_period={k: replay_checks([r for r in storage if (r["date"] < str(SPLIT)) == (k == "early")])
                           for k in ("early", "late")},
        storage_strict={s: aggregate([r for r in strict if r["side"] == s and r["storage_sample"]])
                        for s in SIGN},
        bands={b: aggregate([r for r in stats if r["band"] == b]) for b in (*BANDS, "unknown")},
        strict_depth={depth: aggregate([r for r in strict if r["depth"] == depth])
                      for depth in ("residual", "active", "other")},
        prices=sources, audit_sha256=digest((audit / "audit.json").read_bytes()),
        code_sha256={f: digest(Path(__file__).with_name(f).read_bytes())
                     for f in (Path(__file__).name, "balancing_public_capture.py", "balancing_archive_audit.py")},
        outputs_sha256={},
    )
    monthly = [dict(month=m, **portfolio([r for r in records if r["date"].startswith(m)]),
                    **aggregate([r for r in strict if r["date"].startswith(m)])) for m in months]
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("quarterly.csv", records), ("observations.csv", stats), ("transfer.csv", transfer(stats)),
                       ("monthly.csv", monthly), ("storage.csv", storage)):
        payload = export(rows)
        (output / name).write_bytes(payload)
        summary["outputs_sha256"][name] = digest(payload)
    summary["runtime_seconds"] = perf_counter() - started
    (output / "evidence.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(jobs)} I90 days, {totals['verified']} matched scheduled prices. See {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=STUDY)
    parser.add_argument("--audit", type=Path, default=STUDY / "archive-v3")
    parser.add_argument("--i90", type=Path, default=ROOT / "i90")
    parser.add_argument("--control", type=Path, default=PARENT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.audit, args.i90, args.control, args.output, args.workers)
