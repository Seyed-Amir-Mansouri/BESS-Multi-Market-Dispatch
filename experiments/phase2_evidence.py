"""Reconstruct the Spanish PDBF phase 2 process and test entry assumptions on storage bids.

All allocation, depth and subsequent program information in this module is ex post.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime
from io import BytesIO, StringIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from experiments.balancing_archive_audit import (
    DIRECTION, END, MADRID, PARENT, PHASE2, ROOT, SIGN, START, archive_paths, digest,
    export, load_control, local_day, number, read_table, report_date, table_layout,
)
from experiments.balancing_public_capture import STUDY
from experiments.mfrr_scheduled_evidence import EPS, STORAGE, precision, storage_schedule
from experiments.phase2_capture import load as load_indicators


AUCTIONS = Path("data/omie_2025-10-01_2026-10-31.csv")
PREFIX = ("Sentido", "Unidad de Programación", "Bloque", "Tipo Oferta", "Precedencia")
UNITS = {17: "MW", 22: "€/MWh", 41: "MW", 23: "€/MWh"}
SIDES = {"up": (17, 22, "Venta"), "down": (41, 23, "Compra")}
SERIES = ("mean", "edge", "depth", "buffered", "program", "regular", "all_ordinary", "prorata")


def grid(day):
    stamps = [s.astimezone(MADRID) for s in local_day(day)]
    return [str(t.hour * 4 + t.minute // 15 + 1) for t in stamps]


def check_columns(day, headings, dates, units, offset, expected):
    labels = grid(day)
    if (headings[offset:] != labels or len(set(labels)) != len(labels)
            or len(dates) != len(headings) or any(report_date(x) != day for x in set(dates[offset:]))
            or units[offset:] != [expected] * len(labels)):
        raise ValueError(f"{day} invalid {expected} calendar or units")


def offer_rows(day, table, rows):
    if len(rows) < 4 or tuple(rows[2][:5]) != PREFIX:
        raise ValueError(f"{day} invalid offer header in {table}")
    offset = 6 if rows[2][5] == "Indicadores" else 5
    check_columns(day, rows[1], rows[0], rows[2], offset, UNITS[table])
    records = {}
    for row in rows[3:]:
        key = tuple(row[:5])
        if key in records or not row[1] or not row[2] or len(row) != len(rows[2]):
            raise ValueError(f"{day} invalid or duplicate offer row in {table}")
        records[key] = row[offset:]
    return records


def join_book(day, side, volumes, rates):
    mt, pt, direction = SIDES[side]
    mw, prices = offer_rows(day, mt, volumes), offer_rows(day, pt, rates)
    if mw.keys() != prices.keys():
        raise ValueError(f"{day} different price and quantity keys for {side}")
    book = defaultdict(list)
    for k, row in mw.items():
        name, unit, block, kind, precedence = k
        if name != direction:
            raise ValueError(f"{day} invalid {side} label")
        book[unit, kind].append((row, prices[k], precedence))
    return book


def active_blocks(book, key, t, side):
    sign = SIGN[side]
    blocks = []
    for power, prices, precedence in book.get(key, ()):
        raw = power[t]
        if not raw.strip("0.,- "):
            continue
        mw = sign * number(raw)
        if mw <= 0:
            raise ValueError("Inconsistent phase 2 offer direction")
        blocks.append((mw / 4, number(prices[t]), precedence))
    return blocks


def limits(day, rows):
    if rows == [["No se han obtenido datos"]]:
        return set()
    if tuple(rows[2][:3]) != ("Sentido", "Unidad de Programación", "Tipo Restricción"):
        raise ValueError(f"{day} unexpected limit header")
    start = 4 if rows[2][3] == "Cuarto de Hora del dia" else 3
    check_columns(day, rows[2], rows[1], rows[0], start, "MW")
    flags = set()
    for r in rows[3:]:
        if not r[1] or len(r) != len(rows[2]):
            raise ValueError(f"{day} invalid security limit")
        for t, raw in enumerate(r[start:]):
            if raw.strip():
                flags.add((r[1], t))  # A printed zero is also a limit.
    return flags


def pdbf(day, rows):
    header = rows[3]
    if header[:3] != ["Unidad de Programación", "Tipo Oferta", "Tipo Transacción"]:
        raise ValueError(f"{day} invalid PDBF header")
    start = header.index("Total") + 1
    check_columns(day, header, rows[1], rows[0], start, "Programa (MWh)")
    if rows[2][start:] != ["PDBF"] * (len(header) - start):
        raise ValueError(f"{day} wrong base schedule")
    seen, units = set(), {}
    bilateral = set()
    for row in rows[4:]:
        if row[0] not in STORAGE:
            continue
        unit, kind, txn = row[:3]
        if (unit, txn) in seen or len(row) != len(header) or kind != "17" or txn not in ("Mercado", "Bilateral"):
            raise ValueError(f"{day} invalid storage program")
        seen.add((unit, txn))
        for t, raw in enumerate(row[start:]):
            q, tol = number(raw), precision(raw) if raw else None
            if txn == "Bilateral" and q:
                bilateral.add((unit, t))
            old, err = units.get((unit, t), (None, None))
            if q is not None:
                units[unit, t] = (old or 0.) + q, (err or 0.) + tol
            elif (unit, t) not in units:
                units[unit, t] = None, None
    return units, bilateral


def unit_prices(rows, offset):
    lookup = {}
    for row in rows[3:]:
        if row[0].startswith("ECO"):
            key = tuple(row[:5])
            if key in lookup:
                raise ValueError("Duplicate phase 2 assignment price")
            lookup[key] = row[offset:]
    return lookup


def assignments(rows, offset, lookup):
    """Keep normal awards, exceptional volumes and security actions distinct."""
    movements = defaultdict(list)
    security = set()
    storage = defaultdict(list)
    seen = set()
    for row in rows[3:]:
        code, direction, unit, kind = row[:4]
        side = DIRECTION[direction]
        sign = SIGN[side]
        if not code.startswith("ECO"):
            for t, raw in enumerate(row[offset:]):
                if raw.strip("0.,- "):
                    security.add((unit, t))
            continue
        key = tuple(row[:5])
        if key in seen:
            raise ValueError("Duplicate phase 2 award")
        seen.add(key)
        price_row = lookup.get(key)
        for t, raw in enumerate(row[offset:]):
            if not raw.strip("0.,- "):
                continue
            q = sign * number(raw)
            if q <= 0:
                raise ValueError("Inconsistent phase 2 allocation sign")
            px = number(price_row[t]) if price_row else None
            item = (unit, kind, code, q, precision(raw), px)
            movements[side, t].append(item)
            if unit in STORAGE:
                storage[unit, side, t].append(item)
    return movements, security, storage


def price_depth(moves, side, t, book, flags):
    """Build a strict comparison curve using competitors' simple, reconciled ECO awards.

    Leave both storage codes out, including when testing just one code. Exclude
    mixed bilateral, phase 1, limited, prorated and unverified block assignments.
    """
    totals = Counter()
    ladder, regular, all_ordinary = (defaultdict(float) for _ in range(3))
    mixed = {unit for unit, _, code, *_ in moves if code != "ECO"}
    for unit, kind, code, q, tol, px in moves:
        totals["displayed_mwh"] += q
        totals["rounding_mwh"] += tol
        if px is None:
            totals["unpriced_mwh"] += q
        else:
            totals["displayed_value"] += q * px
            totals["rounding_eur"] += tol * abs(px) + (q + tol) * .005
        if code not in PHASE2:
            totals["exceptional_mwh"] += q
            continue
        totals["ordinary_entries"] += 1
        totals["ordinary_mwh"] += q
        if px is None:
            totals["missing_entries"] += 1
            continue
        if unit in STORAGE:
            continue
        # Unit prices can blend several awarded blocks. Broader stress curves
        # include these observations without treating them as exact block prices.
        all_ordinary[px] += max(0., q - tol)
        if code != "ECO" or (unit, t) in flags or unit in mixed:
            continue
        regular[px] += max(0., q - tol)
        blocks = active_blocks(book, (unit, kind), t, side)
        if len(blocks) != 1 or blocks[0][2] != "Mercado":
            continue
        energy, rate, _ = blocks[0]
        totals["simple_entries"] += 1
        if rate is None or abs(rate - px) > .005 + EPS or q > energy + tol + .0125 + EPS:
            totals["simple_mismatches"] += 1
            continue
        totals["verified_entries"] += 1
        ladder[rate] += max(0., min(q - tol, energy - .0125))
    curves = {name: truncate(side, levels) for name, levels in
              (("curve", ladder), ("regular_curve", regular), ("ordinary_curve", all_ordinary))}
    curves["ties"] = [(px, round(all_ordinary[px], 6), 0.) for px, _ in curves["ordinary_curve"]]
    return totals, curves


def tie_offers(side, book, markets):
    """Recover competing offered MWh at each observed boundary price.

    Keep the total displayed offer as a conservative denominator. The public
    data do not establish which of these units was eligible at the tie.
    """
    volumes = {t: {px: 0. for px, _, _ in row["ties"]}
               for (s, t), row in markets.items() if s == side and row["ties"]}
    if not volumes:
        return
    sign = SIGN[side]
    # Most blocks repeat a small set of price strings across the day.
    cache = {"": None}
    for (unit, _), blocks in book.items():
        if unit in STORAGE:
            continue
        for mw, prices, _ in blocks:
            for t, keys in volumes.items():
                raw = prices[t]
                if raw not in cache:
                    cache[raw] = number(raw)
                px = cache[raw]
                if px in keys:
                    q = sign * (number(mw[t]) or 0.) / 4
                    if q < 0:
                        raise ValueError("Inconsistent tied offer direction")
                    keys[px] += q
    for t, quantities in volumes.items():
        row = markets[side, t]
        row["ties"] = [(px, accepted, round(quantities[px], 6)) for px, accepted, _ in row["ties"]]


def truncate(side, ladder):
    # Limit storage to the 40 MW maximum swing between full import and export.
    # First displace the most expensive awarded up or cheapest awarded down.
    curve, remaining = [], 10.
    for rate in sorted(ladder, reverse=(side == "up")):
        size = min(remaining, ladder[rate])
        if size > EPS:
            curve.append((rate, round(size, 6)))
            remaining -= size
        if remaining <= EPS:
            break
    return curve


def market_check(totals, published, opposite):
    volume = published.get("mwh")
    avg = published.get("mean_eur_mwh")
    q = totals["displayed_mwh"]
    result = dict(reported_mwh=volume, reported_mean=avg, computed_mean=None,
                  mean_consistent=None, volume_consistent=None, status="absent")
    if volume is None:
        if q or avg is not None:
            result["status"] = "missing_feed"
        return result
    agrees = abs(volume - q) <= .05 + totals["rounding_mwh"] + EPS
    result["volume_consistent"] = agrees
    if opposite or not agrees:
        result["status"] = "volume_disputed"
    elif q <= 0 or volume <= 0:
        result["status"] = "no_displayed_volume"
    elif avg is None or totals["unpriced_mwh"]:
        result["status"] = "missing_price"
    else:
        mean = totals["displayed_value"] / q
        # The feed is a weighted mean. Bound deviations from the displayed
        # volume at each row, and allow half a cent of mean-price rounding.
        tol = totals["rounding_eur"] + totals["rounding_mwh"] * abs(avg) + .005 * (q + totals["rounding_mwh"])
        agrees = abs(totals["displayed_value"] - q * avg) <= tol + EPS
        result.update(computed_mean=mean, mean_consistent=agrees, status="checked" if agrees else "price_disputed")
    return result


def prorate(cap, displaced, quote, ties):
    """Compare the entrant with the displayed competition at a tied price."""
    if cap <= displaced + EPS:
        return cap
    for rate, accepted, offered in ties:
        if abs(quote - rate) <= EPS and offered > EPS:
            # A blended unit price can lack a corresponding block. Cap the
            # evidence at the quantity actually offered at this exact price.
            share = (displaced + min(accepted, offered)) / (offered + cap)
            return min(cap, cap * share)
    return displaced


def estimate(side, quote, energy, mean, curves, reducing=False, program=None):
    """Retrospective sensitivities. Only the prorata scenario credits tied offers."""
    sign = SIGN[side]
    if mean is None or quote is None:
        raise ValueError("Missing pricing input")
    cap = min(energy, max(0., -sign * (program or 0.))) if reducing else energy

    def available(buffer=0., name="curve"):
        return min(energy, sum(q for px, q in curves[name] if sign * (px - quote) > buffer + EPS))

    ordinary = min(cap, available(name="ordinary_curve"))
    return dict(mean=energy if sign * (mean - quote) > EPS else 0.,
                edge=energy if available() > EPS else 0., depth=available(), buffered=available(1.),
                program=min(cap, available()), regular=min(cap, available(name="regular_curve")),
                all_ordinary=ordinary, prorata=prorate(cap, ordinary, quote, curves["ties"]))


def block_payment(side, blocks, q):
    """Test pay-as-bid in merit order for bids unaffected by earlier actions."""
    if not blocks or any(price is None or policy != "Mercado" for _, price, policy in blocks):
        return None
    remaining, value = q, 0.
    for energy, rate, _ in sorted(blocks, key=lambda x: SIGN[side] * x[1]):
        part = min(remaining, energy)
        value += part * rate
        remaining -= part
    return SIGN[side] * value if remaining <= EPS else None


def schedule_check(t, unit, changes, security, earlier, later):
    if (unit, t) in security:
        return "security_action"
    if (unit, t) not in earlier or unit not in later:
        return "missing_row"
    base, tol1 = earlier[unit, t]
    final, tol2 = later[unit][t]
    delta = sum(SIGN[s] * sum(item[3] for item in changes.get((unit, s, t), ())) for s in SIGN)
    tol = sum(item[4] for s in SIGN for item in changes.get((unit, s, t), ()))
    blank = base is None or final is None
    error = abs((final or 0.) - (base or 0.) - delta)
    if error > (tol1 or 0.) + (tol2 or 0.) + tol + EPS:
        return "blank_mismatch" if blank else "mismatch"
    return "blank_zero" if blank else "matched"


def storage_rows(day, side, book, changes, security, flags, before, after, market, da):
    for unit in STORAGE:
        for t, stamp in enumerate(local_day(day)):
            blocks = active_blocks(book, (unit, "17"), t, side)
            awards = changes.get((unit, side, t), ())
            if not (blocks or awards):
                continue
            sign = SIGN[side]
            offered = sum(b[0] for b in blocks)
            q, tol = sum(a[3] for a in awards), sum(a[4] for a in awards)
            cash = None if any(a[-1] is None for a in awards) else sign * sum(a[3] * a[-1] for a in awards)
            simple = (unit, t) not in flags and all(a[2] == "ECO" for a in awards)
            payment = block_payment(side, blocks, min(q, offered)) if simple else None
            px = cash / (sign * q) if cash is not None and q else None
            expected = None
            if payment is not None and q and cash is not None:
                # The printed award may exceed the block by up to the rounding
                # allowance. Compare average prices at the smaller quantity.
                expected = (q <= offered + tol + .0125 * len(blocks) + EPS
                            and abs(payment - sign * px * min(q, offered)) <=
                            .005 * q + (tol + .0125 * len(blocks)) * (max(b[1] for b in blocks)
                                                                     - min(b[1] for b in blocks)) + EPS)
            pre = before.get((unit, t), (None, None))[0]
            post = after[unit][t][0] if unit in after else None
            red = (STORAGE[unit], side) in (("purchase", "up"), ("sale", "down"))
            row = dict(date=str(day), delivery_utc=stamp.isoformat(), side=side, unit=unit,
                       codes="|".join(a[2] for a in awards),
                       action="reduce" if red else "increase", power_mw=offered * 4, blocks=len(blocks),
                       quote_eur_mwh=blocks[0][1] if len(blocks) == 1 else None,
                       pdbf_mwh=pre, pdvp_mwh=post, displayed_mwh=q, rounding_mwh=tol,
                       assignment_eur_mwh=px, da_eur_mwh=da[t], gross_eur=cash,
                       rounding_eur=abs(px) * tol if px is not None else None,
                       da_spread_eur=cash - sign * q * da[t] if cash is not None else None,
                       price_matches=expected, restricted=not simple,
                       schedule_check=schedule_check(t, unit, changes, security, before, after) if q else None)
            info = market[side, t]
            if (simple and len(blocks) == 1 and blocks[0][2] == "Mercado" and blocks[0][1] is not None
                    and info["status"] == "checked" and offered <= 5. + EPS):
                # Include recorded zero awards. Do not select the cohort on price or allocation.
                row.update(estimate(side, blocks[0][1], offered, info["reported_mean"], info, red, pre))
            yield row


def inspect(job):
    day, path, sha, published, da = job
    raw = path.read_bytes()
    if digest(raw) != sha:
        raise ValueError(f"{day} I90 archive changed after audit")
    stamps = local_day(day)
    with ZipFile(BytesIO(raw)) as archive:
        def read(k):
            return read_table(archive, day, k)

        qty, prices = read(3), read(9)
        lookup = unit_prices(prices, table_layout(day, 9, prices, len(stamps))[0])
        moves, security, changes = assignments(qty, table_layout(day, 3, qty, len(stamps))[0], lookup)
        before, bilateral = pdbf(day, read(26))
        after = storage_schedule(day, read(1), "PDVP")
        flags = limits(day, read(34)) | security | bilateral
        market, ledger = {}, []
        for side, (qk, pk, _) in SIDES.items():
            book = join_book(day, side, read(qk), read(pk))
            opposite = "down" if side == "up" else "up"
            for t, stamp in enumerate(stamps):
                totals, curves = price_depth(moves.get((side, t), ()), side, t, book, flags)
                check = market_check(totals, published[side, t], bool(moves.get((opposite, t))))
                if check["status"] != "checked":
                    curves = {k: [] for k in curves}
                market[side, t] = dict(date=str(day), side=side, delivery_utc=stamp.isoformat(),
                                       da_eur_mwh=da[t], **curves, **check,
                                       **{k: totals[k] for k in (
                                           "displayed_mwh", "ordinary_mwh", "exceptional_mwh", "unpriced_mwh",
                                           "ordinary_entries", "missing_entries", "simple_entries",
                                           "verified_entries", "simple_mismatches", "rounding_mwh")})
            tie_offers(side, book, market)
            ledger.extend(storage_rows(day, side, book, changes, security, flags, before, after, market, da))
    return list(market.values()), ledger


def da_prices(path):
    prices = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for r in csv.DictReader(stream):
            d = date.fromisoformat(r["delivery_date"])
            if r["market"] != "DA" or not START <= d <= END:
                continue
            t = datetime.fromisoformat(r["delivery_utc"])
            px = number(r["price_eur_mwh"])
            if (t.utcoffset() is None or t.astimezone(MADRID).date() != d or r["status"] != "cleared"
                    or float(r["duration_minutes"]) != 15 or t in prices or px is None):
                raise ValueError(f"{d} unverified day-ahead price")
            prices[t] = px
    return prices


def inputs(directory, audit, i90, auctions):
    report = json.loads((audit / "audit.json").read_bytes())
    raw = (audit / "coverage.csv").read_bytes()
    if (digest(raw) != report["outputs_sha256"]["coverage.csv"]
            or report["start"] != str(START) or report["end"] != str(END)):
        raise ValueError("Mismatched archive audit")
    coverage = [r for r in csv.DictReader(StringIO(raw.decode())) if r["archive_present"] == "True"]
    archives = archive_paths(i90, directory / "i90-extra")
    days = [date.fromisoformat(r["date"]) for r in coverage]
    if len(days) != report["full"]["archives"] or len(days) < 325 or days != sorted(archives):
        raise ValueError("Re-audit the complete I90 archive first")
    reported, sources = load_indicators(directory)
    prices = da_prices(auctions)
    jobs = []
    for day, meta in zip(days, coverage, strict=True):
        times = local_day(day)
        system = {(s, i): reported.get((t, s), {}) for i, t in enumerate(times) for s in SIGN}
        jobs.append((day, archives[day], meta["sha256"], system, [prices[t] for t in times]))
    return jobs, sources, report


def system_totals(records):
    totals = Counter()
    for r in records:
        totals[r["status"]] += 1
        for key in ("ordinary_entries", "missing_entries", "simple_entries", "verified_entries",
                    "simple_mismatches", "displayed_mwh", "ordinary_mwh", "exceptional_mwh", "unpriced_mwh"):
            totals[key] += r[key]
        if r["reported_mwh"] is not None:
            totals["system_observations"] += 1
            totals["system_mwh"] += r["reported_mwh"]
            totals["matched_volume"] += int(bool(r["volume_consistent"]))
            if r["computed_mean"] is not None:
                totals["mean_within_cent"] += int(abs(r["computed_mean"] - r["reported_mean"]) <= .01 + EPS)
        if r["status"] == "checked":
            size = sum(q for _, q in r["curve"])
            for mw in (1, 5, 20, 40):
                totals[f"depth_{mw}mw"] += int(size + EPS >= mw / 4)
    return dict(totals)


def storage_totals(rows):
    active = [r for r in rows if r["displayed_mwh"]]
    valued = [r for r in active if r["gross_eur"] is not None]
    return dict(offer_days=len({r["date"] for r in rows if r["blocks"]}),
                awards=len(active), award_days=len({r["date"] for r in active}),
                first=min((r["date"] for r in active), default=None), last=max((r["date"] for r in active), default=None),
                priced_mwh=sum(r["displayed_mwh"] for r in valued),
                unpriced_mwh=sum(r["displayed_mwh"] for r in active if r["gross_eur"] is None),
                gross_eur=sum(r["gross_eur"] for r in valued), rounding_eur=sum(r["rounding_eur"] for r in valued),
                da_spread_eur=sum(r["da_spread_eur"] for r in valued),
                price_matches=sum(r["price_matches"] is True for r in active),
                price_mismatches=sum(r["price_matches"] is False for r in active),
                programs=dict(Counter(r["schedule_check"] for r in active)))


def replay(rows):
    counts = Counter()
    days = set()
    for r in rows:
        if "depth" not in r:
            continue
        days.add(r["date"])
        q = r["displayed_mwh"]
        sign = SIGN[r["side"]]
        counts["offers"] += 1
        counts["actual_mwh"] += q
        counts["actual_gross_eur"] += r["gross_eur"]
        counts["actual_da_spread_eur"] += r["da_spread_eur"]
        counts["active"] += int(q > 0)
        counts["partial"] += int(0 < q < r["power_mw"] / 4 - r["rounding_mwh"] - EPS)
        counts["no_program_for_reduction"] += int(r["action"] == "reduce" and r["pdbf_mwh"] is None)
        for key in SERIES:
            assigned = r[key]
            error = assigned - q
            delta = sign * assigned * r["quote_eur_mwh"] - r["gross_eur"]
            counts[key + "_matches"] += int(abs(error) <= r["rounding_mwh"] + EPS)
            counts[key + "_false_positive"] += int(q == 0 and assigned > EPS)
            counts[key + "_miss"] += int(q > 0 and assigned <= EPS)
            counts[key + "_abs_error_mwh"] += abs(error)
            counts[key + "_abs_error_eur"] += abs(delta)
            counts[key + "_bias_eur"] += delta
            counts[key + "_spread_bias_eur"] += delta - sign * error * r["da_eur_mwh"]
            counts[key + "_abs_spread_error_eur"] += abs(delta - sign * error * r["da_eur_mwh"])
    return dict(days=len(days), start=min(days, default=None), end=max(days, default=None), **counts)


def compare(records, ledger):
    return dict(system={s: system_totals(r for r in records if r["side"] == s) for s in SIGN},
                storage=storage_totals(ledger),
                ordinary=storage_totals([r for r in ledger if r["codes"] in ("", "ECO")]),
                special=storage_totals([r for r in ledger if r["codes"] not in ("", "ECO")]),
                by_side={s: storage_totals([r for r in ledger if r["side"] == s]) for s in SIGN},
                replay=replay(ledger),
                replay_by_side={s: replay([r for r in ledger if r["side"] == s]) for s in SIGN})


def run(directory, audit, i90, auctions, output, workers):
    if output.exists():
        raise FileExistsError("Use a new report directory")
    started = perf_counter()
    jobs, sources, report = inputs(directory, audit, i90, auctions)
    control = {str(d) for d in load_control(PARENT)}
    records, ledger = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for period, bids in pool.map(inspect, jobs):
            records.extend(period)
            ledger.extend(bids)
    full = compare(records, ledger)
    counts = full["system"]
    expected = report["full"]
    if (len(records) != expected["quarters"] * 2
            or sum(r["ordinary_entries"] for r in counts.values()) != expected["p2_nonzero_entries"]
            or sum(r["missing_entries"] for r in counts.values()) != expected["p2_unpriced_entries"]
            or any(abs(counts[s]["ordinary_mwh"] - expected[f"p2_{s}_mwh"]) > .01 for s in SIGN)):
        raise ValueError("Phase 2 results do not reconcile with archive")
    paired = [r for r in records if r["date"] in control]
    months = sorted({r["date"][:7] for r in records})
    monthly = [dict(month=m, **replay([r for r in ledger if r["date"].startswith(m)])) for m in months]
    summary = dict(
        scope="Public PDBF phase 2 offers and outcomes only. No simulated portfolio awards.",
        start=str(jobs[0][0]), end=str(jobs[-1][0]), days=len(jobs), paired_days=len({r["date"] for r in paired}),
        full=full, paired=compare(paired, [r for r in ledger if r["date"] in control]),
        series=sources, audit_sha256=digest((audit / "audit.json").read_bytes()),
        auctions_sha256=digest(auctions.read_bytes()),
        code_sha256={f: digest(Path(__file__).with_name(f).read_bytes())
                     for f in (Path(__file__).name, "phase2_capture.py", "mfrr_scheduled_evidence.py",
                               "balancing_public_capture.py", "balancing_archive_audit.py")},
        outputs_sha256={})
    output.mkdir(parents=True, exist_ok=False)
    for r in records:
        for key in ("curve", "regular_curve", "ordinary_curve", "ties"):
            r[key] = json.dumps(r[key], allow_nan=False, separators=(",", ":"))
    for name, rows in (("quarterly.csv", records), ("storage.csv", ledger), ("monthly.csv", monthly)):
        payload = export(rows)
        (output / name).write_bytes(payload)
        summary["outputs_sha256"][name] = digest(payload)
    summary["runtime_seconds"] = perf_counter() - started
    (output / "evidence.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(jobs)} I90 days, {full['storage']['awards']} storage awards. See {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=STUDY)
    parser.add_argument("--audit", type=Path, default=STUDY / "archive-v3")
    parser.add_argument("--i90", type=Path, default=ROOT / "i90")
    parser.add_argument("--auctions", type=Path, default=AUCTIONS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.directory, args.audit, args.i90, args.auctions, args.output, args.workers)
