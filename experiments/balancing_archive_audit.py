"""Audit REE evidence for extra Spanish market actions. All records here are ex post."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timedelta, timezone
from io import BytesIO, StringIO
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
from zoneinfo import ZoneInfo


ROOT = Path("runs/afrr_annual_backfill")
PARENT = ROOT / "report-volume-bids-earlier-cutoff-v1"
START, END = date(2025, 11, 1), date(2026, 10, 31)
MADRID = ZoneInfo("Europe/Madrid")
MONTHS = "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split()
DIRECTION = {"Subir": "up", "Bajar": "down"}
SIGN = {"up": 1, "down": -1}
FIELDS = {
    3: ("Redespacho", "Sentido", "Unidad de Programación", "Tipo Oferta", "Tipo cálculo", "Tipo Restricción"),
    5: ("Sentido", "Participante del Mercado", "Tipo Oferta"),
    7: ("Sentido", "Unidad de Programación", "Tipo Oferta", "Redespacho"),
    9: ("Redespacho", "Sentido", "Unidad de Programación", "Tipo Oferta", "Tipo cálculo"),
    15: ("Sentido", "Unidad de Programación", "Bloque", "Tipo Oferta", "Divisibilidad"),
    28: ("Sentido", "Participante del Mercado", "Tipo Oferta"),
    30: ("Redespacho", "Sentido", "Tipo QH"),
    37: ("Sentido", "Participante del Mercado"),
    38: ("Sentido", "Participante del Mercado", "Bloque"),
}
UNITS = {3: "MWh", 5: "MW", 7: "MWh", 9: "€/MWh", 28: "MW",
         30: "Precio Marginal Cuartohorario €/MWh", 37: "MWh"}
PHASE2 = {"ECO", "ECOCB"}
CANDIDATE = "skip_ida1_with_book_bids"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def number(value):
    """Spanish grouping and decimal separators. Blank means unreported."""
    if not value.strip():
        return None
    x = float(value.replace(".", "").replace(",", ".") if "," in value else value)
    if not math.isfinite(x):
        raise ValueError("Nonfinite I90 value")
    return x


def local_day(day):
    def midnight(d):
        return datetime.combine(d, datetime.min.time(), MADRID).astimezone(timezone.utc)

    start = midnight(day)
    count = int((midnight(day + timedelta(days=1)) - start).total_seconds() // 900)
    return [start + timedelta(minutes=15 * i) for i in range(count)]


def report_date(label):
    d, m, y = label.lower().split("-")
    month = next(i for i, name in enumerate(MONTHS, 1) if m in (name, name[:3]))
    return date(int(y), month, int(d))


def read_table(archive, day, table):
    name = f"I90DIA{table:02d}_{day:%Y%m%d}.csv"
    if archive.namelist().count(name) != 1 or archive.getinfo(name).file_size > 16_000_000:
        raise ValueError(f"{day} missing, duplicate or oversized {name}")
    raw = archive.read(name)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252")
    return list(csv.reader(text.splitlines(), delimiter=";"))


def table_layout(day, table, rows, n):
    """Return column offset and explicit zero-based product indices, preserving sparse tables."""
    prefix = FIELDS[table]
    start = len(prefix)
    if len(rows) < 4 or tuple(rows[2][:start]) != prefix:
        raise ValueError(f"{day} I90DIA{table:02d} invalid schema")
    paired = table in (15, 38)
    if rows[2][start] == ("Indicadores" if paired else "Cuarto de Hora del dia"):
        start += 1
    if table == 37:
        if rows[2][start] != "Total":
            raise ValueError(f"{day} missing activation total")
        start += 1
    headings, dates, units = (rows[1], rows[0], rows[2]) if paired else (rows[2], rows[1], rows[0])
    products = [int(x) - 1 for x in headings[start:]]
    labels = products[::2] if paired else products
    keys = labels
    if n == 92:
        # I90 retains the civil clock on the short day. 03:00 is label 13,
        # the ninth physical quarter. Sparse tables may omit other quarters.
        grid = local_day(day)
        positions = {t.hour * 4 + t.minute // 15: i
                     for i, t in enumerate(stamp.astimezone(MADRID) for stamp in grid)}
        if len(grid) != n or any(x not in positions for x in labels):
            raise ValueError(f"{day} invalid short-day product")
        keys = [positions[x] for x in labels]
    expected = ["MW", "€/MWh"] * len(keys) if paired else [UNITS[table]] * len(keys)
    if (not keys or keys != sorted(set(keys)) or keys[0] < 0 or keys[-1] >= n
            or (table not in (30, 38) and len(keys) != n)
            or (paired and products[1::2] != labels)
            or units[start:] != expected or len(dates) != len(headings)
            or any(report_date(x) != day for x in set(dates[start:]))
            or any(len(row) != len(headings) for row in rows[3:])):
        raise ValueError(f"{day} I90DIA{table:02d} invalid date, unit, period or width")
    return start, keys


def scheduled_prices(rows, start, keys):
    """A missing scheduled price is unknown, even if a direct price was published."""
    selected = [r for r in rows[3:] if r[0] == "TERPRO"]
    if len(selected) != 1 or selected[0][1] != "No aplica":
        raise ValueError("Expected one non-directional scheduled price row")
    return {i: number(value) for i, value in zip(keys, selected[0][start:], strict=True)}


def redispatch(rows, vol_start, prices, price_start):
    """Match ordinary phase 2 volumes and reported unit prices by identity, not row order."""
    lookup = {}
    seen = set()
    for r in prices[3:]:
        if r[0] in PHASE2:
            key = tuple(r[:5])
            if key in lookup:
                raise ValueError("Duplicate phase 2 price row")
            lookup[key] = r[price_start:]
    metrics = Counter()
    for row in rows[3:]:
        if row[0] not in PHASE2:
            continue
        key = tuple(row[:5])
        if key in seen:
            raise ValueError("Duplicate phase 2 allocation row")
        seen.add(key)
        side = DIRECTION[row[1]]
        for i, value in enumerate(row[vol_start:]):
            if not value or not value.strip("0.,- "):
                continue
            volume = number(value) * SIGN[side]
            if volume < 0:
                raise ValueError("Inconsistent phase 2 assignment direction")
            price = number(lookup[key][i]) if key in lookup else None
            metrics[f"p2_{side}_mwh"] += volume
            metrics["p2_nonzero_entries"] += 1
            if price is None:
                metrics["p2_unpriced_entries"] += 1
                metrics["p2_unpriced_mwh"] += volume
    return metrics


def allocations(rows, start, market):
    """Only scheduled mFRR. Neither direct calls nor cross-border flows are local TERPRO."""
    assigned = {}
    for r in rows[3:]:
        if market == "mfrr" and r[3] != "TERPRO":
            continue
        side = DIRECTION[r[0]]
        key = (side, r[1], r[2] if market == "mfrr" else "")
        if key in assigned or not r[1]:
            raise ValueError(f"Invalid {market} unit identity")
        sign = SIGN[side] if market == "mfrr" else 1
        data = {}
        for i, raw in enumerate(r[start:]):
            if not raw:
                raise ValueError(f"Blank {market} provider allocation")
            if raw.strip("0.,- "):
                qty = sign * number(raw)
                if qty < 0:
                    raise ValueError(f"Inconsistent {market} direction")
                data[i] = qty
        assigned[key] = data
    return assigned


def capacity_history(archive, day, n):
    """Conservative provider exclusion, including both directions and any reported transfer."""
    initial = defaultdict(set)
    changed = set()
    for k in (5, 28):
        rows = read_table(archive, day, k)
        if k == 28 and rows == [["No se han obtenido datos"]]:
            continue
        start, _ = table_layout(day, k, rows, n)
        for r in rows[3:]:
            if not r[1] or r[0] not in DIRECTION or (k == 5 and r[2] != "6"):
                raise ValueError(f"{day} invalid capacity identity")
            for t, value in enumerate(r[start:]):
                if k == 5 and (not value or number(value) < 0):
                    raise ValueError(f"{day} invalid capacity award")
                if number(value):
                    if k == 5:
                        initial[r[1]].add(t)
                    else:
                        changed.add(r[1])
    return initial, changed


def unit_screen(rows, start, periods, market, prices, assigned, metrics, reserve=None):
    """Necessary price screen on published blocks. Never infer a battery fill from this test."""
    seen = set()
    offered = defaultdict(float)
    eligible = defaultdict(float)
    strict = defaultdict(float)
    blocks = Counter()
    covered = set(periods)
    metrics[f"{market}_offer_periods"] = len(covered)
    for row in rows[3:]:
        side = DIRECTION[row[0]]
        unit = (side, row[1], row[3] if market == "mfrr" else "")
        if market == "mfrr" and row[4] not in ("Divisible", "Indivisible"):
            raise ValueError("Unknown mFRR divisibility")
        key = (unit, row[2], row[4] if market == "mfrr" else "")
        if key in seen or not row[1] or not row[2]:
            raise ValueError(f"Duplicate or missing {market} offer identity")
        seen.add(key)
        for t, pos in zip(periods, range(start, len(row), 2), strict=True):
            value = row[pos]
            if not value or not value.strip("0.,- "):
                continue
            power = number(value) * (SIGN[side] if market == "mfrr" else 1)
            if power < 0:
                raise ValueError(f"Inconsistent {market} offer direction")
            metrics[f"{market}_offer_quarters"] += 1
            offer = number(row[pos + 1])
            if offer is None:
                metrics[f"{market}_unpriced_offers"] += 1
                continue
            offered[unit, t] += power / 4
            price = prices.get((side, t))
            # Some displayed offers have one decimal. Allow up to 5 cents plus half a price tick.
            if price is not None and SIGN[side] * (price - offer) >= -.0550001:
                eligible[unit, t] += power / 4
                blocks[unit, t] += 1
                if SIGN[side] * (price - offer) >= 1. - 1e-8:
                    strict[unit, t] += power / 4
    for unit, volumes in assigned.items():
        side = unit[0]
        for t, volume in volumes.items():
            metrics[f"{market}_active_entries"] += 1
            if t not in covered:
                metrics[f"{market}_outside_offer_periods"] += 1
                continue
            if reserve is not None and t > 0 and offered.get((unit, t), 0.) > 0:
                # The previous day's last award is unknown for the first quarter.
                initial, changed = reserve
                provider = unit[1]
                awards = initial.get(provider, set())
                if provider not in changed and not awards.intersection((t - 1, t)):
                    metrics[f"afrr_outside_award_{side}_mwh"] += volume
                    metrics["afrr_outside_award_entries"] += 1
                    if not awards:
                        metrics["afrr_no_award_day_mwh"] += volume
            if prices.get((side, t)) is None:
                metrics[f"{market}_missing_price_entries"] += 1
                continue
            # 0.05 MWh for the displayed allocation, plus 0.05 MW per offered block.
            if offered.get((unit, t), 0.) == 0:
                metrics[f"{market}_without_offer_entries"] += 1
            if volume > eligible.get((unit, t), 0.) + .050001 + .0125 * blocks[unit, t]:
                metrics[f"{market}_beyond_screen_entries"] += 1
    for (unit, t), energy in eligible.items():
        if energy >= .25:
            metrics[f"{market}_eligible_entries"] += 1
            if not assigned.get(unit, {}).get(t):
                metrics[f"{market}_zero_entries"] += 1
    for (unit, t), energy in strict.items():
        if energy >= .25:
            metrics[f"{market}_strict_entries"] += 1
            if not assigned.get(unit, {}).get(t):
                metrics[f"{market}_strict_zero_entries"] += 1


def check_system(assigned, market, prices, tape, metrics):
    totals = defaultdict(float)
    for (side, _, _), series in assigned.items():
        for i, qty in series.items():
            totals[side, i] += qty
    for t, row in enumerate(tape):
        for side in SIGN:
            volume = totals[side, t]
            observed = row[f"mfrr_scheduled_{side}_mwh" if market == "mfrr" else f"afrr_activation_{side}_mwh"]
            metrics[f"{market}_{side}_mwh"] += volume
            if observed is None:
                metrics[f"{market}_blank_system_volume"] += 1
                if volume > .05:
                    metrics[f"{market}_positive_when_blank"] += 1
                continue
            metrics[f"{market}_compared_volumes"] += 1
            if abs(observed - volume) > .050001:
                metrics[f"{market}_volume_delta_over_005"] += 1
            metrics[f"{market}_absolute_delta_mwh"] += abs(observed - volume)
            if market == "mfrr" and observed > 0:
                rate = row[f"mfrr_scheduled_{side}_price"]
                if rate is not None and prices[side, t] is not None:
                    metrics["mfrr_comparable_prices"] += 1
                    if abs(rate - prices[side, t]) > .005001:
                        metrics["mfrr_price_differences"] += 1
                        metrics["mfrr_zero_rate_differences"] += int(rate == 0)
                        metrics["mfrr_price_abs_cash_difference"] += abs(rate - prices[side, t]) * volume
                        other = "down" if side == "up" else "up"
                        opposite = row[f"mfrr_scheduled_{other}_price"]
                        if opposite is not None and abs(opposite - prices[side, t]) <= .005001:
                            metrics["mfrr_opposite_matches"] += 1
                        if totals[other, t] > 0:
                            metrics["mfrr_two_sided_differences"] += 1


def inspect(job):
    archive, day, tape = job
    receipt = json.loads(archive.with_suffix(".json").read_bytes())
    raw = archive.read_bytes()
    if (receipt["archive_id"], receipt["delivery_date"], receipt["sha256"]) != (34, day.isoformat(), digest(raw)):
        raise ValueError(f"{day} I90 checksum or identity mismatch")
    received = datetime.fromisoformat(receipt["received_at_utc"])
    if received.utcoffset() is None:
        raise ValueError(f"{day} missing archive receipt offset")
    n = len(tape)
    metrics = Counter()
    with ZipFile(BytesIO(raw)) as archive_file:
        def table(k):
            rows = read_table(archive_file, day, k)
            return rows, *table_layout(day, k, rows, n)

        meta = read_table(archive_file, day, 0)
        publication = report_date(meta[5][2])
        if report_date(meta[5][0]) != day or not day < publication <= received.astimezone(MADRID).date():
            raise ValueError(f"{day} invalid publication or receipt date")
        volumes, start, _ = table(3)
        amounts, offset, _ = table(9)
        metrics.update(redispatch(volumes, start, amounts, offset))
        marginal, first, keys = table(30)
        mapping = scheduled_prices(marginal, first, keys)
        metrics["mfrr_price_periods"] = sum(x is not None for x in mapping.values())
        for market, quantity, bids in (("mfrr", 7, 15), ("afrr", 37, 38)):
            prices = {(side, i): mapping.get(i) if market == "mfrr" else r[f"afrr_energy_{side}_price"]
                      for i, r in enumerate(tape) for side in SIGN}
            rows, offset, _ = table(quantity)
            assigned = allocations(rows, offset, market)
            check_system(assigned, market, prices, tape, metrics)
            offers, offset, periods = table(bids)
            reserve = capacity_history(archive_file, day, n) if market == "afrr" else None
            unit_screen(offers, offset, periods, market, prices, assigned, metrics, reserve)
    return dict(date=day.isoformat(), received_utc=received.astimezone(timezone.utc).isoformat(),
                publication_date=publication.isoformat(), publication_lag_days=(publication - day).days,
                sha256=receipt["sha256"], quarters=n, **metrics)


def load_tape(path):
    records = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            stamp = datetime.fromisoformat(row.pop("delivery_utc"))
            if stamp.utcoffset() is None or stamp in records:
                raise ValueError("Duplicate or naive delivery time")
            records[stamp] = {k: number(v) for k, v in row.items()}
    return records


def load_control(folder):
    """Match the two activation orders and their respective feasible hindsight schedules."""
    def read(name, policy=None):
        data = {}
        with (folder / name).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if policy and row["policy"] != policy:
                    continue
                key = date.fromisoformat(row["date"]), row["export_first"]
                if not START <= key[0] <= END or key[1] not in ("True", "False") or key in data:
                    raise ValueError(f"{name} invalid or duplicate control date")
                cash = [number(v) for k, v in row.items() if k.startswith("cash_")]
                net = number(row["net_eur" if policy else "feasible_eur"])
                if len(cash) != 9 or None in cash or abs(sum(cash) - net) > .02:
                    raise ValueError(f"{name} unreconciled cash")
                if policy and (row["fully_delivered"] != "True" or number(row["missed_mwh"]) > 1e-6):
                    raise ValueError("Unverified control delivery")
                if not policy and number(row["upper_eur"]) < net - .02:
                    raise ValueError("Invalid hindsight upper bound")
                data[key] = row
        return data

    control = read("daily.csv", CANDIDATE)
    reference = read("expanded-hindsight.csv")
    dates = {d for d, _ in control}
    if (len(dates) != 301 or set(control) != set(reference)
            or set(control) != {(d, order) for d in dates for order in ("False", "True")}):
        raise ValueError("Incomplete paired control or reference")
    for key in control:
        if number(control[key]["net_eur"]) > number(reference[key]["feasible_eur"]) + .02:
            raise ValueError("Control exceeds feasible hindsight")
        for field in ("opening_mwh", "closing_mwh", "net_eur"):
            if abs(number(control[key][field]) - number(control[key[0], "False"][field])) > 1e-6:
                raise ValueError("Activation orders differ for the frozen control")
    if abs(sum(number(control[d, "False"]["net_eur"]) for d in dates) - 1289399.10) > .01:
        raise ValueError("Frozen earlier-cutoff control did not reproduce")
    return {d: {k: number(control[d, "False"][k]) for k in ("net_eur", "opening_mwh", "closing_mwh")}
            for d in dates}


def export(rows):
    stream = StringIO()
    writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def archive_paths(*folders):
    paths = {}
    for folder in folders:
        for path in folder.glob("i90dia_????????.zip"):
            day = date.fromisoformat(path.stem[-8:])
            if START <= day <= END:
                if day in paths:
                    raise ValueError(f"Duplicate I90 capture for {day}")
                paths[day] = path
    return paths


def run(i90, folder, output, workers, supplements=()):
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a new report directory to preserve previous runs")
    tape = load_tape(folder / "audited-capacity-market.csv")
    control = load_control(folder)
    paths = archive_paths(i90, *supplements)
    days = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    jobs = [(paths[d], d, [tape[t] for t in local_day(d)]) for d in days if d in paths]
    if len(jobs) < 316:
        raise ValueError("Incomplete development input. Expected at least the original 316 I90 archives")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        verified = {date.fromisoformat(r["date"]): r for r in pool.map(inspect, jobs)}
    if set(verified) != set(paths).intersection(days):
        raise ValueError("Archive dates do not reconcile")
    metadata = {"date", "received_utc", "publication_date", "publication_lag_days", "sha256", "quarters"}
    fields = sorted(set().union(*(r.keys() for r in verified.values())) - metadata)

    def totals(subset):
        counts = {name: sum(verified[d].get(name, 0) for d in subset) for name in fields}
        return dict(archives=len(subset), paired=len(set(subset).intersection(control)),
                    quarters=sum(verified[d]["quarters"] for d in subset),
                    days_with_unpriced_phase2=sum(bool(verified[d].get("p2_unpriced_entries")) for d in subset),
                    **counts)

    daily, monthly = [], []
    for d in days:
        r = verified.get(d)
        row = dict(date=d.isoformat(), archive_present=r is not None, research_control=d in control,
                   **control.get(d, {}))
        if r:
            row.update({name: 0 for name in fields})
            row.update(r)
        daily.append(row)
    for month in sorted({str(d)[:7] for d in days}):
        monthly.append(dict(month=month, **totals([d for d in verified if str(d).startswith(month)])))
    report = {
        "scope": "Development archive only. No simulated battery awards or profit claims.",
        "start": str(START), "end": str(END), "control": CANDIDATE, "control_days": len(control),
        "inputs_sha256": {name: digest((folder / name).read_bytes())
                          for name in ("daily.csv", "expanded-hindsight.csv", "audited-capacity-market.csv")},
        "source_sha256": digest(Path(__file__).read_bytes()),
        "first_archive": str(min(verified)), "last_archive": str(max(verified)),
        "missing_between_archives": [str(d) for d in days if min(verified) < d < max(verified) and d not in verified],
        "publication_lag_range_days": [f(r["publication_lag_days"] for r in verified.values()) for f in (min, max)],
        "full": totals(verified), "matched": totals(sorted(set(verified).intersection(control))),
        "runtime_seconds": perf_counter() - started,
    }
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("coverage.csv", daily), ("monthly.csv", monthly)):
        payload = export(rows)
        (output / name).write_bytes(payload)
        report.setdefault("outputs_sha256", {})[name] = digest(payload)
    (output / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(verified)} daily archives, {report['full']['paired']} research-control dates. Report in {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--i90", type=Path, default=ROOT / "i90")
    parser.add_argument("--supplement", type=Path, action="append", default=[])
    parser.add_argument("--control", type=Path, default=PARENT)
    parser.add_argument("--output", type=Path, default=Path("runs/balancing-opportunity/archive-v1"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.i90, args.control, args.output, args.workers, args.supplement)
