"""Backfill and audit settlement evidence for the historical Spanish aFRR replay."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time
from io import StringIO
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from xml.etree import ElementTree
from zipfile import BadZipFile

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import delivery_periods, fetch_archive, read_curves, value, verify_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID
from bess_optimizer.omie import atomic_write
from bess_optimizer.pilot.afrr_capture import RECEIVED, SUPPLY, archive_rows, observed_values
from bess_optimizer.pilot.fundamental_capture import now_utc
from bess_optimizer.reserve_activation import provider_profiles, system_profiles
from experiments.afrr_curve_receipts import books_before, capture as capture_curve
from experiments.annual_market_availability import ACTIVATIONS, curve_paths
from experiments.ree_afrr_i90 import capture_day, evidence_paths, read_day, read_provider_activation


START = date(2025, 11, 1)
END = date(2026, 10, 31)
OUTPUT = Path("runs/afrr_annual_backfill")
MARKET = Path("data/balancing.csv")
TRANSIENT_HTTP = {429, 500, 502, 503, 504}


def retry_transport(action, *args):
    for delay in (1, 3, 0):
        try:
            return action(*args)
        except HTTPError as error:
            if not delay or error.code not in TRANSIENT_HTTP:
                raise
        except (TimeoutError, URLError):
            if not delay:
                raise
        sleep(delay)


def fetch_day(day, output, token, existing_curves):
    status = {"date": day.isoformat()}
    if day.isoformat() in existing_curves:
        status["curve_capture"] = "cached"
    else:
        try:
            capture_curve(day, output / "curves", token, fetch=lambda *args: retry_transport(fetch_archive, *args))
            status["curve_capture"] = "downloaded"
        except (OSError, ValueError) as error:
            status["curve_capture"] = f"{type(error).__name__}: {error}"
    try:
        cached = evidence_paths(day, output / "i90")[1].is_file()
        retry_transport(capture_day, day, output / "i90", token)
        status["i90_capture"] = "cached" if cached else "downloaded"
    except (OSError, ValueError, BadZipFile) as error:
        status["i90_capture"] = f"{type(error).__name__}: {error}"
    return status


def parse_total_award(day, raw):
    report = ElementTree.fromstring(raw)
    series = report.find("{*}SeriesTemporales")
    if (report.tag.rsplit("}", 1)[-1] != "TotalAsigSec"
            or value(report, "IdentificacionMensaje") != f"totalasigsec_{day:%Y%m%d}"
            or series is None or value(series, "UnidadMedida") != "MAW"):
        raise ValueError(f"{day}: expected an original REE system capacity result")
    period = series.find("{*}Periodo")
    if period is None or value(period, "Resolucion") != "PT15M":
        raise ValueError(f"{day}: expected a quarter-hour capacity result period")
    timeline = delivery_periods(day)
    start, end = map(pd.Timestamp, value(period, "IntervaloTiempo").split("/"))
    issued = pd.Timestamp(value(report, "FechaHoraMensaje"))
    if (start != timeline[0] or end != timeline[-1] + pd.Timedelta(minutes=15)
            or issued.tzinfo is None or issued > start):
        raise ValueError(f"{day}: incorrect capacity result horizon or issue time")
    rows = [(int(value(entry, "Pos")), float(value(entry, "CtdSub")), float(value(entry, "CtdBaj")))
            for entry in period.findall("{*}Intervalo")]
    if [row[0] for row in rows] != list(range(1, len(timeline) + 1)):
        raise ValueError(f"{day}: missing or duplicate capacity result quarters")
    awards = pd.DataFrame([row[1:] for row in rows], index=timeline, columns=SUPPLY)
    if not np.isfinite(awards.to_numpy()).all() or awards.lt(0.).any().any():
        raise ValueError(f"{day}: invalid awarded capacity")
    return awards, issued


def total_award_paths(day, archive):
    path = archive / "total-awards" / f"totalasigsec_{day:%Y%m%d}.xml"
    return path, path.with_suffix(".json")


def read_total_award(day, archive):
    path, receipt = total_award_paths(day, archive)
    record = json.loads(receipt.read_bytes())
    if record["delivery_date"] != day.isoformat() or record["sha256"] != fingerprint(path):
        raise ValueError(f"{day}: archived capacity result does not match its receipt")
    return parse_total_award(day, path.read_bytes())[0]


def capture_total_award(day, archive, token, curve_path):
    path, receipt = total_award_paths(day, archive)
    if receipt.is_file():
        read_total_award(day, archive)
        return "cached"
    catalog = curve_path.with_name("catalog.json") if curve_path else None
    if catalog is not None and catalog.is_file():
        listed = json.loads(catalog.read_bytes())
    else:
        clock = datetime.combine(day, time(23, 59, 59), MADRID)
        query = urlencode({"date": clock.isoformat(), "locale": "es"})
        listed = json.loads(retry_transport(fetch_archive, f"/archives?{query}", token))
    urls = [item["download"]["url"] for item in listed["archives"] if item["name"] == "totalasigsec"]
    if len(urls) != 1:
        return "no unique REE capacity result"
    raw = retry_transport(fetch_archive, urls[0], token)
    _, issued = parse_total_award(day, raw)
    atomic_write(path, raw)
    write_json(receipt, {"delivery_date": day.isoformat(), "source": urls[0], "sha256": fingerprint(path),
                         "issued_at": issued.isoformat(), "received_at": now_utc().isoformat()})
    return "downloaded"


def read_market(path):
    market = pd.read_csv(path)
    market["delivery_utc"] = pd.to_datetime(market.delivery_utc, utc=True, format="mixed")
    market = market.set_index("delivery_utc")
    if not market.index.is_unique or market.index.hasnans:
        raise ValueError(f"{path}: expected unique dated aFRR market observations")
    return market


def historical_curves(directory, start, end):
    receipts = books_before(directory, start, end, now_utc())
    return curve_paths() | {day.isoformat(): path for day, path in receipts.items()}


def refill_market(market_path, activation_path, archive, output):
    snapshot = now_utc()
    rows, evidence = archive_rows(archive, START, END, snapshot, snapshot)
    if rows.empty:
        raise ValueError("The historical indicator archive contains no verified aFRR observations")
    recorded = observed_values(rows).groupby(level="delivery_utc").tail(1).droplevel(RECEIVED)
    products = {}
    for name, source in (("market", market_path), ("activation", activation_path)):
        original = read_market(source)
        combined = original.combine_first(recorded)
        derived = output / f"{name}-filled.csv"
        atomic_write(derived, combined.reset_index().to_csv(index=False).encode())
        products[name] = {"source_sha256": fingerprint(source), "derived_sha256": fingerprint(derived),
                          "added_values": int(combined.notna().sum().sum() - original.notna().sum().sum())}
    write_json(output / "refill-evidence.json", {"products": products, "receipts": evidence,
                   "scope": "Fill missing historical settlement observations only; never use receipts to imply original gate visibility."})
    return output / "market-filled.csv", output / "activation-filled.csv"


def provider_repairs(days, market, archive, output):
    frames = []
    for day in days:
        path = archive / "provider-closing" / f"{day}.xml"
        receipt = path.with_suffix(".json")
        if not receipt.is_file():
            continue
        record = json.loads(receipt.read_bytes())
        if record["delivery_date"] != day.isoformat() or record["sha256"] != fingerprint(path):
            raise ValueError(f"{day}: archived provider closing does not match its receipt")
        closing, _ = read_provider_activation(day, archive / "i90", path)
        frames.append(closing.assign(date=day.isoformat()))
    if not frames:
        return set()
    verified = pd.concat(frames, ignore_index=True)
    stamps = pd.DatetimeIndex(verified.delivery_utc.unique())
    directions = dict(zip(SUPPLY, ("up", "down"), strict=True))
    capacity = market.reindex(stamps)[list(SUPPLY)].rename(columns=directions).rename_axis("delivery_utc")
    capacity = capacity.reset_index().melt("delivery_utc", var_name="direction", value_name="public_award_mw")
    profiles, _, _ = provider_profiles(StringIO(verified.to_csv(index=False)), capacity)
    validated = verified.loc[verified.date.isin(profiles)].drop(columns="date")
    atomic_write(output / "provider-activation.csv", validated.to_csv(index=False).encode())
    return set(profiles)


def audit_day(day, curve_path, market, initial_award, activation_available, *, award_source="I90 initial award"):
    date_text = day.isoformat()
    timeline = delivery_periods(day)
    quarters = len(timeline)
    row = {"date": date_text, "quarters": quarters, "curve": str(curve_path or ""),
           "i90_initial_awards": award_source == "I90 initial award" and initial_award is not None,
           "activation_profile": activation_available,
           "published_matched_intervals": 0, "initial_matched_intervals": 0, "capacity_source": ""}
    if curve_path is None:
        return {**row, "capacity_status": "No capacity curve"}, None
    curve = read_curves(curve_path)
    if set(curve.date) != {date_text} or not curve.groupby("delivery_utc").direction.nunique().reindex(
            timeline, fill_value=0).eq(2).all():
        return {**row, "capacity_status": "Incomplete or wrong-date capacity curve"}, None

    daily = market.reindex(timeline)
    published = verify_curves(curve, daily)
    row["published_matched_intervals"] = int(published.matched.sum())
    if initial_award is not None:
        restored = daily.copy()
        restored[list(SUPPLY)] = initial_award[list(SUPPLY)]
        initial = verify_curves(curve, restored)
        row["initial_matched_intervals"] = int(initial.matched.sum())
        if initial.matched.all():
            return {**row, "capacity_status": "Verified", "capacity_source": award_source}, initial
    if published.matched.all():
        return {**row, "capacity_status": "Verified", "capacity_source": "Published award"}, published
    return {**row, "capacity_status": "Unreconciled capacity clearing"}, None


def run(start, end, output, market_path, activation_path, *, download, workers, archive=None, indicator_archive=None,
        download_totals=False):
    if not START <= start <= end <= END:
        raise ValueError(f"Select dates within the registered historical year {START} through {END}")
    days = pd.date_range(start, end).date
    output.mkdir(parents=True, exist_ok=True)
    archive = output if archive is None else archive
    received = archive / "curves"
    curves = historical_curves(received, start, end)
    if download or download_totals:
        token = os.environ.get("ESIOS_API_KEY")
        if not token:
            raise ValueError("Set ESIOS_API_KEY to download the historical evidence")
    if download:
        (archive / "i90").mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            captures = []
            for record in pool.map(lambda day: fetch_day(day, archive, token, curves), days):
                captures.append(record)
                if len(captures) % 30 == 0:
                    print(f"Checked archive downloads for {len(captures)}/{len(days)} dates", flush=True)
        atomic_write(output / "capture.csv", pd.DataFrame(captures).to_csv(index=False).encode())
        curves = historical_curves(received, start, end)
    if download_totals:
        missing = [day for day in days if not evidence_paths(day, archive / "i90")[1].is_file()]

        def capture_alternative(day):
            date_text = day.isoformat()
            try:
                result = capture_total_award(day, archive, token, curves.get(date_text))
            except (OSError, ValueError, ElementTree.ParseError) as error:
                result = f"{type(error).__name__}: {error}"
            return date_text, result

        with ThreadPoolExecutor(max_workers=workers) as pool:
            captures = list(pool.map(capture_alternative, missing))
        csv = pd.DataFrame(captures, columns=["date", "total_award_capture"]).to_csv(index=False)
        atomic_write(output / "total-award-capture.csv", csv.encode())

    if indicator_archive is not None:
        market_path, activation_path = refill_market(market_path, activation_path, indicator_archive, output)
    market = read_market(market_path)
    all_profiles, _, _ = system_profiles(activation_path, START, END)
    profiles = {day for day in all_profiles if start.isoformat() <= day <= end.isoformat()}
    provider_days = provider_repairs([day for day in days if day.isoformat() not in profiles], market, archive, output)
    profiles |= provider_days
    coverage, verified = [], []
    for day in days:
        initial = None
        source = "I90 initial award"
        if evidence_paths(day, archive / "i90")[1].is_file():
            initial = read_day(day, archive / "i90")
        elif total_award_paths(day, archive)[1].is_file():
            initial = read_total_award(day, archive)
            source = "REE original aggregate award"
        date_text = day.isoformat()
        row, clearing = audit_day(day, curves.get(date_text), market, initial, date_text in profiles, award_source=source)
        coverage.append(row)
        if clearing is not None:
            verified.append(clearing.assign(date=date_text, award_source=row["capacity_source"]))

    daily = pd.DataFrame(coverage)
    atomic_write(output / "coverage.csv", daily.to_csv(index=False).encode())
    clearing_columns = ["delivery_utc", "direction", "public_award_mw", "public_price_eur_mw",
                        "reconstructed_price_eur_mw", "matched", "check", "date", "award_source"]
    clears = pd.concat(verified, ignore_index=True) if verified else pd.DataFrame(columns=clearing_columns)
    atomic_write(output / "capacity-clears.csv", clears.to_csv(index=False).encode())
    capacity = daily.capacity_status.eq("Verified")
    joint = capacity & daily.activation_profile
    by_month = daily.assign(month=daily.date.str[:7], verified_capacity=capacity, verified_both=joint).groupby("month")
    monthly = by_month.agg(delivery_days=("date", "size"), capacity_days=("verified_capacity", "sum"),
                           activation_profile_days=("activation_profile", "sum"), joint_days=("verified_both", "sum"))
    atomic_write(output / "monthly-coverage.csv", monthly.to_csv().encode())
    summary = {"start": start.isoformat(), "end": end.isoformat(), "delivery_days": len(daily),
               "capacity_status": daily.capacity_status.value_counts().to_dict(),
               "capacity_source": daily.loc[capacity, "capacity_source"].value_counts().to_dict(),
               "verified_capacity_days": int(capacity.sum()), "activation_profile_days": len(profiles),
               "provider_activation_repairs": sorted(provider_days),
               "verified_capacity_and_activation_days": int(joint.sum()),
               "i90_initial_award_days": int(daily.i90_initial_awards.sum()),
               "evidence_scope": "Historical settlement and execution checks. Capture timestamps do not establish original gate visibility."}
    write_json(output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--end", type=date.fromisoformat, default=END)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, help="Use a separate directory for the raw curve and award receipts")
    parser.add_argument("--market", type=Path, default=MARKET)
    parser.add_argument("--activation", type=Path, default=ACTIVATIONS)
    parser.add_argument("--indicator-archive", type=Path, help="Fill missing values from verified historic indicator receipts")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--download-totals", action="store_true", help="Recover REE aggregate awards on dates missing I90")
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    print(run(args.start, args.end, args.output, args.market, args.activation,
              download=args.download, workers=args.workers, archive=args.archive,
              indicator_archive=args.indicator_archive, download_totals=args.download_totals))
