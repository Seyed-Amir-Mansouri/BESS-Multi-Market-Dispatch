"""Reconstruct earlier Spanish intraday prices from completed OMIE rounds."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_validation import write_json
from bess_optimizer.fundamentals import fetch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import DOWNLOAD, atomic_write
from bess_optimizer.rolling_continuous import archive_days, read_tape
from experiments.auction_timing_carry import HISTORICAL_END


STEM = "precios_pibcic_ronda"
TRANSITION = pd.Timestamp("2026-09-22")
BUFFER = pd.Timedelta(minutes=5)
WINDOW = pd.Timedelta(hours=4)


def round_calendar(session):
    """Use the applicable normal-day Madrid-time schedule, skipping the transition file."""
    if session == TRANSITION or len(Market.IDA2.periods(session.date())) != 96:
        return None
    minutes, count, zero = (60, 24, 2) if session < TRANSITION else (15, 96, 5)
    closes = pd.date_range(session.tz_localize(MADRID) + pd.Timedelta(minutes=(1 - zero) * minutes),
                           periods=count, freq=f"{minutes}min").tz_convert("UTC")
    return pd.Series(closes, index=np.arange(1, count + 1)), minutes


def completed_rounds(session, raw):
    schedule = round_calendar(session)
    if schedule is None:
        return None
    close_by_round, interval = schedule
    parts = raw.split(b"\n", 1)[0].decode("latin-1").split(";")
    if len(parts) < 5 or parts[3] != session.strftime("%d/%m/%Y"):
        raise ValueError(f"{session:%Y-%m-%d}: mismatched round report date")
    _, issued = parts[1].split(":", 1)
    published = pd.Timestamp(datetime.strptime(issued.strip(), "%d/%m/%Y - %H:%M"), tz=MADRID).tz_convert("UTC")
    raw_table = pd.read_csv(BytesIO(raw), sep=";", encoding="latin-1", skiprows=2, decimal=",", thousands=".",
                            usecols=["Fecha", "Ronda", "Periodo", "MedioES"])
    raw_table = raw_table.dropna(subset=["Fecha"])
    if not raw_table["Ronda"].isin(close_by_round.index).all():
        raise ValueError(f"{session:%Y-%m-%d}: round index incompatible with the expected schedule")
    delivery = session + pd.Timedelta(days=1)
    cutoff = pd.Timestamp(Market.IDA2.auction_gate(delivery.date())).tz_convert("UTC") - BUFFER
    rows = raw_table.loc[raw_table["Fecha"].eq(delivery.strftime("%d/%m/%y"))].copy()
    rows["round_end_utc"] = rows["Ronda"].map(close_by_round)
    rows = rows.loc[rows["round_end_utc"].lt(cutoff) & rows["round_end_utc"].gt(cutoff - WINDOW)
                    & rows["round_end_utc"].le(published) & rows["MedioES"].ne(0.)]
    if rows.empty:
        return None
    timeline = pd.Series(Market.IDA2.eligible_periods(delivery.date()))
    if (rows.duplicated(["Ronda", "Periodo"]).any() or not rows["Periodo"].isin(timeline.index).all()
            or not np.isfinite(rows["MedioES"]).all()):
        raise ValueError(f"{session:%Y-%m-%d}: invalid round delivery or price")
    return pd.DataFrame({"date": delivery.strftime("%Y-%m-%d"), "delivery_utc": rows["Periodo"].map(timeline),
                         "round_end_utc": rows["round_end_utc"], "round_minutes": interval, "round_number": rows["Ronda"].astype(int),
                         "price_eur_mwh": rows["MedioES"], "cutoff_utc": cutoff, "archive_release_utc": published,
                         "source_sha256": sha256(raw).hexdigest()})


def get_rounds(session, cache, download):
    if round_calendar(session) is None:
        return None, "calendar transition"
    name = f"{STEM}_{session:%Y%m%d}.1"
    path = next((path / name for path in cache if (path / name).is_file()), None)
    if path is None and not download:
        return None, "missing archive"
    try:
        raw = path.read_bytes() if path else fetch(DOWNLOAD + "?" + urlencode({"filename": name, "parents": STEM}), cache[0] / name)
    except RuntimeError as error:
        return None, str(error)
    frame = completed_rounds(session, raw)
    return frame, "no eligible Spanish round prices" if frame is None else None


def compare_tape(rows, archives):
    """Compare a round with tape weighted means at that time and one round on either side."""
    errors = {-1: [], 0: [], 1: []}
    tested_days = set()
    by_day = dict(tuple(rows.groupby("date")))
    for path in archives:
        with ZipFile(path) as book:
            for trade_day, member in archive_days(book).items():
                day = trade_day + pd.Timedelta(days=1)
                label = day.strftime("%Y-%m-%d")
                if label not in by_day or label in tested_days:
                    continue
                tested_days.add(label)
                timeline = pd.DatetimeIndex(Market.IDA2.periods(day.date()))
                index = {stamp: t for t, stamp in enumerate(timeline)}
                tape, _ = read_tape(book, member, timeline)
                for row in by_day[label].itertuples(index=False):
                    trade = tape.get(index[row.delivery_utc])
                    if trade is None:
                        continue
                    stamps, prices, mw = trade
                    step = pd.Timedelta(minutes=row.round_minutes)
                    for shift, values in errors.items():
                        close = row.round_end_utc + step * shift
                        i, j = np.searchsorted(stamps, [(close - step).value, close.value])
                        if i < j:
                            values.append(float(abs(np.average(prices[i:j], weights=mw[i:j]) - row.price_eur_mwh)))
    return {"overlapping_delivery_days": len(tested_days), "shifts": {str(key): {"observations": len(values),
            "median_abs_error_eur_mwh": float(np.median(values)) if values else None,
            "within_one_cent": int(np.count_nonzero(np.array(values) <= .010001))} for key, values in errors.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=pd.Timestamp, required=True)
    parser.add_argument("--end", type=pd.Timestamp, required=True)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--verify-trades", type=Path, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not pd.Timestamp("2026-03-01") <= args.start <= args.end <= pd.Timestamp(HISTORICAL_END):
        parser.error("The round comparison is limited to the historical research dates")
    sessions = pd.date_range(args.start - pd.Timedelta(days=1), args.end - pd.Timedelta(days=1))
    load = partial(get_rounds, cache=args.cache, download=args.download)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(load, sessions))
    available = [frame for frame, _ in results if frame is not None]
    if not available:
        raise ValueError("No earlier Spanish round observations found")
    rows = pd.concat(available, ignore_index=True).sort_values(["date", "delivery_utc", "round_end_utc"])
    atomic_write(args.output, rows.to_csv(index=False).encode())
    audit = {"period": [args.start.date().isoformat(), args.end.date().isoformat()], "days_with_rounds": len(available),
             "rows": len(rows), "uses_archived_trade_event_windows": True, "historical_live_receipt_verified": False,
             "excluded_dates": {(day + pd.Timedelta(days=1)).date().isoformat(): problem
                                for day, (_, problem) in zip(sessions, results, strict=True) if problem}}
    if args.verify_trades:
        audit["trade_comparison"] = compare_tape(rows, args.verify_trades)
        print(audit["trade_comparison"], flush=True)
    write_json(args.output.with_suffix(".json"), audit)
    print(f"Earlier price observations on {len(available)} of {len(sessions)} delivery days", flush=True)


if __name__ == "__main__":
    main()
