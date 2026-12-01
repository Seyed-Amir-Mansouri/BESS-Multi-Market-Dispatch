"""Extract point-in-time IDA1 curve signals for the following IDA2 gate."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from bess_optimizer.auction_curves import FIELDS
from bess_optimizer.auction_history import report_times
from bess_optimizer.fundamentals import fetch
from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import DOWNLOAD, atomic_write


LEAD = pd.Timedelta(minutes=5)
BANDS = (2., 8.)
FEATURES = ("pressure", "asymmetry_2", "asymmetry_8", "depth_2", "depth_8")


def curve_issue(raw, day):
    fields = raw.split(b"\n", 1)[0].decode("latin-1").split(";")
    if len(fields) < 4 or fields[3] != f"Mercado IDA 1 - {day:%d/%m/%Y}":
        raise ValueError(f"{day}: expected an OMIE IDA1 curve")
    prefix, issued_at = fields[1].split(":", 1)
    if prefix.strip() != "Fecha Emisión":
        raise ValueError(f"{day}: the curve issue timestamp is missing")
    issue = datetime.strptime(issued_at.strip(), "%d/%m/%Y - %H:%M").replace(tzinfo=MADRID)
    return pd.Timestamp(issue).tz_convert("UTC")


def curve_features(raw, day, cleared):
    """Use published IDA1 simple offers in Spain, or Iberia when coupled."""
    gate = pd.Timestamp(Market.IDA2.auction_gate(day)).tz_convert("UTC")
    open_at = pd.Timestamp(Market.IDA1.auction_gate(day)).tz_convert("UTC")
    issue = curve_issue(raw, day)
    report_issue = report_times(cleared["volume_report_issued_at"])
    if not open_at <= issue < gate - LEAD or not (report_issue.ge(open_at) & report_issue.lt(gate - LEAD)).all():
        return None
    timeline = pd.DatetimeIndex(Market.IDA1.eligible_periods(day).values())
    if len(timeline) != 96 or len(cleared) != len(timeline) or not cleared["status"].eq("cleared").all():
        return None
    cleared = cleared.set_index("delivery_utc").reindex(timeline)
    if not np.isfinite(cleared["price_eur_mwh"]).all():
        raise ValueError(f"{day}: missing IDA1 clearing price")
    periods = [f"H{i // 4 + 1}Q{i % 4 + 1}" for i in range(len(timeline))]
    clearing = pd.Series(cleared["price_eur_mwh"].to_numpy(), index=periods)
    offers = pd.read_csv(BytesIO(raw), encoding="latin-1", sep=";", header=None, names=FIELDS, skiprows=3,
                         usecols=["period", "date", "area", "side", "power", "price", "offered", "type"],
                         decimal=",", thousands=".").dropna(subset=["period"])
    offers = offers.loc[offers["offered"].eq("O") & offers["type"].eq("S") & offers["side"].isin(["C", "V"])]
    spanish = offers["area"].isin(["ES", "CAS"])
    separated = spanish.groupby(offers["period"]).transform("any")
    offers = offers.loc[spanish.where(separated, offers["area"].eq("MI"))].copy()
    if (set(offers["period"]) != set(periods) or not offers["date"].eq(day.strftime("%d/%m/%Y")).all()
            or not np.isfinite(offers[["price", "power"]].to_numpy()).all() or offers["power"].lt(0.).any()):
        raise ValueError(f"{day}: invalid IDA1 curve date, volume or quarter coverage")
    buy = offers["side"].eq("C")
    gap = (offers["price"] - offers["period"].map(clearing)).round(6)
    # Positive distance is the portion of the bid stack already priced to clear.
    marketable = gap.where(buy, -gap)
    signed_power = offers["power"].where(buy, -offers["power"])
    imbalance = signed_power.where(marketable.gt(0.), 0.).groupby(offers["period"]).sum().reindex(periods)
    measured = {}
    for band in BANDS:
        nearby = marketable.abs().le(band)
        depth = offers["power"].where(nearby, 0.).groupby(offers["period"]).sum().reindex(periods)
        skew = signed_power.where(nearby, 0.).groupby(offers["period"]).sum().reindex(periods)
        measured[f"asymmetry_{band:g}"] = (skew / (depth + 20.)).to_numpy()
        measured[f"depth_{band:g}"] = np.log1p(depth.to_numpy() / 20.)
        if band == max(BANDS):
            measured["pressure"] = np.clip(band * imbalance.to_numpy() / (depth.to_numpy() + 40.), -20., 20.)
    return pd.DataFrame({"delivery_utc": timeline, "date": day.isoformat(), "curve_issue_utc": issue,
                         "clearing_issue_utc": cleared["volume_report_issued_at"].to_numpy(),
                         "curve_sha256": sha256(raw).hexdigest(), **measured})


def collect_day(day, cleared, caches, download):
    name = f"curva_pibc_{day:%Y%m%d}1.1"
    path = next((cache / name for cache in caches if (cache / name).is_file()), None)
    if path is not None:
        raw = path.read_bytes()
    elif download:
        url = DOWNLOAD + "?" + urlencode({"filename": name, "parents": "curva_pibc"})
        try:
            raw = fetch(url, caches[0] / name)
        except RuntimeError as error:
            return None, str(error)
    else:
        return None, "no cached curve"
    frame = curve_features(raw, day, cleared)
    return frame, "unavailable before gate or irregular delivery day" if frame is None else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("start", "end"):
        parser.add_argument(f"--{field}", type=pd.Timestamp, required=True)
    for field in ("auctions", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--cache", type=Path, nargs="+", required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    if not pd.Timestamp("2026-03-01") <= args.start <= args.end <= pd.Timestamp("2026-11-29"):
        parser.error("The curve experiment covers only the historical research dates")
    cleared = pd.read_csv(args.auctions)
    cleared = cleared.loc[cleared["market"].eq(Market.IDA1)].copy()
    cleared["delivery_utc"] = pd.to_datetime(cleared["delivery_utc"], utc=True, format="mixed")
    by_day = dict(tuple(cleared.groupby("delivery_date")))
    dates = pd.date_range(args.start, args.end)
    tasks = [(stamp.date(), by_day.get(stamp.strftime("%Y-%m-%d"), cleared.iloc[:0])) for stamp in dates]
    collect = partial(collect_day, caches=args.cache, download=args.download)
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, (frame, problem) in zip(dates, pool.map(lambda job: collect(*job), tasks), strict=True):
            if frame is not None:
                rows.append(frame)
            else:
                print(f"{day:%Y-%m-%d}: {problem}", flush=True)
    if not rows:
        raise ValueError("No point-in-time IDA1 curves found")
    atomic_write(args.output, pd.concat(rows, ignore_index=True).to_csv(index=False).encode())
    print(f"Earlier IDA1 curves available on {len(rows)} of {len(dates)} days", flush=True)


if __name__ == "__main__":
    main()
