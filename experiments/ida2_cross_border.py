"""Reconstruct published IDA1 cross-border prices and capacity before IDA2."""

import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_history import confirmed_issues, gate_times
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID, Market
from bess_optimizer.omie import Source, _body, _decimal, _period, atomic_write, download


START = "2026-01-01"
END = "2026-11-29"
LEAD = pd.Timedelta(minutes=5)
STEMS = ("marginalpibc", "capacidad_inter_phf")
BORDERS = {2: "pt", 3: "fr"}
VOLUME_FIELDS = ("import_capacity", "import_used", "import_free", "export_capacity", "export_used", "export_free")
FEATURES = ("pt_price_difference", *(f"{country}_{field}" for country in BORDERS.values() for field in VOLUME_FIELDS))


def zonal_prices(raw, day):
    rows = []
    seen = set()
    calendar = Market.IDA1.eligible_periods(day)
    for row in _body(raw, b"MARGINALPIBC"):
        if len(row) != 6:
            raise ValueError(f"{day}: invalid IDA1 zonal price row")
        period = _period(row, day)
        if period in seen or period not in calendar:
            raise ValueError(f"{day}: invalid or duplicated IDA1 period")
        seen.add(period)
        pt, es = map(_decimal, row[4:6])
        rows.append((period, float(es), float(pt - es)))
    return pd.DataFrame(rows, columns=["period", "observed_es", "pt_price_difference"])


def capacity_report(raw, day):
    # The hour label is unambiguous on ordinary 96-quarter delivery days.
    calendar = Market.IDA1.eligible_periods(day)
    if len(calendar) != 96:
        return None, pd.DataFrame()
    lines = raw.decode("latin-1").splitlines()
    title = lines[0].split(";")
    if len(title) < 5 or datetime.strptime(title[3], "%d/%m/%Y").date() != day or not re.search(r"IDA .*1\s*$", title[4]):
        raise ValueError(f"{day}: unexpected IDA1 capacity report title")
    stamp = re.search(r"(\d{2}/\d{2}/\d{4})\s*-\s*(\d{2}:\d{2})", title[1])
    if stamp is None:
        raise ValueError(f"{day}: capacity report has no issue time")
    issued = pd.Timestamp(datetime.strptime(" ".join(stamp.groups()), "%d/%m/%Y %H:%M"), tz=MADRID).tz_convert("UTC")
    if not pd.Timestamp(Market.IDA1.auction_gate(day)) <= issued < pd.Timestamp(Market.IDA2.auction_gate(day)) - LEAD:
        return issued, pd.DataFrame()
    records = []
    for line in lines[1:]:
        fields = line.rstrip(";").split(";")
        if not fields[0] or fields[0] == "Periodo":
            continue
        if len(fields) != 9 or datetime.strptime(fields[1], "%d/%m/%Y").date() != day:
            raise ValueError(f"{day}: invalid capacity row")
        border = int(fields[2])
        if border not in BORDERS:
            continue
        tag = re.fullmatch(r"H(\d{1,2})Q([1-4])", fields[0])
        if not tag:
            raise ValueError(f"{day}: unrecognized delivery quarter {fields[0]}")
        hour, quarter = map(int, tag.groups())
        period = (hour - 1) * 4 + quarter
        if period not in calendar:
            raise ValueError(f"{day}: quarter outside delivery day")
        values = [float(_decimal(field.replace(".", "").replace(",", "."))) for field in fields[3:]]
        records.append((period, BORDERS[border], *values))
    panel = pd.DataFrame(records, columns=["period", "border", *VOLUME_FIELDS])
    if panel.empty:
        return issued, pd.DataFrame()
    data = panel.pivot(index="period", columns="border", values=list(VOLUME_FIELDS))
    data.columns = [f"{border}_{metric}" for metric, border in data.columns]
    return issued, data.reset_index()


def input_rows(auctions):
    cols = ("period", "date", "delivery_utc", "price_eur_mwh", "volume_report_issued_at")
    subset = auctions.loc[auctions["market"].eq(Market.IDA1) & auctions["status"].eq("cleared")
                          & auctions["duration_minutes"].eq(15)].copy()
    subset["date"] = pd.to_datetime(subset["delivery_date"])
    subset["delivery_utc"] = pd.to_datetime(subset["delivery_utc"], utc=True, format="mixed")
    subset["price_issue_utc"] = confirmed_issues(subset["volume_report_issued_at"], gate_times(subset["date"], Market.IDA1))
    usable = subset["price_issue_utc"].lt(gate_times(subset["date"], Market.IDA2) - LEAD)
    return subset.loc[usable, [*cols, "price_issue_utc"]]


def source_bytes(day, cache, stem, retrieve):
    source = Source(stem, day, Market.IDA1)
    path = cache / stem / source.filename
    if path.exists():
        return path.read_bytes()
    if retrieve:
        return download(source, cache, False)[0]
    return None


def build_day(day, prices, capacity, normalized):
    if prices is None or capacity is None or normalized.empty:
        return pd.DataFrame()
    foreign = zonal_prices(prices, day)
    issued, available = capacity_report(capacity, day)
    if available.empty or not set(FEATURES[1:]).issubset(available):
        return pd.DataFrame()
    merged = normalized.merge(foreign, on="period", validate="one_to_one").merge(available, on="period", validate="one_to_one")
    merged = merged.loc[merged["observed_es"].eq(merged["price_eur_mwh"])].dropna(subset=list(FEATURES))
    return merged[["date", "delivery_utc", "price_issue_utc", *FEATURES]].assign(capacity_issue_utc=issued)


def run(args):
    if not START <= args.start <= args.end <= END:
        raise ValueError("Use dates from the 2026 warm-up or historical replay windows")
    by_day = dict(tuple(input_rows(pd.read_csv(args.auctions)).groupby("date")))
    requested = pd.date_range(args.start, args.end)

    def collect(day):
        date = day.date()
        raw = [source_bytes(date, args.cache, stem, args.download) for stem in STEMS]
        rows = build_day(date, *raw, by_day.get(day, pd.DataFrame()))
        return day, rows, [stem for stem, data in zip(STEMS, raw, strict=True) if data is None]

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        items = list(executor.map(collect, requested))
    panels = [item[1] for item in items if not item[1].empty]
    if not panels:
        raise ValueError("No matching IDA1 zonal prices and timely capacity reports")
    data = pd.concat(panels, ignore_index=True)
    report = {"dates": [args.start, args.end], "covered_days": int(data["date"].nunique()), "quarters": len(data),
              "missing_files": {day.strftime("%Y-%m-%d"): missing for day, _, missing in items if missing}}
    atomic_write(args.output / "cross_border_inputs.csv", data.to_csv(index=False).encode())
    write_json(args.output / "coverage.json", report)
    print(f"{report['covered_days']} dates and {report['quarters']} quarters with both earlier reports")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("auctions", "cache", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("start", "end"):
        parser.add_argument(f"--{name}", type=lambda value: pd.Timestamp(value).strftime("%Y-%m-%d"), required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--workers", type=int, default=5)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
