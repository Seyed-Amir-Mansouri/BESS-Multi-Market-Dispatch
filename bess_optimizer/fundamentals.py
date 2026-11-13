"""Cache Spanish demand, generation, imbalance and gas market data."""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time as wall_time, timedelta
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .market import MADRID
from .omie import atomic_write

INDICATORS = {
    "demand_d1": 1775,
    "wind_d1": 1777,
    "solar_d1": 1779,
    "imbalance_up": 763,
    "imbalance_down": 764,
}
ESIOS_BASE = "https://api.esios.ree.es/indicators/"
MIBGAS_BASE = "https://www.mibgas.es/en/file-access/"


def fetch(url: str, path: Path, headers: dict | None = None, *, refresh: bool = False) -> bytes:
    if path.exists() and not refresh:
        return path.read_bytes()
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=30) as response:
                result = response.read()
            atomic_write(path, result)
            return result
        except HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise RuntimeError(f"{path.name}: HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError(f"{path.name}: network request failed") from None
        time.sleep(2**attempt)
    raise AssertionError("Unreachable retry state")


def monthly_ranges(start: date, end: date):
    while start <= end:
        next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        last = min(end, next_month - timedelta(days=1))
        yield start, last
        start = next_month


def esios_series(token: str, name: str, indicator: int, start: date, end: date, root: Path, refresh: bool,
                 *, geography: int = 8741):
    start_utc = datetime.combine(start, wall_time.min, MADRID).astimezone(UTC)
    end_utc = datetime.combine(end + timedelta(days=1), wall_time.min, MADRID).astimezone(UTC)
    query = urlencode({
        "start_date": start_utc.isoformat(),
        "end_date": (end_utc - timedelta(seconds=1)).isoformat(),
        "geo_ids": geography,
    })
    path = root / "raw" / "esios" / f"{indicator}_{start}_{end}.json"
    raw = fetch(f"{ESIOS_BASE}{indicator}?{query}", path, {
        "Accept": "application/json; application/vnd.esios-api-v1+json",
        "x-api-key": token,
    }, refresh=refresh)
    obj = json.loads(raw)["indicator"]
    rows = []
    for row in obj["values"]:
        stamp = datetime.fromisoformat(row["datetime_utc"])
        if row["geo_id"] != geography:
            continue
        if not start_utc <= stamp < end_utc:
            raise ValueError(f"{path.name}: unexpected delivery timestamp")
        rows.append({"delivery_utc": stamp, "indicator": name, "value": row["value"]})
    return rows


def mibgas_index(year: int, root: Path, refresh: bool):
    import pandas as pd

    filename = f"MIBGAS_Data_{year}.xlsx"
    url = MIBGAS_BASE + filename + "?" + urlencode({"path": f"AGNO_{year}/XLS"})
    raw = fetch(url, root / "raw" / "mibgas" / filename, refresh=refresh)
    data = pd.read_excel(BytesIO(raw), sheet_name="MIBGAS Indexes")
    columns = {
        "Delivery day": "gas_delivery_date",
        "MIBGAS PVB Average Price Index Day-Ahead\n[EUR/MWh]": "gas_eur_mwh",
    }
    data = data[list(columns)].rename(columns=columns).dropna()
    data["gas_delivery_date"] = pd.to_datetime(data["gas_delivery_date"]).dt.date
    if data["gas_delivery_date"].duplicated().any():
        raise ValueError(f"{filename}: duplicate gas delivery date")
    return data


def main() -> None:
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--output", default=Path("data"), type=Path)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    token = os.environ.get("ESIOS_API_KEY")
    if not token or args.end < args.start:
        parser.error("Set ESIOS_API_KEY and provide an ordered date range")
    queries = [
        (token, name, indicator, start, end, args.output, args.refresh)
        for start, end in monthly_ranges(args.start, args.end)
        for name, indicator in INDICATORS.items()
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        chunks = pool.map(lambda query: esios_series(*query), queries)
        records = [row for chunk in chunks for row in chunk]
        esios = pd.DataFrame.from_records(records)
        if esios.empty:
            raise ValueError("ESIOS returned no values")
        esios = esios.pivot(index="delivery_utc", columns="indicator", values="value")
        esios = esios.sort_index().reindex(columns=INDICATORS)
        years = range(args.start.year, args.end.year + 1)
        gas = pd.concat(pool.map(lambda year: mibgas_index(year, args.output, args.refresh), years))
    gas = gas.loc[gas["gas_delivery_date"].between(args.start, args.end)].sort_values("gas_delivery_date")
    if gas["gas_delivery_date"].duplicated().any():
        raise ValueError("Duplicate gas delivery date across MIBGAS workbooks")
    label = f"{args.start}_{args.end}"
    atomic_write(args.output / f"esios_{label}.csv", esios.to_csv().encode("utf-8"))
    atomic_write(args.output / f"mibgas_{label}.csv", gas.to_csv(index=False).encode("utf-8"))
    print(f"ESIOS observations {esios.count().to_dict()}. MIBGAS delivery dates {len(gas):,}.")


if __name__ == "__main__":
    main()
