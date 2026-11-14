"""Measure simple order volume close to OMIE intraday clearing prices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from functools import partial
from io import BytesIO
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from .auction_stack import AUCTIONS
from .fundamentals import fetch
from .market import Market
from .omie import DOWNLOAD, atomic_write

FIELDS = ["period", "date", "area", "unit", "side", "power", "price", "offered", "type", "end"]


def near_price_volume(orders, prices, band):
    """Count simple offers inside a band on either side of the observed price."""
    offers = orders.loc[orders["offered"].eq("O") & orders["type"].eq("S") & orders["side"].isin(["C", "V"])].copy()
    # In a separated auction use the Spanish curve. Under coupling the public
    # aggregate mixes both Iberian zones and is only a proxy for Spanish depth.
    spanish = offers["area"].isin(["ES", "CAS"])
    separated = spanish.groupby(offers["period"]).transform("any")
    offers = offers.loc[spanish.where(separated, offers["area"].eq("MI"))]
    if not set(prices.index).issubset(offers["period"]):
        raise ValueError("Missing Spanish or coupled simple order curve")
    if not np.isfinite(offers[["price", "power"]].to_numpy()).all() or offers["power"].lt(0).any():
        raise ValueError("Invalid price or volume in the order curve")
    offers["delta"] = (offers["price"] - offers["period"].map(prices)).round(6)
    above = offers["delta"].gt(0) & offers["delta"].le(band)
    below = offers["delta"].lt(0) & offers["delta"].ge(-band)
    return pd.DataFrame({"buy_headroom_mw": offers.loc[above].groupby("period")["power"].sum(),
                         "sell_headroom_mw": offers.loc[below].groupby("period")["power"].sum()}
                        ).reindex(prices.index).fillna(0)


def measure(day, market, cleared, cache, band):
    timeline = Market.DAY_AHEAD.periods(day)
    if len(timeline) != 96 or Market.DAY_AHEAD.duration(day).total_seconds() != 900:
        raise ValueError("The curve stress test currently requires a standard 96-quarter day")
    eligible = market.eligible_periods(day)
    if cleared["status"].eq("cancelled").all() and len(cleared) == len(eligible):
        return pd.DataFrame({"delivery_utc": list(eligible.values()), "market": market,
                             "buy_headroom_mw": 0.0, "sell_headroom_mw": 0.0})
    cleared = cleared.set_index("delivery_utc").reindex(pd.DatetimeIndex(eligible.values()))
    if not cleared["status"].eq("cleared").all() or not np.isfinite(cleared["price_eur_mwh"]).all():
        raise ValueError(f"Missing reference clearing prices for {market} {day}")
    letters = [f"H{(pos - 1) // 4 + 1}Q{(pos - 1) % 4 + 1}" for pos in eligible]
    prices = pd.Series(cleared["price_eur_mwh"].to_numpy(), index=letters)
    name = f"curva_pibc_{day:%Y%m%d}{market.session[-1]}.1"
    url = DOWNLOAD + "?" + urlencode({"filename": name, "parents": "curva_pibc"})
    raw = fetch(url, cache / name)
    orders = pd.read_csv(BytesIO(raw), encoding="latin-1", sep=";", header=None, names=FIELDS, skiprows=3,
                         usecols=["period", "date", "area", "side", "power", "price", "offered", "type"],
                         decimal=",", thousands=".").dropna(subset=["period"])
    if not orders["date"].eq(day.strftime("%d/%m/%Y")).all() or set(orders["period"]) != set(letters):
        raise ValueError(f"{name} does not match the delivery date or periods")
    measured = near_price_volume(orders, prices, band)
    return measured.assign(delivery_utc=cleared.index, market=market)


def download(args):
    cleared = pd.read_csv(args.auctions)
    cleared["delivery_utc"] = pd.to_datetime(cleared["delivery_utc"], utc=True, format="mixed")
    tasks = []
    for stamp in pd.date_range(args.start, args.end):
        day = stamp.date()
        rows = cleared.loc[cleared["delivery_date"].eq(day.isoformat())]
        tasks.extend((day, market, rows.loc[rows["market"].eq(market)]) for market in AUCTIONS)
    evaluate = partial(measure, cache=args.cache, band=args.band)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda job: evaluate(*job), tasks))
    output = pd.concat(results, ignore_index=True).assign(price_band_eur_mwh=args.band)
    atomic_write(args.output, output.to_csv(index=False).encode("utf-8"))
    print(f"Measured order volume in {len(output)} auction intervals. Median buy/sell headroom (MW):")
    print(output.groupby("market")[["buy_headroom_mw", "sell_headroom_mw"]].median().round(2).to_string())


def executable_volume_caps(stages, data, volume_share):
    """Apply published curve depth only to clearing, after the orders are chosen."""
    if volume_share <= 0:
        raise ValueError("Curve stress requires a positive base volume share")
    columns = ["buy_headroom_mw", "sell_headroom_mw"]
    curve = pd.read_csv(data).assign(delivery_utc=lambda x: pd.to_datetime(x["delivery_utc"], utc=True, format="mixed"))
    curve = curve.set_index(["market", "delivery_utc"])
    if not curve.index.is_unique:
        raise ValueError("Duplicate curve records")
    adjusted = {}
    for market, days in stages.items():
        available = curve.xs(market)[columns]
        adjusted[market] = {}
        for day, (rows, estimates, inputs) in days.items():
            headroom = available.reindex(rows.index)
            if not np.isfinite(headroom.to_numpy()).all() or (headroom < 0).any().any():
                raise ValueError(f"Missing or invalid order curve data for {market} {day:%Y-%m-%d}")
            fills_only = rows.assign(ida_sell_volume=np.minimum(rows["ida_sell_volume"], headroom[columns[0]] / volume_share),
                                     ida_buy_volume=np.minimum(rows["ida_buy_volume"], headroom[columns[1]] / volume_share))
            adjusted[market][day] = (fills_only, estimates, inputs)
    band = curve["price_band_eur_mwh"].unique()
    if len(band) != 1 or not np.isfinite(band[0]) or band[0] <= 0:
        raise ValueError("Use a curve file that was measured with one positive price band")
    return adjusted, float(band[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=date.fromisoformat)
    parser.add_argument("--end", required=True, type=date.fromisoformat)
    parser.add_argument("--band", type=float, default=1.0)
    parser.add_argument("--auctions", type=Path, default=Path("data/fresh/day_ahead_study/omie_combined.csv"))
    parser.add_argument("--cache", type=Path, default=Path("data/raw/curves"))
    parser.add_argument("--output", type=Path, default=Path("data/fresh/auction_curves.csv"))
    args = parser.parse_args()
    if args.start > args.end or not np.isfinite(args.band) or args.band <= 0:
        parser.error("Provide an ordered date range and a positive price band")
    download(args)


if __name__ == "__main__":
    main()
