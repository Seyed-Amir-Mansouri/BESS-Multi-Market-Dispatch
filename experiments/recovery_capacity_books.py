"""Ex-post single-block capacity price frontiers for the registered recovery study."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import merit_order, read_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.afrr_ida1_books import SHARDS
from experiments.afrr_ida1_headroom import input_paths
from experiments import recovery_cohort as cohort


OUTPUT = cohort.OUT / "capacity-books-v1"
SIDES = ("up", "down")
EPS = 1e-7
MAX_MW = 20


def strict_frontier(prices, volumes, target, published):
    """Fixed procurement. Displace only volume priced strictly above a positive cent quote.

    For m MW, the first offer after the retained target-m MW sets the
    maximum strictly competitive quote, one tick below it. The price paid
    is the higher of our quote and the last retained incumbent price.
    """
    if (prices.ndim != 1 or prices.shape != volumes.shape or not len(prices)
            or not np.isfinite(np.r_[prices, volumes, target, published]).all()
            or (volumes < 0.).any() or target < 0. or target > volumes.sum() + EPS
            or not np.allclose(prices, prices.round(2), rtol=0., atol=1e-7)):
        raise ValueError("Invalid capacity book, target or price precision")
    order = np.argsort(prices)
    px = np.rint(prices[order] * 100.).astype(int)
    accum = np.cumsum(volumes[order])
    observed = px[np.searchsorted(accum, target - EPS)] / 100 if target else 0.
    if abs(observed - published) > .005:
        raise ValueError("Published clearing differs from the original price ladder")
    # Index zero is always a feasible zero bid. A missing positive bid has
    # zero quote, so callers must not offer that quantity at any price.
    quote, payment = np.zeros((2, MAX_MW + 1), dtype=np.int64)
    size = np.arange(1, min(MAX_MW, int(target + EPS)) + 1)
    if not len(size):
        return quote, payment
    retained = target - size
    bids = px[np.searchsorted(accum, retained + EPS)] - 1
    marginal = np.where(retained > EPS, px[np.searchsorted(accum, retained - EPS)], bids)
    quote[size] = np.maximum(0, bids)
    payment[size] = np.where(bids > 0, np.maximum(marginal, bids) * size, 0)
    if np.any(np.diff(quote[1:]) > 0) or (payment[size] > published * 100 * size + 1e-5).any():
        raise ValueError("A strictly displaced award cannot raise the original price")
    return quote, payment


def verify_frontier(prices, volumes, target, quote, cash):
    # Independent existing merit-order implementation at the two ends of
    # the price frontier and every change in the best quote.
    levels = np.flatnonzero(quote > 0)
    if not len(levels):
        return
    changes = np.flatnonzero(np.diff(quote[levels]))
    for mw in np.unique(np.r_[levels[0], levels[-1], levels[changes], levels[changes + 1]]):
        price = quote[mw] / 100.
        accepted, rate = merit_order(prices, volumes, target, quote=price, offer_mw=mw)
        if (abs(accepted - mw) > EPS or abs(mw * rate * 100 - cash[mw]) > 1e-5
                or target - volumes[prices <= price].sum() < mw - EPS):
            raise ValueError("Strict displacement failed secondary replay")


def reconstruct(rows, curve, market):
    quotes, payments = np.zeros((2, len(rows), 2, MAX_MW + 1), dtype=np.int64)
    price = np.zeros((len(rows), 2))
    if (curve.indicator.astype(str).str.strip().ne("").any() or not curve.date.eq(rows.date.iat[0]).all()
            or not curve.delivery_utc.isin(rows.delivery_utc).all()):
        raise ValueError("Unverified offer flag, date or period")
    groups = dict(tuple(curve.groupby(["delivery_utc", "direction"])))
    if len(groups) != 2 * len(rows):
        raise ValueError("Incomplete directional capacity book")
    for t, stamp in enumerate(rows.delivery_utc):
        for j, side in enumerate(SIDES):
            book = groups[stamp, side]
            prices = book.offer_eur_mw.to_numpy(dtype=float)
            volumes = book.offered_mw.to_numpy(dtype=float)
            total = market.at[stamp, f"afrr_reserve_{side}_mw"]
            rate = market.at[stamp, f"afrr_reserve_{side}_price"]
            quotes[t, j], payments[t, j] = strict_frontier(prices, volumes, total, rate)
            verify_frontier(prices, volumes, total, quotes[t, j], payments[t, j])
            price[t, j] = rate
    return quotes, payments, price


def sources():
    return {str(p): fingerprint(p) for p in (cohort.PROTOCOL, Path(__file__), Path(cohort.__file__),
                                             Path("bess_optimizer/afrr_public.py"))}


def run(output):
    cohort.require_local_execution()
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a new capacity book directory")
    rows, _ = cohort.inputs()
    cohort.market_marks(rows)
    market = pd.read_csv(cohort.PARENT / "audited-capacity-market.csv", parse_dates=["delivery_utc"]).set_index("delivery_utc")
    paths = input_paths()
    coverage = pd.read_csv(paths["coverage"]).set_index("date")
    books = {}
    evidence = {}
    cache = {}
    for i, (label, group) in enumerate(rows.groupby("date"), 1):
        month = label[:7]
        if month not in cache:
            cache[month] = json.loads((SHARDS / month / "manifest.json").read_bytes())["sources"]
            if fingerprint(paths["coverage"]) != cache[month][str(paths["coverage"])]:
                raise ValueError("Capacity coverage changed")
        target = Path(coverage.at[label, "curve"])
        if (coverage.at[label, "capacity_status"] != "Verified"
                or fingerprint(target) != cache[month][str(target)]):
            raise ValueError(f"{label} day was not verified in the original comparison")
        evidence[str(target)] = cache[month][str(target)]
        books[label] = reconstruct(group, read_curves(target), market)
        if i % 50 == 0:
            print(f"{i} days verified", flush=True)
    series = BytesIO()
    np.savez_compressed(series, dates=np.array(list(books)), quote=np.stack([x[0] for x in books.values()]),
                        cash=np.stack([x[1] for x in books.values()]), price=np.stack([x[2] for x in books.values()]))
    output.mkdir(parents=True)
    archive = output / "frontier.npz"
    atomic_write(archive, series.getvalue())
    write_json(output / "audit.json", dict(sources=sources(), curves=evidence, sha256=fingerprint(archive),
                                           days=len(books), seconds=perf_counter() - started))


def load(folder=OUTPUT):
    receipt = json.loads((folder / "audit.json").read_bytes())
    archive = folder / "frontier.npz"
    if receipt["sources"] != sources() or receipt["sha256"] != fingerprint(archive):
        raise ValueError("Capacity inputs or their frontiers changed")
    with np.load(archive, allow_pickle=False) as saved:
        dates = cohort.verify_development(saved["dates"].tolist(), cohort.protocol()["development"])
        quote, cash, price = saved["quote"], saved["cash"], saved["price"]
    if quote.shape != (len(dates), 96, 2, 21) or quote.shape != cash.shape or price.shape != quote.shape[:-1]:
        raise ValueError("Unexpected registered delivery dimensions")
    return {day: (quote[i], cash[i], price[i]) for i, day in enumerate(dates)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
