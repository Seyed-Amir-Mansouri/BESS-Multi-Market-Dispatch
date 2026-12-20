"""Independent price checks and paired sensitivities for the scheduled mFRR comparison."""

import argparse
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import fetch_archive
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.fundamentals import monthly_ranges
from bess_optimizer.omie import atomic_write
from experiments.balancing_archive_audit import START, digest, local_day
from experiments.mfrr_positions import checked
from experiments.mfrr_scheduled_replay import (
    OUTPUT, ROOT, SIGN, TRANCHE_MW, account, boards, clocks, dispatch, execution, initial_orders, inputs, settle, tape,
)
from experiments.phase2_clocks import LAST

RECEIPTS = ROOT / "recovery-check"
REPORT = ROOT / "mfrr-sensitivity-v2"


def retrieve(folder, token=None):
    records, hashes = {}, {}
    for first, last in monthly_ranges(START, LAST):
        start = local_day(first)[0]
        end = local_day(last)[-1] + timedelta(seconds=899)
        parameters = urlencode(dict(start_date=start.isoformat(), end_date=end.isoformat(), geo_ids=8741))
        for code, field in ((763, "imbalance_up"), (764, "imbalance_down")):
            query = f"/indicators/{code}?{parameters}"
            path = folder / f"{code}_{first}_{last}.json"
            receipt = path.with_suffix(".receipt.json")
            if not path.exists() and not receipt.exists():
                if not token:
                    raise ValueError(f"{path.name} missing. Use --capture with ESIOS_API_KEY configured")
                data = fetch_archive(query, token)
                info = dict(source=query, received_utc=datetime.now(timezone.utc).isoformat(), sha256=digest(data))
                atomic_write(path, data)
                atomic_write(receipt, json.dumps(info, indent=2).encode())
            raw = path.read_bytes()
            info = json.loads(receipt.read_bytes())
            series = json.loads(raw)["indicator"]
            received = datetime.fromisoformat(info["received_utc"])
            if (info["source"] != query or info["sha256"] != digest(raw) or received.utcoffset() != timedelta(0)
                    or received <= end or datetime.fromisoformat(series["values_updated_at"]) > received
                    or series["id"] != code or [x["id"] for x in series["magnitud"]] != [23]
                    or [x["id"] for x in series["tiempo"]] != [218]):
                raise ValueError(f"{path.name} invalid identity, version, units or receipt")
            hashes[path.name] = info
            for row in series["values"]:
                stamp = datetime.fromisoformat(row["datetime_utc"])
                entry = records.setdefault(stamp, {})
                if (field in entry or stamp.utcoffset() != timedelta(0) or not start <= stamp <= end
                        or stamp.minute % 15 or stamp.second or stamp.microsecond or row["geo_id"] != 8741
                        or not np.isfinite(row["value"])):
                    raise ValueError(f"{path.name} invalid recovery observations")
                entry[field] = row["value"]
    return pd.DataFrame.from_dict(records, orient="index"), hashes


def grouped(daily):
    """Resample whole months in pairs. A descriptive sensitivity on the same development sample."""
    rng = np.random.default_rng(20261220)
    rows = []
    draws = rng.integers(0, 11, (10000, 11))
    for (method, scenario), df in daily.groupby(["method", "scenario"]):
        blocks = df.groupby(df.date.str[:7]).gain_eur.sum().to_numpy()
        if len(blocks) != 11 or not df.date.is_unique:
            raise ValueError("Unpaired months or dates in the sensitivity")
        lo, hi = np.quantile(blocks[draws].sum(axis=1), [.025, .975])
        volume = df.up_mwh.sum() + df.down_mwh.sum()
        gain = df.gain_eur.sum()
        rows.append(dict(method=method, scenario=scenario, block_low_eur=lo, block_high_eur=hi,
                         after_5_eur=gain - 5 * volume, after_10_eur=gain - 10 * volume,
                         after_20_eur=gain - 20 * volume, break_even_fee=gain / volume if volume else np.nan,
                         excluding_best_month_eur=gain - blocks.max(), excluding_worst_month_eur=gain - blocks.min()))
    return pd.DataFrame(rows)


def operational(group, lag, *, use_initial=False):
    gate = clocks(group, lag)
    rates, volume, depth, missing = tape(group)
    if missing:
        return []
    a = account(group, gate)
    early, final = boards(group, gate, "protected")
    provisional = initial_orders(early) if gate.ready else np.zeros_like(volume)
    results = []
    for scenario in ("depth", "competitive"):
        if use_initial:
            awards = np.array([execution(q, quote, price, avail, margin, scenario, 0, t)
                               for t, (q, quote, price, avail, margin) in enumerate(
                                   zip(provisional, early.quotes, rates, volume, depth, strict=True))])
        else:
            _, _, awards = dispatch(early, final, gate, rates, volume, depth, scenario)
        settled = settle(a, awards, rates, spread=True)
        results.append(dict(date=gate.label, lag=lag, initial_only=use_initial, ready=gate.ready,
                            scenario=scenario, **settled))
    return results


def delivery_stress(group):
    """Force every offered MW on one side. This is a physical test, with no economic valuation."""
    gate = clocks(group)
    if not gate.ready:
        return []
    early, final = boards(group, gate, "protected")
    a = account(group, gate)
    depth = np.full((len(group), 2), TRANCHE_MW, dtype=int)
    cases = []
    for sign in (-1, 1):
        test = np.full_like(depth, 900. * sign, dtype=float)
        bids, _, rolling = dispatch(early, final, gate, test, depth, depth, "competitive")
        if not np.array_equal(rolling, bids * (SIGN == sign)):
            raise ValueError("Stress price did not trigger the entire offered direction")
        for kind, forced in (("initial", initial_orders(early) * (SIGN == sign)), ("rolling", rolling)):
            result = settle(a, forced, test, spread=True)
            cases.append(dict(date=gate.label, sign=sign, submission=kind, closing_mwh=result["closing_mwh"],
                              target_mwh=a.target, called_mwh=forced.sum() / 4))
    return cases


def run(folder, path, output, token=None):
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a new sensitivity folder")
    fresh, sources = retrieve(folder, token)
    data = inputs()
    report = json.loads((path / "audit.json").read_bytes())
    daily = checked(path / "daily.csv", report["outputs"])
    matched = daily.loc[daily.checked & daily.repair.eq("distributed")]
    changes = []
    for field in ("imbalance_up", "imbalance_down"):
        current = fresh[field].reindex(data.delivery_utc).to_numpy()
        delta = current - data[field].to_numpy()
        changed = ~np.isfinite(delta) | (np.abs(delta) > .005)
        changes.append(dict(field=field, checked=len(delta), missing=int(np.isnan(current).sum()),
                            changed=int(changed.sum()), changed_recovery=int((changed & data.recovery_period).sum()),
                            maximum_change=float(np.nanmax(np.abs(delta)))))
    if any(x["changed_recovery"] for x in changes):
        raise ValueError(f"Recovery observations need a separate revision analysis {changes}")
    operations, stress = [], []
    for _, g in data.groupby("date"):
        for lag in (1, 5, 15, 30):
            operations.extend(operational(g, lag))
        operations.extend(operational(g, 5, use_initial=True))
        stress.extend(delivery_stress(g))
    cases = pd.DataFrame(operations)
    original = matched.loc[matched.method.eq("protected") & matched.scenario.isin(["depth", "competitive"])]
    repeat = cases.loc[cases.lag.eq(5) & ~cases.initial_only]
    overlap = repeat.merge(original, on=["date", "scenario"], validate="one_to_one")
    if (len(repeat) != len(original) or len(overlap) != len(original)
            or not np.allclose(overlap.gain_eur_x, overlap.gain_eur_y, rtol=0, atol=1e-6)):
        raise ValueError("Receipt sensitivity did not reproduce the original results")
    totals = cases.groupby(["lag", "initial_only", "scenario"], as_index=False).agg(
        days=("date", "size"), available=("ready", "sum"), net_eur=("net_eur", "sum"),
        gain_eur=("gain_eur", "sum"), worst_gain_eur=("gain_eur", "min"))
    result = dict(price_checks=changes, sources=sources, outputs={}, study_sha256=fingerprint(path / "audit.json"),
                  code_sha256=fingerprint(Path(__file__)))
    for name, frame in (("costs", grouped(matched)), ("timing", totals), ("daily", cases),
                        ("delivery", pd.DataFrame(stress))):
        dest = output / f"{name}.csv"
        atomic_write(dest, frame.to_csv(index=False).encode())
        result["outputs"][dest.name] = fingerprint(dest)
    result["seconds"] = perf_counter() - started
    atomic_write(output / "audit.json", json.dumps(result, indent=2).encode())
    print(changes)
    print(totals.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--folder", type=Path, default=RECEIPTS)
    parser.add_argument("--study", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    run(args.folder, args.study, args.output, os.environ.get("ESIOS_API_KEY") if args.capture else None)
