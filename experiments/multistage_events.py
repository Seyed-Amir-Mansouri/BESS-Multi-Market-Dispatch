"""Reconcile hourly OMIE prices and build separate as-of inputs and fill sensitivities."""
import argparse
from datetime import date, datetime, timedelta
from io import BytesIO
import json
from pathlib import Path
import pickle
from zipfile import ZipFile

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import Market, MADRID, continuous_gate
from experiments import multistage_archive as evidence
from experiments import multistage_coverage as coverage

MANIFEST = Path("docs/multistage-event-sources.json")
ES = "10YES-REE------0"
DIR = Path("runs/multistage/event-inputs-v1")
H = pd.Timedelta(hours=1)
MIN = pd.Timedelta(minutes=1)
SEC = pd.Timedelta(seconds=1)
FIRST = 56
LAST = 91


def midnight(day):
    if len(Market.IDA1.periods(day)) != 96 or day >= date(2026, 9, 22):
        raise ValueError("This audit only covers ordinary hourly sessions")
    return pd.Timestamp(day, tz=MADRID).tz_convert("UTC")


def clock(day, slot):
    return midnight(day)+(slot//4-2)*H+34*MIN


def cancellations(path):
    result = {}
    with ZipFile(path) as z:
        for member in z.namelist():
            lines = z.read(member).decode("latin-1").splitlines()
            if lines[0] != "OMANULAINTRAC;" or lines[-1] != "*":
                raise ValueError("Unknown cancellation file")
            fields = lines[1].split(";")
            issued = (pd.Timestamp(datetime(*map(int, fields[:5])), tz=MADRID).tz_convert("UTC")
                      if all(fields[:5]) else pd.NaT)
            for record in lines[2:-1]:
                fields = list(map(int, record.rstrip(";").split(";")))
                if len(fields) not in (4, 8) or not 1 <= fields[3] <= 24:
                    raise ValueError("Unrecognised cancellation")
                begin = midnight(date(*fields[:3]))+(fields[3]-3)*H
                contract = (date(*fields[4:7]), fields[7]-1) if len(fields) == 8 else None
                key = begin, contract
                if key not in result or (pd.notna(issued) and
                                         (pd.isna(result[key]) or issued < result[key])):
                    result[key] = issued
    return result


def events(path, session, kind, contracts):
    orders = kind == "orders"
    cols = [1, 2, 5, 6, 7, 12] if orders else [1, 4, 7, 8, 9, 10]
    with ZipFile(path) as z, z.open(f"{kind}_{session:%Y%m%d}.1") as handle:
        for _ in range(10):
            header = handle.readline()
            if header.startswith(b"Fecha;Contrato;"):
                break
        else:
            raise ValueError("Missing event header")
        timed_session = b"Momento " in header
        if not timed_session and not orders:
            raise ValueError("Missing trade timestamps")
        f = pd.read_csv(handle, sep=";", encoding="latin-1", header=None, usecols=cols if timed_session else cols[:-1],
                        dtype=str, keep_default_na=False)
    area = f[2].eq(ES) if orders else f[4].eq(ES) | f[7].eq(ES)
    f = f.loc[area & f[1].isin(contracts)].copy()
    if not timed_session:
        f[12] = ""
    f["contract"] = f[1].map(contracts)
    f["time"] = (pd.to_datetime(f[cols[-1]], format="%d/%m/%Y %H:%M:%S", errors="coerce")
                 .dt.tz_localize(MADRID, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC"))
    for name, i in zip(("px", "mw"), (5, 6) if orders else (8, 9)):
        f[name] = pd.to_numeric(f[i].str.replace(".", "", regex=False).str.replace(",", ".", regex=False))
    if not np.isfinite(f[["px", "mw"]]).all().all() or f.mw.lt(0.).any():
        raise ValueError("Invalid event quantity or price")
    f["type"] = f[7] if orders else np.where(f[4].eq(ES) & f[7].eq(ES), "local", "border")
    if orders and not f.type.isin(["C", "V"]).all():
        raise ValueError("Unrecognised order side")
    return f[["contract", "time", "px", "mw", "type"]]


def timed(frame, day, notices):
    base = midnight(day)
    q = frame.loc[(frame.contract >= base) & (frame.contract < base+24*H)].copy()
    q["slot"] = ((q.contract-base)/(15*MIN)).astype(int)
    q["hour"] = q.time.dt.floor("h")
    q["annulled"] = False
    q["blackout"] = False
    for (begin, contract), issue in notices.items():
        if contract is not None and contract[0] != day:
            continue
        affected = q.hour.eq(begin)
        if contract is not None:
            affected &= q.slot.eq(contract[1])
        q.loc[affected, "annulled"] = True
        # The settlement mask must never remove future-cancelled observations
        # from a quote. A missing issue clock is unusable as a trading signal.
        q.loc[affected, "blackout"] = (True if pd.isna(issue) else
                                       issue+MIN < q.loc[affected, "contract"].dt.floor("h")-2*H+34*MIN)
    keep = q.time.lt(q.contract.dt.floor("h")-H)
    return q[keep], int(q.time.isna().sum()), int((~keep & q.time.notna()).sum())


def report(session, day, raw):
    fields = raw.split(b"\n", 1)[0].decode("latin-1").split(";")
    if fields[3] != session.strftime("%d/%m/%Y"):
        raise ValueError("Report session differs from filename")
    issued = pd.Timestamp(datetime.strptime(fields[1].split(":", 1)[1].strip(), "%d/%m/%Y - %H:%M"),
                          tz=MADRID).tz_convert("UTC")
    f = pd.read_csv(BytesIO(raw), sep=";", encoding="latin-1", skiprows=2, decimal=",", thousands=".",
                    usecols=["Fecha", "Ronda", "Periodo", "MedioES"])
    f = f[f.Fecha.eq(day.strftime("%d/%m/%y")) & f.MedioES.ne(0.)].copy()
    if not (f.Ronda.between(1, 24).all() and f.Periodo.between(1, 96).all() and np.isfinite(f.MedioES).all()):
        raise ValueError("Invalid round")
    f["slot"] = f.Periodo.astype(int)-1
    f["hour"] = midnight(session)+pd.to_timedelta(f.Ronda-3, unit="h")
    end = f.hour+H
    gate = midnight(day)+pd.to_timedelta(f.slot//4-1, unit="h")
    return f.loc[(end <= issued) & (end <= gate), ["slot", "hour", "MedioES"]]


def prices(day, trades, rounds):
    keys = ["slot", "hour"]
    t = trades[~trades.annulled & trades.mw.gt(0.)]
    total = t.assign(cash=t.mw*t.px).groupby(keys)[["cash", "mw"]].sum()
    merged = rounds.join((total.cash/total.mw).rename("vwap"), on=keys, validate="one_to_one")
    error = (merged.vwap-merged.MedioES).abs()
    late = merged.hour.ge(midnight(day)+10*H+20*MIN)
    return dict(nonzero_prices=len(merged), matched=int(error.count()), within_cent=int(error.le(.010001).sum()),
                mae=float(error.mean()), after_ida3=int(error[late].le(.010001).sum()))


def quote(at, trades, orders):
    """Only historical activity is used for limits and indicative sizes."""
    def lagged(f):
        return f.loc[f.time.ge(at-15*MIN-SEC) & f.time.lt(at-SEC) & ~f.blackout]
    past = lagged(trades)
    size = past.mw.sum()
    if size <= 0.:
        return 0., np.zeros(2, dtype=int)
    px = round(float(past.px @ past.mw/size), 2)
    opposite = lagged(orders).groupby("type").mw.sum().reindex(["C", "V"], fill_value=0.).to_numpy()
    return px, np.floor(.1*np.minimum(opposite, size)+1.e-7).astype(int)


def proxy(at, price, trades, slow):
    lag, share = (5, .005) if slow else (1, .01)
    prints = trades.loc[trades.time.gt(at+lag*SEC) & trades.time.lt(at+13*MIN) & ~trades.annulled]
    mw = [prints.loc[sign*(prints.px-price) > 2.+1.e-8, "mw"].sum() for sign in (1, -1)]
    return np.floor(share*10*np.array(mw)+1.e-7).astype(int)


def opportunities(day, trades, orders):
    local = trades[trades.type.eq("local")]
    limits = np.zeros(96)
    sizes, fast, slow = np.zeros((3, 96, 2), dtype=int)
    for t in range(FIRST, LAST):
        at = clock(day, t)
        if at+13*MIN >= continuous_gate((midnight(day)+15*t*MIN).to_pydatetime()):
            raise ValueError("Continuous order crossed the gate")
        prints = local[local.slot.eq(t)]
        limits[t], sizes[t] = quote(at, prints, orders[orders.slot.eq(t)])
        if sizes[t].any():
            fast[t] = proxy(at, limits[t], prints, False)
            slow[t] = proxy(at, limits[t], prints, True)
    return dict(limit=limits, size=sizes, fast=fast, slow=slow)


def first_auction(day, stage, omie, tape):
    data, est, aux = stage
    observed = coverage.ida1(day, omie, tape["da_known"])
    gate = Market.IDA1.intraday_gate(day)
    if not data.index.equals(pd.DatetimeIndex(Market.IDA1.periods(day))) or not data.gate.eq(gate).all():
        raise ValueError("IDA1 timeline")
    cleared = data.ida_status.eq("cleared")
    issue = data.ida_published_at.max() if data.ida_published_at.notna().all() else pd.NaT
    if pd.notna(issue) and issue <= gate:
        issue = pd.NaT
    price = data.ida_price.where(cleared).to_numpy(dtype=float)
    depth = data[["ida_buy_volume", "ida_sell_volume"]].where(cleared, 0.).to_numpy(dtype=float)
    valid = omie.status.eq("cleared")
    if (not np.array_equal(cleared.to_numpy(), valid.to_numpy())
            or not np.allclose(price, omie.price_eur_mwh.where(valid), equal_nan=True)
            or not np.allclose(depth, omie[["cleared_buy_mw", "cleared_sell_mw"]].where(valid, 0.))):
        raise ValueError("IDA1 outcome mismatch")
    values = dict(ida1_known=str(issue), ida1_enabled=aux is not None, ida1_price=price, ida1_depth=depth)
    if aux is not None:
        vol, premium, paths = aux
        if not data.da_known.all() or not observed["da_before_ida1"]:
            raise ValueError("Unconfirmed DA in IDA1 inputs")
        values.update(ida1_quantiles=est, ida1_paths=getattr(paths, "prices", paths),
                      ida1_liquidity=vol, ida1_premium=premium)
    return values, observed


def prepare(root, target):
    rules, days, receipts = evidence.checked_study(root)
    manifest = json.loads(MANIFEST.read_bytes())
    sessions, old = coverage.event_sets(root, rules)
    dates = [date.fromisoformat(k) for k in days if coverage.paired(date.fromisoformat(k), sessions)]
    if [str(d) for d in dates] != manifest["dates"] or any(days[str(d)] != "rolling" for d in dates):
        raise ValueError("Event cohort mismatch")
    inputs = {Path(key).name: evidence.verified(evidence.local_path(root, key), digest)
              for key, digest in manifest["archives_sha256"].items()}
    reference = root/"runs/continuous_event_replay"/rules["event_study"]/"event-audit/inputs.json"
    files = {Path(key.replace("\\", "/")).stem: evidence.local_path(root, key)
             for key in json.loads(reference.read_bytes())["archives_sha256"]}
    notices = cancellations(inputs["omanulaintrac_202608.zip"])
    source = root/"runs/forecast_calibration_study/prepared/stages_current.pickle"
    verified = {evidence.local_path(root, k): v for k, v in receipts["design"]["sources"].items()}
    stages = pickle.loads(evidence.verified(source, verified[source]).read_bytes())[Market.IDA1]
    omie = pd.read_csv(inputs["omie.csv"], low_memory=False)
    auctions = omie[omie.market.eq("IDA1")].groupby("delivery_date")
    contracts = {}
    for day in dates:
        for period in Market.IDA1.periods(day):
            a = pd.Timestamp(period).tz_convert(MADRID)
            contracts[f"{a:%Y%m%d %H:%M}-{a+15*MIN:%Y%m%d %H:%M}"] = a.tz_convert("UTC")
    target.mkdir(parents=True, exist_ok=True)
    records, hashes, cache = [], {}, {}
    for day in dates:
        pair = day-timedelta(days=1), day
        cache = {s: data for s, data in cache.items() if s in pair}
        for s in pair:
            if s not in cache:
                cache[s] = {k: events(files[f"{k}_{s:%Y%m}"], s, k, contracts) for k in ("orders", "trades")}
        orders, no, late_o = timed(pd.concat([cache[s]["orders"] for s in pair], ignore_index=True), day, notices)
        trades, nt, late_t = timed(pd.concat([cache[s]["trades"] for s in pair], ignore_index=True), day, notices)
        rounds = pd.concat([report(s, day, inputs[f"precios_pibcic_ronda_{s:%Y%m%d}.1"].read_bytes()) for s in pair])
        check = prices(day, trades, rounds)
        valid = len(orders) > 0 and len(trades) > 0 and check["after_ida3"] > 0
        tape = evidence.tape(root, receipts, "rolling", str(day))
        ida, stats = first_auction(day, stages[pd.Timestamp(day)], auctions.get_group(str(day)), tape)
        book = opportunities(day, trades, orders)
        records.append(dict(date=str(day), eligible=valid, previous_verified=str(day) in old, orders=len(orders),
                            trades=len(trades), missing_order_clock=no, missing_trade_clock=nt, late_orders=late_o,
                            late_trades=late_t, annulled=int(trades.annulled.sum()), **check, **stats,
                            quoted_slots=int(book["size"].any(axis=1).sum()),
                            proxy_slots=int(np.minimum(book["size"], book["fast"]).any(axis=1).sum())))
        if not valid:
            print(day, len(orders), len(trades), check, flush=True)
        if valid:
            output = target/f"{day}.npz"
            np.savez_compressed(output, **ida, **book)
            hashes[output.name] = fingerprint(output)
    frame = pd.DataFrame(records)
    frame.to_csv(target/"coverage.csv", index=False)
    hashes["coverage.csv"] = fingerprint(target/"coverage.csv")
    audit = dict(source=fingerprint(MANIFEST), script=fingerprint(Path(__file__)), outputs=hashes)
    (target/"audit.json").write_text(json.dumps(audit, indent=2))
    print(frame[["eligible", "orders", "trades", "nonzero_prices", "matched", "within_cent",
                 "after_ida3", "quoted_slots", "proxy_slots"]].sum().to_dict())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--target", default=DIR, type=Path)
    args = parser.parse_args()
    prepare(args.archive.resolve(), args.target)
