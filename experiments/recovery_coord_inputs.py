"""Pin dated information sets and outcome tapes for the registered coordinated replay."""

import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.afrr_public import read_curves
from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.balancing import CAPACITY_QUANTILE_FIELDS
from bess_optimizer.ida1 import AuctionAssumptions
from bess_optimizer.market import Market
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve import PRICE_FIELDS
from bess_optimizer.rolling_continuous import forecast_recovery_prices
from experiments import balancing_control_trace as original
from experiments import recovery_capacity_books as books
from experiments import recovery_cohort as cohort
from experiments import recovery_mfrr_study as scheduled


ROOT = cohort.OUT / "decision-inputs-v1"
ASSUMPTIONS = AuctionAssumptions(fee_eur_mwh=.1, quote_buffer_eur_mwh=5., opposing_volume_share=.01,
                                 marginal_fill=.5, final_import_fee_eur_mwh=.0407)


def labels(segment):
    dev = cohort.protocol()["development"]
    all_dates = cohort.verify_development(cohort.receipts()[cohort.REPORT.name]["dates"], dev)
    if segment not in ("design", "rolling"):
        raise ValueError("Invalid study segment")
    result = [k for k in all_dates if (k <= dev["initial_design"][1]) == (segment == "design")]
    if len(result) != (145 if segment == "design" else 109):
        raise ValueError("Study segment has changed")
    return result


def sources():
    files = [Path(__file__), Path(original.__file__), Path(scheduled.__file__), Path(books.__file__),
             Path(cohort.__file__), cohort.PROTOCOL, books.OUTPUT / "audit.json", *original.input_paths().values()]
    return {str(p): fingerprint(p) for p in files}


def market_tape(group, context):
    timeline = pd.DatetimeIndex(group.delivery_utc)
    signed, study, day = (context[k] for k in ("signed", "study", "day"))
    known = pd.Timestamp(group.da_known_at.iat[0])
    da_gate = Market.DAY_AHEAD.auction_gate(day.date())
    if (study.auction != ASSUMPTIONS or not timeline.equals(pd.DatetimeIndex(signed.delivery_utc))
            or not np.allclose(context["duty"], group[["duty_up", "duty_down"]], rtol=0., atol=1e-7)
            or not np.allclose(context["scenarios"][0], group.q50, rtol=0., atol=1e-7)
            or not np.allclose([signed.price_eur_mwh, signed.opening_soc_mwh, signed.target_soc_mwh],
                               [group.price_eur_mwh, group.opening_mwh, group.closing_mwh], rtol=0., atol=1e-6)
            or signed.lookahead_days.max() > 2
            or not pd.to_datetime(signed.decision_utc, utc=True).le(da_gate).all()
            or (pd.notna(known) and known <= da_gate)):
        raise ValueError(f"{day} day-ahead forecast, gate, activation or economic assumptions changed")
    rates, volume, depth, missing = scheduled.market.tape(group)
    if missing:
        raise ValueError("Missing scheduled assignment price")
    close_mark = forecast_recovery_prices(context["history"], day, timeline, group.price_eur_mwh.to_numpy(), 91)[91:]
    values = dict(signed=(signed.exported_mwh-signed.imported_mwh).to_numpy(), lookahead=int(signed.lookahead_days.iat[0]),
                  endpoints=np.array([group.opening_mwh.iat[0], group.closing_mwh.iat[0]]),
                  da_median=context["scenarios"][0], da_paths=context["scenarios"][1],
                  pre_capacity=context["forecast"][list(PRICE_FIELDS)].to_numpy(),
                  cap_forecast=np.stack([context["prices"][list(f)].to_numpy() for f in CAPACITY_QUANTILE_FIELDS], axis=1),
                  duty=context["duty"], da_price=group.price_eur_mwh.to_numpy(), close_mark=close_mark,
                  da_known=str(known), status=str(group.status.iat[0]),
                  activation=group[["profile_up", "profile_down"]].to_numpy(),
                  energy=group[["rate_up", "rate_down"]].to_numpy(), mf_rate=rates, mf_volume=volume, mf_depth=depth,
                  imbalance=group[["imbalance_up", "imbalance_down"]].to_numpy())
    for name in ("da_median", "da_paths", "pre_capacity", "cap_forecast", "duty", "activation", "energy", "imbalance"):
        if not np.isfinite(values[name]).all():
            raise ValueError(f"{day} nonfinite {name}")
    for m in (Market.IDA2, Market.IDA3):
        data, est, aux = study.stages[m][day]
        gate = m.intraday_gate(day.date())
        start = 48 if m == Market.IDA3 else 0
        if not (data.index.equals(timeline[start:]) and data.gate.eq(gate).all()):
            raise ValueError(f"{day} {m.value} gate alignment")
        issue = data.ida_published_at.max() if data.ida_published_at.notna().all() else pd.NaT
        if pd.notna(issue) and issue <= gate:
            raise ValueError("Invalid IDA publication")
        key = m.value.lower()+"_"
        values[key+"known"] = str(issue)
        values[key+"enabled"] = bool(aux is not None)
        if aux is not None:
            vol, premium, paths = aux
            simulated = getattr(paths, "prices", paths)
            if (not np.isfinite(est).all() or not np.isfinite(simulated).all() or not np.isfinite(vol).all()
                    or not data.da_known.all()):
                raise ValueError(f"{day} {m.value} missing forecast")
            values.update({key+"quantiles": est, key+"paths": simulated, key+"liquidity": vol, key+"premium": premium})
        cleared = data.ida_status.eq("cleared")
        values[key+"price"] = data.ida_price.where(cleared).to_numpy(dtype=float)
        values[key+"depth"] = data[["ida_buy_volume", "ida_sell_volume"]].where(cleared, 0.).to_numpy(dtype=float)
    return values


def curve_tape(group, context):
    curve = read_curves(context["curve"])
    book = dict(tuple(curve.groupby(["delivery_utc", "direction"])))
    sizes, prices, amount = [], [], []
    procurement = []
    for stamp in group.delivery_utc:
        for side in ("up", "down"):
            block = book[stamp, side]
            px, vol = block.offer_eur_mw.to_numpy(), block.offered_mw.to_numpy()
            mw = context["market"].at[stamp, f"afrr_reserve_{side}_mw"]
            if np.any(vol < 0.) or not 0 <= mw <= vol.sum()+1e-7 or not np.isfinite([px, vol]).all():
                raise ValueError("Invalid public book")
            sizes.append(len(px))
            prices.extend(np.round(px, 2))
            amount.extend(vol)
            procurement.append(mw)
    return dict(boundaries=np.cumsum([0, *sizes]), quotes=np.array(prices), offered=np.array(amount),
                procurement=np.array(procurement).reshape(-1, 2))


def run(segment, root):
    cohort.require_local_execution()
    started = perf_counter()
    dates = labels(segment)
    folder = root / segment
    if (folder / "audit.json").exists():
        raise FileExistsError("Use a new output directory")
    folder.mkdir(exist_ok=True, parents=True)
    evidence = sources()
    tape = scheduled.inputs()
    curves = json.loads((books.OUTPUT / "audit.json").read_bytes())["curves"]
    groups = dict(tuple(tape.loc[tape.date.isin(dates)].groupby("date")))
    outputs = {}
    ready = perf_counter()
    for i, (label, context) in enumerate(original.prepare(dates)):
        if label != dates[i] or fingerprint(context["curve"]) != curves[str(context["curve"])]:
            raise ValueError("Unexpected date or book")
        if i == 0:
            setup = perf_counter()-ready
        data = market_tape(groups[label], context)
        data.update(curve_tape(groups[label], context))
        stream = BytesIO()
        np.savez_compressed(stream, date=label, **data)
        target = folder/f"{label}.npz"
        atomic_write(target, stream.getvalue())
        outputs[label] = fingerprint(target)
        if (i+1) % 30 == 0:
            print(f"{i+1} {segment} dates assembled", flush=True)
    if list(outputs) != dates:
        raise ValueError("Missing dated input")
    write_json(folder/"audit.json", dict(sources=evidence, seconds=perf_counter()-started,
                                         setup_seconds=setup, outputs=outputs))


def load_all(segment, root=ROOT):
    dates = labels(segment)
    folder = root/segment
    receipt = json.loads((folder/"audit.json").read_bytes())
    if receipt["sources"] != sources() or sorted(receipt["outputs"]) != dates:
        raise ValueError("Unverified market or model input")
    for day in dates:
        path = folder / f"{day}.npz"
        if fingerprint(path) != receipt["outputs"][day]:
            raise ValueError(f"{day} market data changed")
        with np.load(path, allow_pickle=False) as archive:
            data = {k: v.item() if v.ndim == 0 else v for k, v in archive.items()}
        if data["date"] != day:
            raise ValueError("Market tape date mismatch")
        yield day, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--segment", choices=("design", "rolling"), default="design")
    args = parser.parse_args()
    run(args.segment, args.root)
