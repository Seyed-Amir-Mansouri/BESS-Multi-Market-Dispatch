"""Exploratory one-sided Phase 2 pricing after observing the two-sided results.

Only sale buybacks receive the competitive price. Mandatory purchase
reductions remain submitted and eligible at the defensive price.
"""

import argparse
import json
import logging
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import prepare, require_local_execution, ROOT
from experiments.balancing_wholesale import load as read_plan, sources as plan_sources
from experiments.flexible_comparison import BASE, BRANCHES, OUTPUT as FLEX, prior
from experiments.flexible_study import OUTPUT as REVISED, PLANS, update
from experiments.phase2_comparison import (
    DISPATCH, FILL, KEYS, MODELS, P2, check_blocks, inputs, ledgers, metrics, mfrr, tape, with_market,
)
from experiments.phase2_entry import inputs as positions
from experiments.phase2_policy import clearing, offer, outcomes
from experiments.phase2_portfolio import reschedule


OUTPUT = ROOT / "phase2-buyback-v1"


def buyback(program, opening, closing, prices):
    """Select the pricing for each side before any competing market data is read."""
    args = (program, opening, closing, prices)
    defensive = offer(*args, "defensive")
    competitive = offer(*args, "spread")
    return [bid if pos > 0 else fallback
            for pos, bid, fallback in zip(program, competitive, defensive, strict=True)]


def equivalent(fills, old):
    """Only reuse whole-day outcomes with exactly equivalent assignments and payment."""
    fields = ["phase2_mwh", "phase2_cash", "defensive_mwh"]
    for method in ("spread", "defensive", "replacement"):
        group = old.loc[old.pricing.eq(method)]
        if np.allclose(group[fields], fills[fields], rtol=0., atol=1e-8):
            return method
    return None


def alternatives(bases, earlier):
    """Determine which programs need a fresh replay. Market data never select the bids."""
    additional, reused, logs, receipts = {}, [], [], {}
    prices = plan_sources()
    for label, rows in bases.groupby("date"):
        control = rows.reset_index(drop=True)
        for revised in (False, True):
            root = DISPATCH
            active = control
            if revised:
                wholesale, _ = read_plan(PLANS, label, prices)
                if (control.da_mwh - wholesale.da_mwh).abs().max() > 1e-7:
                    root = REVISED
                    active = update(control, wholesale)
            before = perf_counter()
            bids = buyback(active.da_mwh.to_numpy(), active.opening_mwh.iat[0],
                           active.closing_mwh.iat[0], active.price_eur_mwh.to_numpy())
            decision = perf_counter() - before
            market = outcomes(active)
            file = root / label / "orders.csv.gz"
            if fingerprint(file) != json.loads((file.parent / "audit.json").read_bytes())["outputs"][file.name]:
                raise ValueError(f"{label} changed Phase 2 dispatch")
            receipts[str(file)] = fingerprint(file)
            old = pd.read_csv(file, parse_dates=["delivery_utc"])
            for model in FILL:
                start = perf_counter()
                fills = clearing(active, bids, market, model)
                elapsed = decision + perf_counter() - start
                check_blocks(fills, active)
                previous = old.loc[old.model.eq(model)]
                if any(not sample.delivery_utc.reset_index(drop=True).equals(active.delivery_utc)
                       for _, sample in previous.groupby("pricing")):
                    raise ValueError("Earlier orders use a different calendar")
                method = equivalent(fills, previous)
                logs.append(fills.assign(date=label, revised=revised, model=model, delivery_utc=active.delivery_utc,
                                         identical=method or "fresh"))
                for access in ("public", "private"):
                    source = earlier[(label, revised, model, access)]
                    submit = source.submitted.iat[0]
                    if method or not submit:
                        table = source.loc[source.pricing.eq(method or "spread")]
                        reused.append(table.assign(decision_seconds=elapsed if submit else 0., pricing="buyback",
                                                   identical=method if submit else "no access"))
                    else:
                        additional.setdefault(label, []).append((revised, active, fills, model, access, elapsed))
    return additional, reused, pd.concat(logs, ignore_index=True), receipts


def fresh(label, tasks, window, ledger, rows, context, folder):
    cache = {}
    records = []
    for revised, active, fills, model, access, elapsed in tasks:
        original = ledger[2].loc[label]
        key = revised, tuple(fills.phase2_mwh)
        if key not in cache:
            tick = perf_counter()
            first, second = reschedule(active, fills.phase2_mwh.to_numpy(), pd.Timestamp(window.pdvp_utc),
                                       window.reserve_ready, context)
            seconds = perf_counter() - tick
            fields = ["net_eur", "soc_mwh", "delivered_up_mwh", "delivered_down_mwh", "scheduled_mwh",
                      "imported_mwh", "exported_mwh"]
            if not np.allclose(first[fields], second[fields], atol=1e-6, rtol=0.):
                raise ValueError("Activation order changed the revised meter")
            index = len(cache) + 1
            pd.concat([first, second]).to_csv(folder / f"{label}-{index}.csv.gz", index=False)
            cache[key] = (first, metrics(first, seconds), index)
        first, meta, index = cache[key]
        overlays = mfrr(first, tape(rows), MODELS[model])
        cash = fills.phase2_cash.sum()
        base = dict(date=label, common=True, baseline_eur=original.net_eur, baseline_seconds=original.seconds,
                    planning_seconds=original.planning_seconds, opening_mwh=original.opening_mwh,
                    target_mwh=original.closing_mwh, **meta, access=access, pricing="buyback", model=model, path=index,
                    submitted=True, late=not window.reserve_ready, decision_seconds=elapsed, revised=revised,
                    phase2_mwh=fills.phase2_mwh.abs().sum(), residual_mwh=fills.defensive_mwh.sum(),
                    pre_mfrr_eur=first.net_eur.sum() + cash, identical="fresh", **{P2: cash})
        records.append(with_market(base, {}, "D", "off"))
        for scenario, extra in overlays.items():
            records.append(with_market(base, extra, "E", scenario))
    return pd.DataFrame(records)


def matched(candidate, earlier):
    columns = ["date", "revised", "case", "access", "model", "execution"]
    base = earlier.loc[earlier.pricing.eq("spread"), columns + ["net_eur", "conditional_eur"]]
    if not base.set_index(columns).index.sort_values().equals(candidate.set_index(columns).index.sort_values()):
        raise ValueError("Incomplete buyback comparison")
    joined = candidate.merge(base.rename(columns={"net_eur": "spread_eur", "conditional_eur": "old_reference_eur"}),
                             on=columns, validate="one_to_one")
    daily = joined.assign(ref=np.maximum(joined.best_on_path_eur, joined.old_reference_eur))
    # The flexible menu may retain the original wholesale schedule.
    best = daily.groupby([k for k in columns if k != "revised"]).ref.transform("max")
    daily["conditional_eur"] = np.where(daily.revised, best, daily.ref)
    daily["conditional_gap_eur"] = daily.conditional_eur - daily.net_eur
    if (daily.conditional_gap_eur < -1e-5).any():
        raise ValueError("Expanded menu excluded the buyback candidate")
    return daily.drop(columns="ref").sort_values(columns)


def run(output):
    require_local_execution()
    logging.getLogger("pyomo").setLevel(logging.ERROR)
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    started = perf_counter()
    ledger = ledgers()
    frame = inputs()
    ordinary = prior(BASE).assign(revised=False)
    flexible = prior(FLEX).rename(columns={"revised": "changed_day_ahead"}).assign(revised=True)
    flexible["case"] = flexible.case.map({v: k for k, v in BRANCHES.items()})
    both = pd.concat([ordinary, flexible], ignore_index=True)
    earlier = both.loc[both.case.isin(("D", "E"))]
    groups = dict(tuple(earlier.groupby(["date", "revised", "model", "access"])))
    eligible = positions()
    eligible = eligible.loc[eligible.date.isin(earlier.date)]
    jobs, pieces, log, receipts = alternatives(eligible, groups)
    output.mkdir(parents=True)
    print(f"{len(jobs)} dates with mixed assignments require new downstream schedules", flush=True)
    if jobs:
        for label, context in prepare(sorted(jobs)):
            day = frame.loc[frame.date.eq(label)].reset_index(drop=True)
            pieces.append(fresh(label, jobs[label], ledger[0].loc[label], ledger, day, context, output))
    columns = ["date", *KEYS, "revised", "identical", "submitted", "late", "emergency", "phase2_mwh", "mfrr_mwh",
               "pre_recovery_mwh", "decision_seconds", "rerun_seconds", "mfrr_seconds", "baseline_eur",
               "net_eur", "gain_eur", "best_on_path_eur", "terminal_error_mwh",
               *[c for c in earlier if c.startswith("cash_")]]
    all_cases = pd.concat([part[columns] for part in pieces], ignore_index=True)
    daily = matched(all_cases, earlier)
    log.to_csv(output / "orders.csv.gz", index=False)
    daily.to_csv(output / "daily.csv", index=False)
    for path in (Path(__file__), BASE / "audit.json", FLEX / "audit.json"):
        receipts[str(path)] = fingerprint(path)
    audit = dict(inputs=receipts, fresh_dates=list(jobs), seconds=perf_counter() - started,
                 outputs={p.name: fingerprint(p) for p in output.iterdir()})
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(daily)} matched cases in {audit['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
