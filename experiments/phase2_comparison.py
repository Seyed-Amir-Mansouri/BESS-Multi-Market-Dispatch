"""Compare D and E including dated redispatch, changed reserve positions and mFRR."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.balancing_control_trace import CASH, ROOT
from experiments.mfrr_positions import CONTROL, checked
from experiments.mfrr_scheduled_hindsight import solve
from experiments.mfrr_scheduled_replay import (
    OUTPUT as MFRR, account, boards, clocks, dispatch, inputs, settle, tape,
)
from experiments.phase2_portfolio import validate
from experiments.phase2_policy import inventory
from experiments.phase2_study import OUTPUT as DISPATCH, ENTRY, FILL, PRICING, load, sources


OUTPUT = ROOT / "phase2-comparison-v1"
SCENARIOS = ("depth", "competitive", "half")
P2 = "cash_Phase 2"
MF = "cash_scheduled mFRR"
MONEY = [*CASH, P2, MF]
MODELS = {"verified": ("depth",), "ordinary": ("depth",), "prorata": ("depth", "competitive"), "half": ("half",)}
KEYS = ["access", "case", "pricing", "model", "execution"]


def ledgers():
    entry = json.loads((ENTRY / "audit.json").read_bytes())
    windows = checked(ENTRY / "timing.csv", entry["outputs"])
    windows = windows.loc[windows.lag_minutes.eq(5) & windows.checked]
    private = windows.loc[windows.access.eq("private")].set_index("date")
    public = windows.loc[windows.access.eq("public")].set_index("date")
    report = json.loads((CONTROL / "audit.json").read_bytes())
    control = checked(CONTROL / "daily.csv", report["outputs"])
    frozen = control.loc[~control.export_first].set_index("date")
    receipt = json.loads((MFRR / "audit.json").read_bytes())
    for path, digest in receipt["inputs"].items():
        if fingerprint(Path(path)) != digest:
            raise ValueError(f"{path} changed since the mFRR benchmark")
    cases = checked(MFRR / "daily.csv", receipt["outputs"])
    original = cases.loc[cases.method.eq("protected") & cases.repair.eq("distributed")].set_index(["date", "scenario"])
    if (len(private) != 273 or not private.index.equals(public.index) or not private.submit.all()
            or not public.reserve_ready.equals(private.reserve_ready) or not original.index.is_unique):
        raise ValueError("Access scenarios are inconsistent")
    return private, public, frozen, original


def read_trace(folder, index, original):
    frame = pd.read_csv(folder / f"{index}.csv.gz", parse_dates=["delivery_utc"])
    first, other = (frame.loc[frame.export_first.eq(k)].reset_index(drop=True) for k in (False, True))
    fields = [*CASH, "scheduled_mwh", "award_up_mw", "award_down_mw", "delivered_up_mwh", "delivered_down_mwh",
              "soc_mwh", "imported_mwh", "exported_mwh", "net_eur"]
    if (not first.delivery_utc.equals(original.delivery_utc) or not first.delivery_utc.equals(other.delivery_utc)
            or not np.allclose(first[fields], other[fields], atol=1e-6, rtol=0.)):
        raise ValueError(f"{folder.name} separate activation stresses need separate settlement")
    validate(first)
    return first


def metrics(rows, seconds):
    states = [rows[k + "_solve"].iat[0] for k in ("ida2", "ida3") if k + "_solve" in rows]
    pdvp = rows["pdvp_mwh" if "pdvp_mwh" in rows else "da_mwh"].to_numpy()
    extra = inventory(pdvp, rows.opening_mwh.iat[0])[-1] - rows.closing_mwh.iat[0]
    return dict(**{k: rows[k].sum() for k in CASH},
                pre_reserve_delta_mwh=extra, full_down_budget=extra >= 2. - 1e-6,
                retry_count=sum(k == "five-cent retry" for k in states),
                suspended_count=sum(k == "timeout, no new order" for k in states),
                afrr_mwh=rows.delivered_up_mwh.sum() + rows.delivered_down_mwh.sum(),
                afrr_mw_quarters=rows.award_up_mw.sum() + rows.award_down_mw.sum(),
                pre_recovery_mwh=rows.loc[~rows.recovery_period, "deviation_mwh"].abs().sum(),
                recovery_mwh=rows.loc[rows.recovery_period, "deviation_mwh"].abs().sum(),
                emergency=rows.status.iat[0] == "emergency recovery",
                ida2_mwh=rows.ida2_filled_mwh.abs().sum(), ida3_mwh=rows.ida3_filled_mwh.abs().sum(),
                rerun_seconds=seconds, terminal_error_mwh=abs(rows.soc_mwh.iat[-1] - rows.closing_mwh.iat[-1]))


def mfrr(rows, market, scenarios):
    """Apply mFRR to the revised program. No new commitments in emergency recovery."""
    started = perf_counter()
    if rows.status.iat[0] == "emergency recovery":
        return {key: {} for key in scenarios}
    # DA cash and prices stay fixed. Only the signed base for the mFRR
    # position changes, to the confirmed PDVP. All PDVP receipts precede IDA2.
    book = rows.assign(da_mwh=rows.pdvp_mwh)
    gate = clocks(book)
    early, final = boards(book, gate, "protected")
    a = account(book, gate)
    rates, volume, depth, missing = market
    if missing:
        raise ValueError("Cannot settle unchecked mFRR prices")
    prepare = perf_counter() - started
    results = {}
    for key in scenarios:
        start = perf_counter()
        _, _, calls = dispatch(early, final, gate, rates, volume, depth, key)
        actual = settle(a, calls, rates, spread=True)
        seconds = prepare + perf_counter() - start
        start = perf_counter()
        _, value, _ = solve(a, early, final, gate, rates, volume, depth, key, spread=True)
        if value + 1e-5 < actual["gain_eur"]:
            raise ValueError("Matched mFRR hindsight excluded the actual policy")
        results[key] = dict(**actual, ready=gate.ready, overlay_seconds=seconds, oracle_gain_eur=value,
                            oracle_seconds=perf_counter() - start)
    return results


def with_market(base, extra, case, execution):
    result = dict(base, case=case, execution=execution,
                  mfrr_mwh=extra.get("up_mwh", 0.) + extra.get("down_mwh", 0.),
                  mfrr_ready=extra.get("ready", False), mfrr_seconds=extra.get("overlay_seconds", 0.),
                  mfrr_oracle_seconds=extra.get("oracle_seconds", 0.))
    result[MF] = extra.get("mfrr_cash_eur", 0.)
    result["cash_Battery costs"] += extra.get("wear_delta_eur", 0.)
    result["cash_Imbalance"] += extra.get("recovery_delta_eur", 0.)
    result["mfrr_repair_change_mwh"] = extra.get("recovery_delta_mwh", 0.)
    result["terminal_error_mwh"] = max(result["terminal_error_mwh"],
                                        abs(extra.get("closing_mwh", result["target_mwh"]) - result["target_mwh"]))
    net = sum(result[k] for k in MONEY)
    expected = base["pre_mfrr_eur"] + extra.get("gain_eur", 0.)
    if abs(net - expected) > 1e-5 or not np.isfinite(net) or result["terminal_error_mwh"] > 1e-6:
        raise ValueError("Portfolio profit or charge failed to reconcile")
    return dict(result, net_eur=net, gain_eur=net - base["baseline_eur"],
                best_on_path_eur=base["pre_mfrr_eur"] + extra.get("oracle_gain_eur", 0.))


def check_blocks(group, rows):
    """Reconstruct block cash and test the extreme one-sided first-block fills."""
    sign = -np.sign(rows.da_mwh.to_numpy())
    gross = group.phase2_mwh.abs().to_numpy()
    tail = group.defensive_mwh.to_numpy()
    block = group.first_block.to_numpy()
    paid = sign * ((gross - tail) * group.first_price.fillna(0.).to_numpy()
                   + tail * group.defensive_price.fillna(0.).to_numpy())
    if (not np.allclose(paid, group.phase2_cash, rtol=0., atol=1e-6)
            or not np.allclose(gross * sign, group.phase2_mwh, rtol=0., atol=1e-6)
            or np.any(gross - tail > block + 1e-6) or np.any(tail < -1e-7)
            or np.any(tail > group.residual_block.to_numpy() + 1e-6)
            or np.any((tail > 1e-7) & (gross - tail < block - 1e-6))):
        raise ValueError("Block priority, direction, volume or payment mismatch")
    for direction in (-1, 1):
        program = rows.da_mwh.to_numpy() + direction * block * (sign == direction)
        q = rows.opening_mwh.iat[0] + np.cumsum(np.where(program > 0., -program / .95, -program * .95))
        target = rows.closing_mwh.iat[0]
        if (min(q) < -1e-6 or max(q) > 40. + 1e-6 or abs(q[-1] - target) > 2. + 1e-6
                or any(not (target - n * 4.75 - 1e-6 <= q[-1-n] <= target + n * 5. / .95 + 1e-6)
                       for n in (5, 8))):
            raise ValueError("An independent first-block fill can exhaust stored energy")


def evaluate(label, rows, private, public, frozen, original, folder, report, *, wholesale=None):
    a = frozen.loc[label]
    gate, access = private.loc[label], public.loc[label]
    market = tape(rows)
    common = market[-1] == 0
    if not abs(a.net_eur - rows.net_eur.sum()) < 1e-5:
        raise ValueError("Frozen A does not reproduce")
    overlays = {}
    if wholesale is not None:
        rows = read_trace(folder, 0, rows)
        if (not common or not np.allclose(rows.da_mwh, wholesale.da_mwh, rtol=0., atol=1e-7)
                or not np.allclose(rows.da_mwh, rows.pdvp_mwh, rtol=0., atol=1e-7)):
            raise ValueError("The revised day-ahead baseline cannot include a Phase 2 fill")
        overlays[0] = mfrr(rows, market, SCENARIOS)
    elif common:
        overlays[0] = {s: original.loc[label, s].to_dict() for s in SCENARIOS}
        if not all(item["checked"] and abs(item["baseline_eur"] - a.net_eur) < 1e-5 for item in overlays[0].values()):
            raise ValueError("Unmatched case C")
    path_data = {0: (rows, metrics(rows, report["seconds"].get("0", 0.)))}
    orders = pd.read_csv(folder / "orders.csv.gz", parse_dates=["delivery_utc"])
    groups = dict(tuple(orders.groupby(["pricing", "model"])))
    if set(groups) != {(k, v) for k in PRICING for v in FILL}:
        raise ValueError("Incomplete bid sensitivities")
    needs = {}
    for (_, model), group in groups.items():
        key = group.path.iat[0]
        check_blocks(group, rows)
        if (group.path.nunique() != 1 or not group.delivery_utc.reset_index(drop=True).equals(rows.delivery_utc)
                or not np.allclose(group.first_block + group.residual_block, rows.da_mwh.abs(), atol=1e-7, rtol=0.)):
            raise ValueError("Incomplete mandatory submission")
        needs.setdefault(key, set()).update(MODELS[model])
    for key, scenarios in needs.items():
        if key == 0:
            continue
        program = read_trace(folder, key, rows)
        path_data[key] = program, metrics(program, report["seconds"][str(key)])
        if common:
            overlays[key] = mfrr(program, market, sorted(scenarios))

    original_meta = dict(date=label, common=common, baseline_eur=a.net_eur, baseline_seconds=a.seconds,
                         planning_seconds=a.planning_seconds, opening_mwh=a.opening_mwh, target_mwh=a.closing_mwh)
    original_path = dict(**original_meta, **path_data[0][1], access="control", pricing="none", model="none",
                         submitted=False, late=False, phase2_mwh=0., residual_mwh=0., decision_seconds=0.,
                         pre_mfrr_eur=rows.net_eur.sum(), path=0, **{P2: 0.})
    records = [with_market(original_path, {}, "A", "off")]
    if common:
        records.extend(with_market(original_path, item, "C", s) for s, item in overlays[0].items())
    for (pricing, model), group in groups.items():
        for channel, window in (("public", access), ("private", gate)):
            submit = bool(window.submit)
            path = group.path.iat[0] if submit else 0
            data, meta = path_data[path]
            changed = data.pdvp_mwh if path else data.da_mwh
            position = rows.da_mwh.to_numpy() + (group.phase2_mwh.to_numpy() if submit else 0.)
            if (not np.allclose(position, changed, atol=1e-7, rtol=0.)
                    or (submit and not window.reserve_ready and data.award_up_mw.sum() + data.award_down_mw.sum() > 0.)):
                raise ValueError("Wrong reserve commitment or revised program")
            cash = group.phase2_cash.sum() if submit else 0.
            base = dict(**original_meta, **meta, access=channel, pricing=pricing, model=model, path=path,
                        submitted=submit, late=submit and not window.reserve_ready,
                        decision_seconds=(group.bid_seconds.iat[0] + group.fill_seconds.iat[0]) if submit else 0.,
                        phase2_mwh=group.phase2_mwh.abs().sum() if submit else 0.,
                        residual_mwh=group.defensive_mwh.sum() if submit else 0.,
                        pre_mfrr_eur=data.net_eur.sum() + cash, **{P2: cash})
            records.append(with_market(base, {}, "D", "off"))
            if common:
                records.extend(with_market(base, overlays[path][s], "E", s) for s in MODELS[model])
    return records


def references(daily):
    """Choose one complete DA-stage bid rule per day with hindsight.

    Within an E branch, the subsequent mFRR price decisions are optimized
    for the resulting position. All downstream responses remain as replayed.
    """
    group = ["date", "access", "case", "model", "execution"]
    if daily.duplicated(group + ["pricing"]).any():
        raise ValueError("Duplicated counterfactual day")
    counts = daily.groupby(group).pricing.transform("size")
    if not counts.eq(np.where(daily.case.isin(["D", "E"]), len(PRICING), 1)).all():
        raise ValueError("Incomplete set of feasible day policies")
    best = daily.groupby(group).best_on_path_eur.transform("max")
    if not best.ge(daily.net_eur - 1e-5).all():
        raise ValueError("Policy excluded by its own conditional hindsight")
    return daily.assign(conditional_eur=best, conditional_gap_eur=best - daily.net_eur)


def summaries(frame):
    records = []
    totals = [*MONEY, "net_eur", "baseline_eur", "gain_eur", "submitted", "late", "emergency",
              "pre_recovery_mwh", "recovery_mwh", "mfrr_repair_change_mwh", "phase2_mwh", "residual_mwh",
              "retry_count", "suspended_count", "full_down_budget",
              "ida2_mwh", "ida3_mwh", "afrr_mwh", "afrr_mw_quarters", "mfrr_mwh", "mfrr_ready",
              "baseline_seconds", "planning_seconds", "decision_seconds", "rerun_seconds", "mfrr_seconds",
              "mfrr_oracle_seconds", "conditional_eur", "conditional_gap_eur"]
    for cohort, table in (("redispatch", frame.loc[frame.case.isin(["A", "D"])]),
                          ("overlap", frame.loc[frame.common])):
        dates = table.loc[table.case.eq("A"), "date"].tolist()
        for key, group in table.groupby(KEYS):
            if group.date.tolist() != dates:
                raise ValueError("Unequal comparison dates")
            monthly = group.groupby(group.date.str[:7])
            for month, rows in [("all", group), *monthly]:
                meta = dict(zip(KEYS, key, strict=True))
                row = dict(**meta, cohort=cohort, month=month, days=len(rows), first=rows.date.min(), last=rows.date.max())
                row.update(rows[totals].sum().to_dict())
                k = int(np.ceil(.1 * len(rows)))
                base = row["baseline_eur"]
                potential = row["conditional_eur"] - base
                row.update(gain_pct=row["gain_eur"] / base * 100 if abs(base) > .01 else np.nan,
                           positive_months=(rows.groupby(rows.date.str[:7]).gain_eur.sum() > 1e-5).sum(),
                           negative_months=(rows.groupby(rows.date.str[:7]).gain_eur.sum() < -1e-5).sum(),
                           wins=rows.gain_eur.gt(1e-5).sum(), losses=rows.gain_eur.lt(-1e-5).sum(),
                           awarded_days=rows.phase2_mwh.gt(1e-8).sum(), worst_eur=rows.net_eur.min(),
                           worst_date=rows.loc[rows.net_eur.idxmin(), "date"],
                           tail_eur=rows.net_eur.nsmallest(k).mean(), worst_change_eur=rows.gain_eur.min(),
                           worst_change_date=rows.loc[rows.gain_eur.idxmin(), "date"],
                           tail_change_eur=rows.gain_eur.nsmallest(k).mean(),
                           max_closing_error=rows.terminal_error_mwh.max(), opportunity_eur=potential,
                           incremental_share_pct=100 * row["gain_eur"] / potential if potential > .01 else np.nan)
                records.append(row)
    return pd.DataFrame(records)


def run(output, dispatch_path):
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a fresh output directory")
    ledger = ledgers()
    frame = inputs()
    refs = sources()
    records = []
    inputs_used = [Path(__file__), MFRR / "audit.json", ENTRY / "audit.json", CONTROL / "audit.json"]
    for label, rows in frame.groupby("date"):
        if label not in ledger[0].index:
            continue
        folder = dispatch_path / label
        report = load(folder, refs)
        inputs_used.append(folder / "audit.json")
        records.extend(evaluate(label, rows.reset_index(drop=True), *ledger, folder, report))
    daily = references(pd.DataFrame(records))
    summary = summaries(daily)
    audit = dict(inputs={str(p): fingerprint(p) for p in inputs_used}, outputs={})
    output.mkdir(parents=True)
    for name, result in (("daily", daily), ("comparison", summary)):
        path = output / f"{name}.csv"
        result.to_csv(path, index=False)
        audit["outputs"][path.name] = fingerprint(path)
    audit["seconds"] = perf_counter() - started
    (output / "audit.json").write_text(json.dumps(audit, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"{len(daily)} cases, {daily.date.nunique()} dates, {daily.loc[daily.common].date.nunique()} matched"
          f" in {audit['seconds']:.1f} seconds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--dispatch", type=Path, default=DISPATCH)
    args = parser.parse_args()
    run(args.output, args.dispatch)
