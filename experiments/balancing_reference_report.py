"""Audit portfolio witnesses and bracket total perfect-foresight profit for each action set."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments import balancing_opportunity_bounds as ceilings
from experiments.balancing_control_trace import ROOT, require_local_execution
from experiments.balancing_reference_run import OUTPUT as RUNS, check_day, comparisons, manifest
from experiments.mfrr_positions import checked
from experiments.mfrr_scheduled_replay import ETA, account, clocks, inputs, settle, tape
from experiments.phase2_comparison import MF, MONEY, P2, ledgers
from experiments.phase2_policy import Ladder, execute, inventory, limits, outcomes
from experiments.phase2_study import evidence


BOUNDS = ROOT / "portfolio-ceilings-v1"
OUTPUT = ROOT / "portfolio-report-v1"
TOLERANCE = .02


def unilateral_stress(rows):
    """Necessary independent-fill checks on filled lots alone, before reserve stresses."""
    plan = rows.da_mwh.to_numpy()
    opening, closing = rows.opening_mwh.iat[0], rows.closing_mwh.iat[0]
    start = int(np.flatnonzero(rows.recovery_period)[0])
    late = len(rows) - start
    result = {}
    for market in ("ida2", "ida3"):
        fills = rows[market + "_filled_mwh"].to_numpy()
        physical, buffer = True, True
        for side in (-1, 1):
            trial = plan + np.where(fills * side > 0., fills, 0.)
            soc = inventory(trial, opening)
            physical &= bool(np.max(np.abs(trial)) <= 5.000001 and soc.min() >= -1e-6 and soc.max() <= 40.000001
                             and closing - late * 5 * ETA - 1e-6 <= soc[start-1] <= closing + late * 5 / ETA + 1e-6)
            buffer &= bool(abs(soc[-1] - closing) <= 2.000001)
        result[market + "_physical"] = physical
        result[market + "_buffer"] = buffer
        plan = plan + fills
    return result


def verify_trace(group, witness, rows, book, market):
    """Reconstruct market cash, ramp transfer, battery wear and handoffs from saved columns."""
    trace = group.reset_index(drop=True)
    if not trace.delivery_utc.equals(rows.delivery_utc):
        raise ValueError("Quarter alignment failure")
    da = trace.original_da_mwh.to_numpy()
    fill = trace.phase2_fill_mwh.to_numpy()
    if (not np.allclose(da + fill, trace.da_mwh, atol=1e-7, rtol=0.)
            or not np.allclose(trace.da_mwh + trace.ida2_filled_mwh + trace.ida3_filled_mwh,
                               trace.scheduled_mwh, atol=1e-7, rtol=0.)
            or abs(trace.opening_mwh.iat[0] - rows.opening_mwh.iat[0]) > 1e-7
            or abs(trace.closing_mwh.iat[0] - rows.closing_mwh.iat[0]) > 1e-7
            or abs(inventory(da, rows.opening_mwh.iat[0])[-1] - rows.closing_mwh.iat[0]) > 1e-6
            or np.max(np.abs(da)) > 5.000001):
        raise ValueError("Broken contract or inventory handoff")
    paid = 0.
    if witness["redispatch"]:
        for t, pos in enumerate(da):
            floor, ceiling = limits(rows.price_eur_mwh.min() < 1)
            bid = Ladder("up" if pos < 0 else "down", abs(pos), trace.phase2_offer_mwh.iat[t],
                         trace.phase2_price.iat[t], ceiling if pos < 0 else floor)
            amount, payment, residual = execute(bid, book[t], "verified")
            if abs(fill[t] - amount) > 1e-6 or abs(residual) > 1e-7:
                raise ValueError("Changed redispatch execution")
            paid += payment
    elif np.abs(fill).sum() > 1e-7:
        raise ValueError("Redispatch on a day without access")

    up, down = trace.delivered_up_mwh, trace.delivered_down_mwh
    if (np.max(np.abs(up - np.where(up > 1e-10, trace.award_up_mw * rows.profile_up * .25, 0.))) > 1e-6
            or np.max(np.abs(down - np.where(down > 1e-10, trace.award_down_mw * rows.profile_down * .25, 0.))) > 1e-6):
        raise ValueError("aFRR calls differ from the frozen delivery profile")
    before = witness["cash"]
    checks = {"cash_DA": rows.price_eur_mwh @ da, P2: paid, MF: 0.,
              "cash_Imbalance": trace.cash_Imbalance.sum(), "cash_Battery costs": trace["cash_Battery costs"].sum(),
              "cash_aFRR energy": up @ rows.rate_up - down @ rows.rate_down, "cash_IDA1": 0., "cash_Continuous": 0.}
    energy = trace.opening_mwh.iat[0] + np.cumsum(ETA * trace.imported_mwh - trace.exported_mwh / ETA)
    if (not np.allclose(energy, trace.soc_mwh, rtol=0., atol=1e-6) or energy.min() < -1e-6
            or energy.max() > 40.000001 or abs(energy.iat[-1] - trace.closing_mwh.iat[0]) > 1e-6
            or any(abs(v - before[k]) > 1e-4 for k, v in checks.items())):
        raise ValueError("Reference market cash or inventory does not reconcile")
    gate = clocks(trace)
    meter = account(trace.assign(net_eur=sum(before.values()) / len(trace)), gate)
    awards = trace[["mfrr_up_mw", "mfrr_down_mw"]].to_numpy()
    rates, volume, depth, missing = market
    if (missing or (awards > np.minimum(volume, depth)).any() or (not gate.ready and awards.any())
            or (witness["status"] == "after IDA3 only" and awards[~(gate.decisions > gate.release)].any())):
        raise ValueError("Unobservable mFRR assignment")
    extra = settle(meter, awards, rates, spread=True)
    after = before.copy()
    after[MF] = extra["mfrr_cash_eur"]
    after["cash_Imbalance"] += extra["recovery_delta_eur"]
    after["cash_Battery costs"] += extra["wear_delta_eur"]
    if (any(abs(after[k] - witness["combined"][k]) > 1e-4 for k in MONEY)
            or abs(extra["closing_mwh"] - rows.closing_mwh.iat[0]) > 1e-6):
        raise ValueError("Changed mFRR cash or terminal energy")


def check_paths(report, parent, bound, rows, book, folder):
    paths = report["paths"]
    expected = {"base_ordinary", "phase2_ordinary"}
    if report["access"]:
        expected.add("base_reserve")
        if report["timely"]:
            expected.add("phase2_reserve")
    if set(paths) != expected or report["access"] != parent.capacity_access:
        raise ValueError("Incorrect reserve access")
    traces = pd.read_csv(folder / "traces.csv.gz", parse_dates=["delivery_utc"])
    groups = dict(tuple(traces.groupby("branch")))
    if set(groups) != {name for name, path in paths.items() if "cash" in path}:
        raise ValueError("Missing or repeated reference path")
    records, market = outcomes(book), tape(rows)
    stresses = {}
    for name, path in paths.items():
        if (path["reserve"] != name.endswith("_reserve") or path["redispatch"] != name.startswith("phase2")
                or not np.isfinite(path["upper"])):
            raise ValueError("Invalid reference branch or bound")
        if "cash" in path:
            verify_trace(groups[name], path, rows, records, market)
            stresses[name] = unilateral_stress(groups[name])
            net = sum(path["cash"].values())
            overlay = sum(path["combined"].values()) - net
            if (net > path["upper"] + TOLERANCE or overlay < -1e-5
                    or overlay > increment(path, bound) + 1e-5):
                raise ValueError("Feasible result outside a reference bound")
    return stresses


def increment(path, bound):
    if not bound.possible:
        return 0.
    return bound.reserve_pending if path["reserve"] else bound.ordinary_pending


def bracket(report, parent, bound, candidates, redispatch, mfrr):
    """Combine valid incumbents and dual bounds. A late PDVP can remove reserve access."""
    paths = report["paths"]
    eligible = {name: p for name, p in paths.items() if p["redispatch"] == redispatch}
    upper = max(p["upper"] + (increment(p, bound) if mfrr else 0.) for p in eligible.values())
    if not redispatch:
        extra = max(increment(p, bound) for p in eligible.values()) if mfrr else 0.
        upper = min(upper, parent.upper_eur + extra)
    feasible = {name: row[MONEY].to_dict() for name, row in candidates.iterrows()}
    # A remains available with a defensive two-block ladder only when
    # waiting for PDVP does not curtail access to the capacity auction.
    if not redispatch or report["timely"] or not report["access"]:
        feasible["archived control reference"] = {k: parent.get(k, 0.) for k in MONEY}
    for name, path in paths.items():
        if "cash" not in path:
            continue
        if not redispatch and path["redispatch"]:
            continue
        if redispatch and not report["timely"] and path["reserve"]:
            continue
        feasible[name] = path["combined" if mfrr else "cash"]
    best = max(feasible, key=lambda name: sum(feasible[name].values()))
    cash = feasible[best]
    lower = sum(cash.values())
    if not np.isfinite([lower, upper]).all() or upper < max(lower, candidates.conditional_eur.max()) - TOLERANCE:
        raise ValueError(f"{report['date']} upper {upper} below feasible {lower} or conditional {candidates.conditional_eur.max()}")
    return dict(witness=best, lower_eur=lower, upper_eur=max(upper, lower), **{f"pf_{k}": cash[k] for k in MONEY})


def day_results(report, parent, bound, cases):
    for access in ("base", "public", "private"):
        included = access == "private" or (access == "public" and report["public"])
        for mfrr in (False, True):
            if access == "base":
                names = ["C", "Reserve weighting + mFRR"] if mfrr else ["A", "Reserve weighting"]
            else:
                names = [f"E {access}", f"F {access}"] if mfrr else [f"D {access}"]
                if not cases.loc[names, "submitted"].eq(included).all():
                    raise ValueError("Phase 2 access changed")
            # Any permitted rule can be a lower bound. Keep the same set of
            # witnesses across identical markets and allow uncompetitive mFRR.
            if not included:
                options = ["A", "Reserve weighting"] + (["C", "Reserve weighting + mFRR"] if mfrr else [])
            else:
                options = [f"D {access}"] + ([f"E {access}", f"F {access}"] if mfrr else [])
            result = bracket(report, parent, bound, cases.loc[options], included, mfrr)
            for name in names:
                row = cases.loc[name]
                yield dict(**row.to_dict(), strategy=name, **result, reserve_access=bool(
                    report["access"] and (not included or report["timely"])), reference_seconds=report["seconds"])


def totals(group):
    items = ["net_eur", "baseline_eur", "lower_eur", "upper_eur", "component_seconds", "reference_seconds",
             "gain_eur", "conditional_eur", "phase2_mwh", "mfrr_mwh", *MONEY, *[f"pf_{k}" for k in MONEY]]
    result = group[items].sum().to_dict()
    count = max(1, int(np.ceil(len(group) / 10)))
    result.update(days=len(group), first=group.date.min(), last=group.date.max(),
                  worst_eur=group.net_eur.min(), worst_date=group.loc[group.net_eur.idxmin(), "date"],
                  worst_decile_eur=group.net_eur.nsmallest(count).mean(), reserve_days=group.reserve_access.sum(),
                  improved_months=(group.groupby(group.date.str[:7]).gain_eur.sum() > 1e-5).sum(),
                  declined_months=(group.groupby(group.date.str[:7]).gain_eur.sum() < -1e-5).sum())
    return result



def compare(frame):
    result = frame.copy()
    result["gap_low_eur"] = result.lower_eur - result.net_eur
    result["gap_high_eur"] = result.upper_eur - result.net_eur
    result["gain_pct"] = 100. * result.gain_eur / result.baseline_eur.where(result.baseline_eur > 0)
    # Negative daily results can reverse the order. Suppress non-economic ratios.
    positive = result.net_eur.ge(0.) & result.lower_eur.gt(0.)
    result["capture_low_pct"] = 100. * result.net_eur / result.upper_eur.where(positive)
    result["capture_high_pct"] = 100. * result.net_eur / result.lower_eur.where(positive)
    if (not np.allclose(result[[f"pf_{k}" for k in MONEY]].sum(axis=1), result.lower_eur, rtol=0., atol=1e-5)
            or (result.gap_low_eur < -TOLERANCE).any()
            or (result.gap_high_eur < result.gap_low_eur - 1e-6).any()):
        raise ValueError("Inconsistent gap or market contributions")
    return result


def run(output):
    require_local_execution()
    start = perf_counter()
    cases, archived = comparisons()
    sources = manifest()
    receipt = json.loads((BOUNDS / "audit.json").read_bytes())
    if receipt["inputs"] != {**sources, str(Path(ceilings.__file__)): fingerprint(Path(ceilings.__file__))}:
        raise ValueError("The opportunity calculation used different inputs")
    bound = checked(BOUNDS / "daily.csv", receipt["outputs"]).set_index("date")
    if not bound.index.equals(archived.index):
        raise ValueError("Missing daily bounds")
    private, public, _, _ = ledgers()
    data = inputs()
    frame, _ = evidence()
    results, logs, opportunities, receipts = [], [], [], {}
    for label, parent in archived.iterrows():
        folder = RUNS / label
        report = check_day(folder, sources)
        if (not private.at[label, "submit"] or report["public"] != public.at[label, "submit"]
                or report["timely"] != public.at[label, "reserve_ready"]):
            raise ValueError("Phase 2 gate mismatch")
        receipts[label] = fingerprint(folder / "audit.json")
        base = data.loc[data.date.eq(label)].reset_index(drop=True)
        book = frame.loc[frame.date.eq(label)].reset_index(drop=True)
        window = bound.loc[label]
        stresses = check_paths(report, parent, window, base, book, folder)
        if not all(unilateral_stress(base).values()):
            raise ValueError("A failed an independent-fill condition")
        day = cases.loc[cases.date.eq(label)].set_index("strategy")
        results.extend(day_results(report, parent, window, day))
        for name, trial in report["paths"].items():
            logs.append(dict(date=label, branch=name, seconds=trial["seconds"], status=trial["status"],
                             upper_eur=trial["upper"], net_eur=sum(trial["cash"].values()) if "cash" in trial else None,
                             extended_eur=sum(trial["combined"].values()) if "combined" in trial else None,
                             **stresses.get(name, {})))
        potential = {}
        for mode in ("gross_depth", "residual", "pending"):
            options = [window[f"ordinary_{mode}"]]
            if report["access"]:
                options.append(window[f"reserve_{mode}"])
            potential[mode] = max(options)
            potential["timed_" + mode] = max(options) if window.possible else 0.
        opportunities.append(dict(date=label, quarters=len(base), public=report["public"],
                                  timely=report["timely"], mfrr_possible=window.possible,
                                  phase2_best_eur=window.program_best_eur, phase2_fixed_eur=window.program_fifteen_eur,
                                  **potential))
    daily = compare(pd.DataFrame(results))
    if (len(daily) != len(cases) or daily.duplicated(["date", "strategy"]).any()
            or daily.date.nunique() != 254):
        raise ValueError("Unmatched daily comparison")
    summary, monthly = [], []
    for name, group in daily.groupby("strategy", sort=False):
        summary.append(dict(strategy=name, **totals(group)))
        for month, rows in group.groupby(group.date.str[:7]):
            monthly.append(dict(strategy=name, month=month, **totals(rows)))
    output.mkdir(parents=True, exist_ok=False)
    digests = {}
    for name, table in (("summary", compare(pd.DataFrame(summary))), ("monthly", compare(pd.DataFrame(monthly))),
                        ("daily", daily), ("branches", pd.DataFrame(logs)), ("opportunity", pd.DataFrame(opportunities))):
        target = output / f"{name}.csv"
        atomic_write(target, table.to_csv(index=False, float_format="%.8f").encode())
        digests[target.name] = fingerprint(target)
    write_json(output / "audit.json", dict(inputs={**sources, str(Path(__file__)): fingerprint(Path(__file__)),
                                                  str(BOUNDS / "audit.json"): fingerprint(BOUNDS / "audit.json")},
                                           dates=receipts, outputs=digests, seconds=perf_counter() - start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
