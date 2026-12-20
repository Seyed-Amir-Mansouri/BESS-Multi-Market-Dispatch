"""Design-window recovery baseline, fixed original wholesale and balancing decisions."""

import argparse
from pathlib import Path
from time import perf_counter

import gurobipy as gp
import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_cohort as cohort
from experiments import recovery_dispatch as control


def evaluate(rows, env):
    flag = rows.recovery_period.to_numpy()
    start = int(np.flatnonzero(flag)[0])
    tail = rows.iloc[start:]
    if (start == 0 or not flag[start:].all() or tail[["award_up_mw", "award_down_mw"]].abs().max().max() > 1e-8
            or tail[["delivered_up_mwh", "delivered_down_mwh"]].abs().max().max() > 1e-8):
        raise ValueError("Closing adjustments require a confirmed obligation-free window")
    window = control.Window(rows.soc_mwh.iat[start-1], rows.closing_mwh.iat[0], tail.scheduled_mwh.to_numpy())
    original = control.late(window)
    if not np.allclose(original, tail.exported_mwh-tail.imported_mwh, atol=1e-6, rtol=0.):
        raise ValueError("Original dispatch differs from archived meter")
    begin = perf_counter()
    actions, latency, failures = control.replay(window)
    elapsed = perf_counter()-begin
    # Hold the outcome tape back until after the final correction.
    rates = tail[["imbalance_up", "imbalance_down"]].to_numpy()
    old_cash, old_wear = control.settlement(window, original, rates)
    cash, wear = control.settlement(window, actions, rates)
    best, witness, bound = control.oracle(window, rates, env)
    if (abs(old_cash-tail.cash_Imbalance.sum()) > 1e-5 or abs(old_wear+tail.wear_eur.sum()) > 1e-5
            or max(old_cash+old_wear, cash+wear) > bound+.001):
        raise ValueError("Unverified costs, settlement or reference")
    ledger = rows.copy()
    at = tail.index
    deviation = actions-window.schedule
    ledger.loc[at, "exported_mwh"] = np.maximum(0., actions)
    ledger.loc[at, "imported_mwh"] = np.maximum(0., -actions)
    ledger.loc[at, "soc_mwh"] = window.soc-np.cumsum(control.stored(actions))
    ledger.loc[at, "deviation_mwh"] = deviation
    ledger.loc[at, "cash_Imbalance"] = deviation*np.where(deviation > 0., rates[:, 0], rates[:, 1])
    ledger.loc[at, "wear_eur"] = np.maximum(0., actions)*5.
    ledger.loc[at, "cash_Battery costs"] = -ledger.loc[at, "wear_eur"]-ledger.loc[at, "final_import_fee_eur"]
    ledger.loc[at, "net_eur"] = ledger.loc[at, cohort.CASH].sum(axis=1)
    cohort.independent_meter(ledger)
    fixed = rows.net_eur.sum()-old_cash-old_wear
    net = fixed+cash+wear
    if abs(net-ledger.net_eur.sum()) > 1e-5:
        raise ValueError("Replayed strategy net failed reconciliation")
    metrics = dict(date=rows.date.iat[0], month=rows.date.iat[0][:7], baseline_eur=rows.net_eur.sum(),
                   net_eur=net, change_eur=net-rows.net_eur.sum(), imbalance_change_eur=cash-old_cash,
                   wear_change_eur=wear-old_wear, feasible_eur=fixed+max(witness, old_cash+old_wear, cash+wear),
                   upper_eur=fixed+bound, original_mwh=abs(original-window.schedule).sum(),
                   revised_mwh=abs(deviation).sum(), max_mw=4.*max(abs(deviation)),
                   original_max_mw=4.*max(abs(original-window.schedule)),
                   apply_seconds=elapsed, max_decision_seconds=max(latency), failures=len(failures),
                   terminal_error_mwh=abs(ledger.soc_mwh.iat[-1]-window.target))
    trace = tail[["date", "delivery_utc", "scheduled_mwh"]].assign(original=original, revised=actions, oracle=best,
                                                                 seconds=latency)
    return metrics, trace


def run(output):
    cohort.require_local_execution()
    started = perf_counter()
    if output.exists():
        raise FileExistsError("Use a new report directory")
    rows, _ = cohort.inputs()
    first, last = cohort.protocol()["development"]["initial_design"]
    training = rows[rows.date.between(first, last)]
    if training.date.nunique() != 145:
        raise ValueError("Unexpected design cohort")
    metrics, traces = [], []
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        for _, group in training.groupby("date"):
            row, trace = evaluate(group, env)
            metrics.append(row)
            traces.append(trace)
    daily = pd.DataFrame(metrics)
    output.mkdir(parents=True)
    daily.to_csv(output/"daily.csv", index=False)
    pd.concat(traces).to_csv(output/"decisions.csv", index=False)
    fields = [k for k in daily if k.endswith("_eur")]
    daily.groupby("month")[fields].sum().to_csv(output/"monthly.csv")
    inputs = [Path(__file__), Path(control.__file__), Path(cohort.__file__), cohort.PROTOCOL]
    write_json(output/"audit.json", dict(sources={str(f): fingerprint(f) for f in inputs},
                                         outputs={p.name: fingerprint(p) for p in output.iterdir()},
                                         seconds=perf_counter()-started))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=cohort.OUT / "recovery-only-design-v1")
    run(parser.parse_args().output)
