"""Verify every saved reserve-only schedule with a separate physical and cash calculation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_afrr_standalone as study
from experiments import recovery_afrr_study as driver
from experiments import recovery_capacity_books as books
from experiments import recovery_cohort as cohort


KEY = ["policy", "guard", "objective"]
TOTALS = ["published_eur", "displaced_eur", "service_quarters", "up_capacity_eur", "down_capacity_eur",
          "capacity_eur", "energy_eur", "up_energy_eur", "down_energy_eur", "imbalance_eur", "wear_eur",
          "net_eur", "transfer_eur", "including_transfer_eur", "stressed_eur", "upper_eur", "up_mw_quarters",
          "down_mw_quarters", "up_mwh", "down_mwh", "activated_mwh", "recovery_mwh", "recovery_import_mwh",
          "recovery_export_mwh", "seconds"]


def check(day, awards, record):
    """Use explicit flow equations and a reverse fill of the closing slots."""
    stress = study.validate(day, record["guard"], awards)
    eta = .95
    up, down = (awards * day.fractions / 4.).T
    opening, closing = day.battery.initial_soc_mwh, day.battery.target_soc_mwh
    soc = opening + np.cumsum(eta * (np.maximum(-day.da, 0.) + down) - (np.maximum(day.da, 0.) + up) / eta)
    error = soc[-1] - closing
    export = max(error, 0.) * eta
    buy = max(-error, 0.) / eta
    left = export - buy
    repair = 0.
    for rate_up, rate_down in day.settlement[day.end:][::-1]:
        step = np.clip(left, -5., 5.)
        repair += step * (rate_up if step > 0 else rate_down)
        left -= step
    if (abs(left) > 1e-7 or soc.min() < -1e-7 or soc.max() > 40. + 1e-7 or
            not np.isclose(soc[day.first], closing + down[day.first]*eta - up[day.first]/eta,
                           atol=1e-7, rtol=0.)):
        raise ValueError("Independent stored energy or closing power check failed")
    intervals, sides = np.nonzero(awards)
    sizes = awards[intervals, sides]
    payments = day.payments[intervals, sides, sizes]
    capacity = payments.sum()
    up_cash = up @ day.rates[:, 0]
    down_cash = -down @ day.rates[:, 1]
    wear = -5.*(up.sum() + export)
    net = capacity + up_cash + down_cash + wear + repair
    expected = dict(**study.screens(day), capacity_eur=capacity, up_capacity_eur=payments[sides == 0].sum(),
                    down_capacity_eur=payments[sides == 1].sum(), up_energy_eur=up_cash, down_energy_eur=down_cash,
                    energy_eur=up_cash + down_cash, up_mwh=up.sum(), down_mwh=down.sum(), activated_mwh=up.sum()+down.sum(),
                    recovery_mwh=export + buy, recovery_export_mwh=export, recovery_import_mwh=buy,
                    imbalance_eur=repair, wear_eur=wear, net_eur=net, transfer_eur=day.transfer,
                    including_transfer_eur=net+day.transfer, stressed_eur=net-10.*(export+buy+up.sum()+down.sum()),
                    up_mw_quarters=awards[:, 0].sum(), down_mw_quarters=awards[:, 1].sum(),
                    up_stress_mwh=stress[0], down_stress_mwh=stress[1], missed_mwh=0., terminal_error_mwh=0.)
    firm = bool(np.all((awards * study.SHIFT).sum(axis=0) <= day.margins + 1e-7))
    value = net if record["objective"] == "net" else capacity
    if (record["eligible"] != day.eligible or record["firm"] != firm
            or not np.isfinite([record["upper_eur"], record["seconds"]]).all()
            or record["upper_eur"] < value - 1e-5 or record["seconds"] < 0
            or any(not np.isclose(v, record[k], atol=1e-5, rtol=0.) for k, v in expected.items())):
        raise ValueError(f"{day.label} failed stored metrics verification")


def summary(records, monthly=False):
    key = KEY + (["month"] if monthly else [])
    result = []
    for group, df in records.groupby(key):
        tail = df.net_eur.nsmallest(int(np.ceil(len(df)*.1))).mean()
        total = df[TOTALS].sum().to_dict()
        mw = total["up_mw_quarters"] + total["down_mw_quarters"]
        result.append(dict(zip(key, group), **total, days=len(df), eligible=int(df.eligible.sum()),
                           mw_per_quarter=mw/(96*len(df)), nonfirm_days=int((~df.firm).sum()),
                           worst_eur=df.net_eur.min(), worst_decile_eur=tail, positive_days=int((df.net_eur > .005).sum()),
                           time_limits=int(df.status.eq("time limit").sum())))
    return pd.DataFrame(result)


def report(folder, output):
    cohort.require_local_execution()
    inputs = driver.sources()
    series, _ = cohort.inputs()
    archive = books.load()
    if output.exists():
        raise FileExistsError("Use a new report directory")
    records, hashes = [], {}
    constraints = set()
    elapsed = 0.
    for label, rows in series.groupby("date"):
        path = folder / f"{label}.json"
        card = json.loads(path.read_bytes())
        witness = folder / f"{label}.npz"
        if (card["date"] != label or card["sources"] != inputs or card["sha256"] != fingerprint(witness)):
            raise ValueError(f"Incompatible witness for {label}")
        hashes[label] = fingerprint(path)
        constraints.add((card["budget"], tuple(card["solver"])))
        elapsed += card["seconds"]
        with np.load(witness, allow_pickle=False) as data:
            schedules = data["awards"]
        keys = [(p, g, o) for p in study.POLICIES for g in study.GUARDS for o in driver.OBJECTIVES]
        if schedules.shape != (len(keys), len(rows), 2) or len(card["results"]) != len(keys):
            raise ValueError("Incomplete reserve-only hindsight")
        days = {p: study.prepare(rows, archive[label], p) for p in study.POLICIES}
        for key, awards, rec in zip(keys, schedules, card["results"], strict=True):
            if tuple(rec[k] for k in KEY) != key or rec["date"] != label:
                raise ValueError("Unexpected policy, guard, objective or date")
            check(days[key[0]], awards, rec)
            records.append(dict(rec, month=label[:7]))
    if len(constraints) != 1:
        raise ValueError("Different time limits or solver versions")
    daily = pd.DataFrame(records)
    wide = daily.pivot(index=["date", "policy"], columns=["guard", "objective"])
    for guard in study.GUARDS:
        for obj, fld in (("gross", "capacity_eur"), ("net", "net_eur")):
            feasible = wide[fld, guard, obj]
            if ((feasible > wide["upper_eur", "reachable", obj] + .002).any()
                    or (feasible > wide["upper_eur", guard, obj] + .002).any()):
                raise ValueError("Feasible witness exceeds a bound under weaker limits")
        if ((wide["capacity_eur", guard, "net"] > wide["upper_eur", guard, "gross"] + .002).any()
                or (wide["net_eur", guard, "gross"] > wide["net_eur", guard, "net"] + .002).any()
                or (wide["capacity_eur", guard, "gross"] > wide["displaced_eur", guard, "gross"]+.002).any()):
            raise ValueError("Inconsistent capacity or net bound")
    output.mkdir(parents=True)
    outputs = {}
    for name, data in [("daily", daily), ("monthly", summary(daily, True)), ("total", summary(daily))]:
        target = output / f"{name}.csv"
        data.to_csv(target, index=False)
        outputs[target.name] = fingerprint(target)
    budget, solver = constraints.pop()
    write_json(output / "audit.json", dict(inputs=inputs, report=fingerprint(Path(__file__)), receipts=hashes,
                                           seconds=elapsed, budget=budget, solver=list(solver), outputs=outputs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=driver.OUT)
    parser.add_argument("--output", type=Path, default=cohort.OUT / "afrr-report-v1")
    args = parser.parse_args()
    report(args.folder, args.output)
