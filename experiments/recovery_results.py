"""Paired cash, exposure, timing and downside on fixed recovery study dates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from experiments import recovery_cohort as cohort
from experiments import recovery_coord_inputs as inputs
from experiments import recovery_coord_study as driver
from experiments import recovery_coord_verify as verify
from experiments import recovery_dispatch_study as recovery
from experiments import recovery_rolling as rolling
from experiments import mfrr_scheduled_replay as scheduled


OUT = cohort.OUT / "results-v2"
DESIGN = [cohort.OUT / name for name in ("coord-original-v2", "coord-revised-v2")]
RESTORE = cohort.OUT / "recovery-only-design-v1"
FIELDS = ["da_cash", "ida2_cash", "ida3_cash", "capacity", "energy_cash", "scheduled_cash", "imbalance_cash", "costs"]
PHYSICAL = ["da_mwh", "ida2_mwh", "ida3_mwh", "cap_up_mw_quarters", "cap_down_mw_quarters", "activated_mwh",
            "manual_mwh", "recovery_mwh"]
NAMES = ["cash_DA", "cash_IDA2", "cash_IDA3", "cash_aFRR capacity", "cash_aFRR energy", "cash_scheduled mFRR",
         "cash_Imbalance", "cash_Battery costs"]


def verified_receipts():
    result = {}
    for folder in [*DESIGN, rolling.OUT]:
        p = folder/"verified.json"
        record = json.loads(p.read_bytes())
        module = verify if folder != rolling.OUT else rolling
        if (record["report"] != fingerprint(folder/"audit.json") or record["code"] != fingerprint(Path(module.__file__))
                or record["schedules"] != (580 if folder != rolling.OUT else 872)):
            raise ValueError(f"{folder} has no matching independent checks")
        result[str(p)] = fingerprint(p)
    record = json.loads((RESTORE/"audit.json").read_bytes())
    if (fingerprint(Path(recovery.__file__)) != record["sources"][str(Path(recovery.__file__))]
            or any(fingerprint(RESTORE/k) != d for k, d in record["outputs"].items())):
        raise ValueError("Invalid historical-only restoration report")
    result[str(RESTORE/"audit.json")] = fingerprint(RESTORE/"audit.json")
    return result


def control_c_volume(quart, reference):
    """Rebuild the absolute closing residual from C's actual scheduled awards."""
    meta = cohort.receipts()["mfrr-replay-v2"]
    path = scheduled.OUTPUT / "orders.csv"
    if fingerprint(path) != meta["outputs"]["orders.csv"]:
        raise ValueError("Scheduled order tape changed")
    data = pd.read_csv(path, usecols=["date", "delivery_utc", "method", "scenario", "up_award_mw", "down_award_mw"])
    tape = data.loc[data.method.eq("protected") & data.scenario.eq("depth") & data.date.isin(reference.index)].copy()
    tape["delivery_utc"] = pd.to_datetime(tape.delivery_utc, utc=True)
    if not pd.DatetimeIndex(tape.delivery_utc).equals(pd.DatetimeIndex(quart.delivery_utc)):
        raise ValueError("Incorrect scheduled control dates")
    result = {}
    for label, rows in quart.assign(up=tape.up_award_mw.to_numpy(), down=tape.down_award_mw.to_numpy()).groupby("date"):
        start = int(np.flatnonzero(rows.recovery_period)[0])
        position = rows.scheduled_mwh.to_numpy()
        delta = (rows.up-rows.down).to_numpy()
        same = verify.same
        same(abs(delta).sum()/4., reference.at[label, "mfrr_mwh"], "C scheduled volume")
        buy, sell, _, _ = scheduled.shape(position, delta, rows.award_up_mw.to_numpy(), rows.award_down_mw.to_numpy())
        before = rows.soc_mwh.iloc[start-1]+(.95*buy[:start]-sell[:start]/.95).sum()
        old = (rows.exported_mwh-rows.imported_mwh).to_numpy()[start:]
        new = scheduled.recover(before, rows.closing_mwh.iat[0], old, spread=True)
        deviation = new-position[start:]
        rates = np.where(deviation > 0., rows.imbalance_up.to_numpy()[start:], rows.imbalance_down.to_numpy()[start:])
        same(rates@deviation, reference.at[label, "cash_Imbalance"], "C recovery", .0001)
        result[label] = abs(deviation).sum()
    return pd.Series(result)


def frozen(quart, cases, corrections):
    base = cases[cases.strategy.eq("A")].set_index("date").sort_index()
    totals = quart.groupby("date")
    orders = totals[["da_mwh", "ida2_filled_mwh", "ida3_filled_mwh", "deviation_mwh"]].agg(lambda x: x.abs().sum())
    common = pd.DataFrame(dict(da_mwh=orders.da_mwh, ida2_mwh=orders.ida2_filled_mwh, ida3_mwh=orders.ida3_filled_mwh,
                               cap_up_mw_quarters=totals.award_up_mw.sum(), cap_down_mw_quarters=totals.award_down_mw.sum(),
                               activated_mwh=totals.delivered_up_mwh.sum()+totals.delivered_down_mwh.sum(),
                               recovery_mwh=orders.deviation_mwh))
    for label in ("A", "C", "restore"):
        original = cases[cases.strategy.eq("C")].set_index("date").sort_index() if label == "C" else base
        for field in ("cash_Phase 2", "cash_Continuous", "cash_IDA1"):
            verify.same(original[field], 0., field)
        frame = common.join(original[NAMES].rename(columns=dict(zip(NAMES, FIELDS))))
        frame["manual_mwh"] = original.mfrr_mwh
        frame["seconds"] = original.component_seconds
        frame["net_eur"] = original.net_eur
        if label == "restore":
            c = corrections.set_index("date").loc[frame.index]
            verify.same(c.baseline_eur, frame.net_eur, "baseline cash")
            frame["costs"] += c.wear_change_eur
            frame["imbalance_cash"] += c.imbalance_change_eur
            frame["net_eur"] = c.net_eur
            frame["recovery_mwh"] += c.revised_mwh-c.original_mwh
            frame["seconds"] += c.apply_seconds
        if label == "C":
            frame["recovery_mwh"] = control_c_volume(quart, original)
        yield frame.assign(branch=label, scenario="base").rename_axis("date").reset_index()


def paired():
    evidence = verified_receipts()
    rows, old = cohort.inputs()
    later, restoration = rolling.read(rolling.OUT)
    experimental = [later]
    for folder, name in zip(DESIGN, rolling.BRANCHES, strict=True):
        data, audit = driver.read(folder)
        if audit["revised"] != (name == "coord-revised"):
            raise ValueError("Mislabeled trial")
        experimental.append(data.assign(branch=name))
    trials = pd.concat(experimental)
    records = trials[["date", "branch", "scenario", "net_eur", *FIELDS, *PHYSICAL]].copy()
    records["seconds"] = trials.end_to_end_seconds
    corrections = pd.concat([pd.read_csv(RESTORE/"daily.csv"), restoration])
    paired = pd.concat([*frozen(rows, old, corrections), records], ignore_index=True)
    paired = paired.sort_values(["branch", "scenario", "date"])
    if paired.duplicated(["branch", "scenario", "date"]).any() or len(paired) != 11*254:
        raise ValueError("Incomplete comparison")
    for _, group in paired.groupby(["branch", "scenario"]):
        cohort.verify_development(group.date, cohort.protocol()["development"])
    verify.same(paired.net_eur, paired[FIELDS].sum(axis=1), "net")
    paired["month"] = paired.date.str[:7]
    paired["period"] = np.where(paired.date.isin(inputs.labels("design")), "design", "rolling")
    for label in ("A", "C"):
        control = paired[paired.branch.eq(label)].set_index("date").loc[paired.date]
        paired[label+"_gain"] = paired.net_eur-control.net_eur.to_numpy()
        paired[label+"_activation_delta"] = (paired.activated_mwh+paired.manual_mwh -
                                              (control.activated_mwh+control.manual_mwh).to_numpy())
    return paired, trials, corrections, evidence


def uncertainty(changes):
    n = len(changes)
    starts = np.random.default_rng(20261220).integers(n, size=(10000, int(np.ceil(n/7)), 1))
    sample = ((starts+np.arange(7)) % n).reshape(10000, -1)[:, :n]
    return np.quantile(np.asarray(changes)[sample].sum(axis=1), [.025, .975])


def publication_audit(paired_days):
    """Public position evidence, directional payments and available DA inventory."""
    data, _ = cohort.inputs()
    daily = paired_days.loc[paired_days.scenario.eq("base")].set_index(["branch", "date"])
    records = []
    for segment in ("design", "rolling"):
        snapshots = []
        for folder in DESIGN if segment == "design" else [rolling.OUT]*2:
            snapshots.append(json.loads((folder/"audit.json").read_bytes()))
        for day in inputs.labels(segment):
            block = data[data.date.eq(day)]
            issue = pd.Timestamp(block.da_known_at.iat[0])
            schedules = {"A": (block.da_mwh.to_numpy(), block[["capacity_up_eur", "capacity_down_eur"]].sum().to_numpy(),
                               block[["bid_up_mw", "bid_down_mw"]].sum().to_numpy(),
                               block[["delivered_up_mwh", "delivered_down_mwh"]].sum().to_numpy())}
            for name, folder, report in zip(rolling.BRANCHES, DESIGN, snapshots, strict=True):
                source, key = (folder, "base_") if segment == "design" else (rolling.OUT, name+"_base_")
                path = source/f"{day}.npz"
                digest = report["witnesses"][day] if segment == "design" else report["outputs"][path.name]
                if fingerprint(path) != digest:
                    raise ValueError("Changed DA, activation or capacity history")
                with np.load(path, allow_pickle=False) as archive:
                    schedules[name] = (archive[key+"da"], *(archive[key+k].sum(axis=0) for k in
                                                           ("capacity", "cap_bid", "delivered")))
            for name, (schedule, paid, offers, duty) in schedules.items():
                entry = daily.loc[name, day]
                verify.same(paid.sum(), entry.capacity, "directional capacity")
                verify.same(duty.sum(), entry.activated_mwh, "directional activation")
                soc = block.opening_mwh.iat[0]+np.cumsum(.95*np.maximum(0., -schedule)-np.maximum(0., schedule)/.95)
                verify.same(soc[-1], block.closing_mwh.iat[0], "nominal DA handoff")
                active = block.delivery_utc.loc[abs(schedule) > 1e-7]
                first = active.min()
                records.append(dict(date=day, period=segment, branch=name, first_dispatch=first, proxy_issue=issue,
                                    opening_mwh=block.opening_mwh.iat[0], closing_mwh=block.closing_mwh.iat[0],
                                    da_before_last_five=soc[90], up_capacity=paid[0], down_capacity=paid[1],
                                    up_bids=offers[0], down_bids=offers[1], up_mwh=duty[0], down_mwh=duty[1],
                                    up_awards=entry.cap_up_mw_quarters, down_awards=entry.cap_down_mw_quarters,
                                    net_eur=entry.net_eur, gain=entry.A_gain,
                                    missing=bool(pd.isna(issue)), movement=bool(len(active)),
                                    unconfirmed=bool(len(active) and (pd.isna(issue) or issue >= first)),
                                    delayed_unconfirmed=bool(len(active) and (pd.isna(issue) or
                                                               issue+pd.Timedelta(minutes=20) >= first))))
    return pd.DataFrame(records)


def summary(frame, period):
    results = []
    for (branch, scenario), df in frame.groupby(["branch", "scenario"]):
        df = df.sort_values("date")
        months = df.groupby("month").A_gain.sum()
        count = len(df)
        profit = df.net_eur.sum()
        gain = df.A_gain.sum()
        low, high = uncertainty(df.A_gain)
        tail = int(np.ceil(.10*count))
        reference = df.net_eur-df.A_gain
        result = dict(branch=branch, scenario=scenario, period=period, start=df.date.min(), end=df.date.max(),
                      days=count, net_eur=profit, gain=gain, gain_percent=100.*gain/reference.sum(),
                      vs_C=df.C_gain.sum(), vs_C_percent=100.*df.C_gain.sum()/(profit-df.C_gain.sum()),
                      stress=gain-10.*df.A_activation_delta.sum(),
                      adverse_only=gain-10.*df.A_activation_delta.clip(lower=0.).sum(),
                      positive=int((months > .005).sum()), months=len(months), excluding_best=gain-months.max(),
                      worst_day=df.loc[df.net_eur.idxmin(), "date"], worst_eur=df.net_eur.min(),
                      worst_decile=df.net_eur.nsmallest(tail).mean(), paired_worst=df.A_gain.min(),
                      losses=int((df.A_gain < -.005).sum()), low=low, high=high,
                      mean_mw=(df.cap_up_mw_quarters+df.cap_down_mw_quarters).sum()/(96*count),
                      **df[[*FIELDS, *PHYSICAL, "seconds"]].sum(min_count=1).to_dict())
        results.append(result)
    return pd.DataFrame(results)


def run(output):
    cohort.require_local_execution()
    if output.exists():
        raise FileExistsError("Use a new report directory")
    df, trials, corrections, evidence = paired()
    monthly = df.groupby(["branch", "scenario", "month"])[["net_eur", "A_gain", "C_gain", *FIELDS, *PHYSICAL,
                                                          "seconds"]].sum(min_count=1).reset_index()
    total = pd.concat([summary(df, "all"), *(summary(k, name) for name, k in df.groupby("period"))])
    health = ["eligible", "manual_ready", "max_update_seconds", "da_seconds", "max_repair_seconds", "manual_start_seconds",
              "backup_seconds", "capacity_seconds", "ida2_seconds", "ida3_seconds", "end_to_end_seconds", "terminal_error",
              "repair_fallbacks", "da_status", "capacity_status", "ida2_status", "ida3_status"]
    output.mkdir(parents=True)
    for name, data in [("daily", df), ("monthly", monthly), ("totals", total), ("restoration", corrections),
                       ("confirmations", publication_audit(df)),
                       ("health", trials[["date", "branch", "scenario", *health]])]:
        data.to_csv(output/f"{name}.csv", index=False)
    write_json(output/"audit.json", dict(sources=evidence, code=fingerprint(Path(__file__)),
                                         outputs={p.name: fingerprint(p) for p in output.iterdir()}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
