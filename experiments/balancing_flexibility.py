"""Ex-post single-quarter physical headroom of the frozen control. No trade or revenue forecast."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.dispatch import Battery
from bess_optimizer.omie import atomic_write
from bess_optimizer.reserve_commitment import ReserveCommitment, charge_change
from experiments.balancing_control_trace import CASH, OUTPUT, PARENT, ROOT, cohort, read_day


def probe(rows, sizes=(1, 5)):
    """Insert one 15-minute shift before recovery with every later schedule unchanged."""
    asset = Battery(initial_soc_mwh=rows.opening_mwh.iat[0], terminal_soc_mwh=rows.closing_mwh.iat[0])
    schedule = rows.scheduled_mwh.to_numpy()
    da = rows.da_mwh.to_numpy()
    duty = rows[["duty_up", "duty_down"]].to_numpy()
    reserve = ReserveCommitment(rows.award_up_mw.to_numpy(), rows.award_down_mw.to_numpy(), 1, 2.,
                                repeat_fractions=duty, combine_full_call=True, mode_specific_efficiency=True)
    hours = np.full(len(rows), .25)
    recovery = rows.recovery_period.to_numpy()
    if not recovery.any() or not np.array_equal(recovery, np.maximum.accumulate(recovery)):
        raise ValueError("Missing or nonconsecutive recovery window")
    start = int(recovery.argmax())
    if not start or (reserve.up_mw[start:] + reserve.down_mw[start:]).any():
        raise ValueError("The closing window must be available for charge recovery")
    original = reserve.position_status(schedule, hours, asset, start, 2.)
    if not original[0]:
        raise ValueError("The original schedule must pass before testing extra energy")
    original_low, original_high, _, _ = reserve.protection(schedule, hours, asset)
    results = []
    for side, sign, held in (("up", 1, reserve.up_mw), ("down", -1, reserve.down_mw)):
        for mw in sizes:
            for t in range(start):
                after = schedule[t] + .25 * mw * sign
                da_power = sign * da[t] * 4 + mw <= 20 + 1e-7
                power = sign * after * 4 <= 20 + 1e-7
                headroom = sign * after * 4 + held[t] <= 20 + 1e-7
                plan_ok = deliverable = can_restore = protected = mode = inventory = False
                if headroom:
                    updated = schedule.copy()
                    updated[t] = after
                    lower, upper, loss, gain = reserve.protection(updated, hours, asset)
                    combined = reserve.combined_margins(updated, hours, asset, loss, gain)
                    minimum, maximum = reserve.inventory_limits(hours, asset, loss, gain, start, 2., combined=combined)
                    physical_min, physical_max = reserve.inventory_limits(
                        hours, asset, loss, gain, start, None, planning_buffer=False, combined=combined)
                    soc = asset.initial_soc_mwh + np.cumsum(charge_change(updated, asset))

                    def within(lo, hi, end):
                        return bool(np.all(soc[:end] >= lo[:end] - 1e-7) and np.all(soc[:end] <= hi[:end] + 1e-7))

                    # Preserve the committed power mode even for a partial fill. A reduction
                    # cannot cross zero into a new purchase or sale on the same block.
                    mode = (max(lower[t], original_low[t]) - 1e-7 <= after <= min(upper[t], original_high[t]) + 1e-7
                            and (sign * schedule[t] >= -1e-7 or sign * after <= 1e-7))
                    inventory = mode and soc[:start].min() >= -1e-7 and soc[:start].max() <= 40 + 1e-7
                    protected = inventory and within(combined[0], 40 - combined[1], start)
                    can_restore = protected and within(physical_min, physical_max, start)
                    deliverable = can_restore and within(physical_min, physical_max, len(rows))
                    plan_ok = deliverable and within(minimum, maximum, len(rows))
                results.append(dict(date=rows.date.iat[0], delivery_utc=rows.delivery_utc.iat[t],
                                    side=side, mw=mw, da_power=da_power, auction_power=power,
                                    free_power=headroom, mode_ok=mode, inventory=inventory, protected=protected,
                                    can_restore=can_restore, physical=deliverable, buffered=plan_ok,
                                    original_buffer=original[0], original_physical=original[1]))
    return pd.DataFrame(results)


def totals(group):
    daily = group.net_eur.sort_values()
    n = len(daily)
    feasible, upper = group.feasible_eur.sum(), group.upper_eur.sum()
    profit = daily.sum()
    return dict(days=n, net_eur=profit, **group[CASH].sum().to_dict(), feasible_eur=feasible,
                upper_eur=upper, gap_low_eur=feasible - profit, gap_high_eur=upper - profit,
                capture_low_pct=100 * profit / upper, capture_high_pct=100 * profit / feasible,
                worst_eur=daily.min(), worst_date=group.loc[daily.index[0], "date"],
                negative_days=int((daily < 0).sum()), worst_decile_eur=daily.head(int(np.ceil(n / 10))).mean(),
                requested_mwh=group.requested_mwh.sum(), missed_mwh=group.missed_mwh.sum(),
                archived_seconds=group.seconds.sum(), reconstruction_seconds=group.replay_seconds.sum())


def run(trace, output):
    if output.exists():
        raise FileExistsError("Use a new report directory")
    started = perf_counter()
    ledger = cohort()
    reference = pd.read_csv(PARENT / "expanded-hindsight.csv")
    samples, checks, receipts = [], [], {}
    for label in sorted(set(ledger.index.get_level_values("date"))):
        rows, receipt = read_day(trace, label, ledger.loc[label])
        rows = rows.loc[~rows.export_first]
        receipts[label] = receipt
        checks.append(rows)
        samples.append(probe(rows))
    if len({v["source_sha256"] for v in receipts.values()}) != 1:
        raise ValueError("Mixed versions of the control reconstruction")
    records = pd.concat(checks, ignore_index=True)
    samples = pd.concat(samples, ignore_index=True)
    keys = ["date", "export_first"]
    daily = ledger.reset_index().merge(reference[keys + ["feasible_eur", "upper_eur"]], on=keys, validate="one_to_one")
    daily["replay_seconds"] = daily.date.map(lambda d: receipts[d]["replay_seconds"])
    if len(daily) != len(ledger) or len(records) != 26976:
        raise ValueError("Incomplete paired control or reference")
    monthly = [dict(export_first=order, month=month, **totals(frame))
               for (order, month), frame in daily.groupby(["export_first", daily.date.str[:7]])]
    overall = [dict(export_first=order, **totals(frame)) for order, frame in daily.groupby("export_first")]
    fields = ["da_power", "auction_power", "free_power", "mode_ok", "inventory", "protected", "can_restore",
              "physical", "buffered", "original_buffer", "original_physical"]
    count = samples.groupby(["side", "mw"])[fields].sum()
    count["tested"] = samples.groupby(["side", "mw"]).size()
    summary = dict(trace=receipts, control_sha256=fingerprint(PARENT / "daily.csv"),
                   reference_sha256=fingerprint(PARENT / "expanded-hindsight.csv"),
                   source_sha256=fingerprint(Path(__file__)), outputs={})
    for name, frame in (("monthly", pd.DataFrame(monthly)), ("daily", daily), ("overall", pd.DataFrame(overall)),
                        ("headroom", count.reset_index()), ("probes", samples), ("quarters", records)):
        path = output / f"{name}.csv"
        atomic_write(path, frame.to_csv(index=False).encode())
        summary["outputs"][path.name] = fingerprint(path)
    summary["seconds"] = perf_counter() - started
    atomic_write(output / "audit.json", json.dumps(summary, indent=2).encode())
    print(count.to_string())
    print(f"{len(receipts)} days and {len(records)} quarters audited in {summary['seconds']:.1f} s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=ROOT / "flexibility-v3")
    args = parser.parse_args()
    run(args.trace, args.output)
