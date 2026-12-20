"""Fault-inject the last five recovery decisions with all earlier trades fixed."""
import argparse
from datetime import date
import json
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.market import Market
from experiments import multistage_archive as evidence
from experiments import multistage_event_bounds as event
from experiments import multistage_rolling as rolling
from experiments import recovery_safeguards as safety


def evaluate(root):
    _, days, receipts = evidence.checked_study(root)
    registration = rolling.check_lock()
    files = registration["design_sha256"]
    design = event.ROLLING.parent/"refined-design-v1"
    before = json.loads(evidence.verified(design/"audit.json", files["refined-design-v1/audit.json"]).read_bytes())
    digest = json.loads(event.events.MANIFEST.read_bytes())["rolling"]
    after = json.loads(evidence.verified(event.ROLLING/"audit.json", digest).read_bytes())
    if after["lock"] != registration:
        raise ValueError("Unexpected rolling outputs")
    records = []
    for label, period in days.items():
        folder, audit, prefix = ((design, before, "linked_base_") if period == "design"
                                 else (event.ROLLING, after, "refined_base_"))
        tape = evidence.tape(root, receipts, period, label)
        file = label+".npz"
        with np.load(evidence.verified(folder/file, audit["outputs"][file]), allow_pickle=False) as data:
            if data[prefix+"cap_win"][91:].any() or data[prefix+"manual_calls"][90:].any():
                raise ValueError("Outstanding calls before closure")
            scheduled = data[prefix+"position"][91:]
            actual = data[prefix+"exported"][91:]-data[prefix+"imported"][91:]
            window = safety.repair.Window(data[prefix+"soc"][90], tape["endpoints"][1], scheduled)
            fixed = sum(data[prefix+k].sum() for k in evidence.CASH)
        rates = tape["imbalance"][91:]
        standard = sum(safety.repair.settlement(window, actual, rates))
        first = Market.DAY_AHEAD.periods(date.fromisoformat(label))[91]
        for fault in safety.FAULTS:
            steps, audit = safety.closing(window, first, fault)
            if fault == "normal":
                evidence.close(steps, actual, 1.e-6)
            elif audit["fallbacks"] != (5 if fault == "offline" else 4):
                raise ValueError("Missed operator fallback")
            change = sum(safety.repair.settlement(window, steps, rates))-standard
            records.append(dict(date=label, fault=fault, change_eur=change, net_eur=fixed+change, **audit))
    df = pd.DataFrame(records)
    if (len(df) != 762 or df.error_mwh.max() > 1e-6 or df.worst_seconds.max() >= safety.TIMEOUT):
        raise ValueError("Incomplete, late or infeasible fault test")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    outcomes = evaluate(args.archive.resolve())
    if args.output:
        outcomes.to_csv(args.output, index=False, mode="x", float_format="%.12g")
    else:
        saved = pd.read_csv("docs/multistage-failures.csv")
        keys = [k for k in outcomes.columns if not k.endswith("seconds")]
        pd.testing.assert_frame_equal(saved[keys], outcomes[keys], check_dtype=False, atol=1e-6)
    print(outcomes.groupby("fault").agg(dict(net_eur="sum", change_eur="sum", fallbacks="sum",
                                               worst_seconds="max", error_mwh="max")).to_string())
