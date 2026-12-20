"""Export aggregated study metrics and exact dates. No raw market feeds or participant messages."""

import argparse
import json
from pathlib import Path

import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from experiments.recovery_results import OUT, verified_receipts


def export(source, output):
    receipt = json.loads((source/"audit.json").read_bytes())
    if (receipt["sources"] != verified_receipts() or receipt["code"] != fingerprint(Path("experiments/recovery_results.py"))
            or any(fingerprint(source/key) != digest for key, digest in receipt["outputs"].items())):
        raise ValueError("Unverified portfolio results")
    daily = pd.read_csv(source/"daily.csv")
    dates = daily[daily.branch.eq("A")][["date", "period"]]
    frames = {"dates": dates, "months": pd.read_csv(source/"monthly.csv"), "results": pd.read_csv(source/"totals.csv")}
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in frames.items():
        target = output/f"recovery-portfolio-{name}.csv"
        if target.exists():
            raise FileExistsError("Use a new report directory")
        frame.drop(columns=["seconds"], errors="ignore").to_csv(target, float_format="%.5f", index=False,
                                                               lineterminator="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.source, args.output)
