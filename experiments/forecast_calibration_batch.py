"""Run the registered calibration windows in disjoint, resumable blocks."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path


ROOT = Path("runs/forecast_calibration_study")
PLAN = Path("docs/forecast-calibration-plan.json")


def blocks(start, end, size):
    first, last = map(date.fromisoformat, (start, end))
    while first <= last:
        stop = min(first + timedelta(days=size - 1), last)
        yield first.isoformat(), stop.isoformat()
        first = stop + timedelta(days=1)


def replay(mode, start, end):
    output = ROOT / mode / f"{start}_to_{end}"
    output.mkdir(parents=True, exist_ok=True)
    log = output / "replay.log"
    command = [sys.executable, "-m", "experiments.forecast_calibration_study", "--mode", mode,
               "--start", start, "--end", end, "--output", str(output), "--resume"]
    with log.open("a", encoding="utf-8") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    return result.returncode, log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("both", "auctions", "all_markets"), default="both")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("At least one worker is required")
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    jobs = []
    if args.mode in ("both", "all_markets"):
        jobs.extend(("all_markets", first, last) for first, last in blocks(*plan["joint_validation_dates"], 10))
    if args.mode in ("both", "auctions"):
        jobs.extend(("auctions", first, last) for first, last in blocks(*plan["annual_dates"], 31))
    # Start both scopes early and keep a fixed partition so a retry can reuse checkpoints.
    jobs.sort(key=lambda job: job[1])
    if args.mode == "both":
        annual = [job for job in jobs if job[0] == "auctions"]
        joint = [job for job in jobs if job[0] == "all_markets"]
        jobs = [job for index in range(max(len(annual), len(joint)))
                for scope in (annual, joint) for job in scope[index:index + 1]]
    failures = 0
    print(f"Replaying {len(jobs)} blocks with {args.workers} workers", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(replay, *job): job for job in jobs}
        for future in as_completed(futures):
            mode, first, last = futures[future]
            code, log = future.result()
            failures += code != 0
            status = f"exit {code}; see {log}" if code else "verified"
            print(f"{mode} {first} to {last}: {status}", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
