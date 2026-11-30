"""Run the frozen auction policies on complete, benchmarked holdout windows."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path

import pandas as pd

from .auction_scenario_paths import GATES
from .auction_bid_review import CALIBRATION_LAG_DAYS
from .omie import atomic_write

SOURCE_FILES = ("baseline", "auctions", "esios", "gas")
MODELS = {"model": "review_model_sha256", "da-review": "da_review_model_sha256",
          "ida1-review": "ida1_review_model_sha256", "lsmc": "lsmc_model_sha256"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def benchmark_slices(control, benchmark):
    replay = read_json(control / "replay.json")
    summary = read_json(benchmark / "benchmark.json")
    parts = summary.get("benchmark_audit", [summary])
    dates = []
    for part in parts:
        if (part["markets"] != list(GATES) or not part["fixed_overnight_target"]
                or any(part[key] != replay[key] for key in ("market_inputs_sha256", "control_settings"))
                or part["bounds_mwh"] != replay["overnight_bounds_mwh"]):
            raise ValueError("Each benchmark slice must use the original four-auction control and its charge limits")
        dates.extend(pd.date_range(part["first"], part["last"]).strftime("%Y-%m-%d"))
    if not dates or dates != replay["dates"] or dates != pd.date_range(dates[0], dates[-1]).strftime("%Y-%m-%d").tolist():
        raise ValueError("Benchmark slices must cover the control's delivery dates once in chronological order")
    return [(part["first"], part["last"]) for part in parts]


def study_command(action, options, *, module="auction_learning_study"):
    argv = [sys.executable, "-m", f"bess_optimizer.{module}"]
    if action is not None:
        argv.append(action)
    for flag, value in options.items():
        values = value if isinstance(value, list) else [value]
        argv.extend([f"--{flag}", *map(str, values)])
    return argv


def durable_plan(path, model_flags=MODELS):
    plan = read_json(path)
    source = {key: (path.parent / plan["source"][key]).resolve() for key in SOURCE_FILES}
    models = {key: (path.parent / plan["models"][key]).resolve() for key in model_flags}
    windows = {}
    for name, window in plan["windows"].items():
        if not name.replace("-", "").isalnum():
            raise ValueError("Window names must contain only letters, digits or hyphens")
        control = (path.parent / window["control"]).resolve()
        benchmark = (path.parent / window["benchmark"]).resolve()
        windows[name] = control, benchmark, benchmark_slices(control, benchmark)
    if not windows:
        raise ValueError("Supply at least one complete benchmarked holdout window")
    return source, models, windows, plan.get("solver", "gurobi")


def code_fingerprint():
    directory = Path(__file__).resolve().parent
    digest = sha256()
    for file in sorted(directory.glob("*.py")):
        digest.update(file.name.encode())
        digest.update(file.read_bytes())
    return digest.hexdigest()


def fingerprint(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def execute_slice(options, actual_hashes, *, day_ahead_refit=False):
    target = options["output"]
    metadata = target / "replay.json"
    if metadata.exists() and (target / "daily.csv").exists():
        completed = read_json(metadata)
        dates = pd.date_range(options["start"], options["end"]).strftime("%Y-%m-%d").tolist()
        if (completed["dates"] != dates or any(completed.get(key) != val for key, val in actual_hashes.items())
                or completed.get("submission_audit") != "partial_fill_extrema"):
            raise ValueError(f"The saved slice differs from the frozen holdout at {target}")
        print(f"Verified saved slice {target.name}", flush=True)
        return
    target.mkdir(parents=True, exist_ok=True)
    log = target / "replay.log"
    print(f"Starting held-out slice {target.name}", flush=True)
    with log.open("wb") as handle:
        command = (study_command(None, options, module="day_ahead_forecast_replay") if day_ahead_refit
                   else study_command("replay", options))
        process = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if process.returncode:
        raise RuntimeError(f"Replay exited with code {process.returncode}. Read {log}")
    print(f"Completed held-out slice {target.name}", flush=True)


def run(plan_path, output, workers, *, fixed_ida1_only=False, ida1_guard=None, day_ahead_refit=False, design_end="2026-04-27",
        trade_timing=False, adaptive_errors=False):
    if ida1_guard is not None and not fixed_ida1_only:
        raise ValueError("Add the charge guard to the isolated IDA1 holdout")
    if (trade_timing or adaptive_errors) and not day_ahead_refit:
        raise ValueError("Use --day-ahead-refit to compare trade timing or adaptive forecasts")
    model_flags = ("ida1-review",) if fixed_ida1_only else MODELS
    if day_ahead_refit:
        model_flags = ()
    source, models, windows, solver = durable_plan(plan_path, model_flags)
    if ida1_guard is not None:
        models["ida1-guard"] = ida1_guard.resolve()
    model_settings = {key: read_json(path) for key, path in models.items()}
    reference_artifacts = {}
    for name, (control, benchmark, parts) in windows.items():
        base = read_json(control / "replay.json")
        cutoff = pd.Timestamp(parts[0][0]) - pd.Timedelta(days=CALIBRATION_LAG_DAYS)
        if day_ahead_refit and pd.Timestamp(design_end) > cutoff:
            raise ValueError(f"Freeze the day-ahead forecast method before {name}")
        for key, model in model_settings.items():
            if (pd.Timestamp(model["development_dates"][-1]) > cutoff
                    or any(model[field] != base[field] for field in ("market_inputs_sha256", "markets", "control_settings"))):
                raise ValueError(f"The {key} model must match the control and be frozen before {name}")
        reference_artifacts[name] = {"control_manifest": fingerprint(control / "replay.json"),
                                     "control_daily": fingerprint(control / "daily.csv"),
                                     "benchmark_manifest": fingerprint(benchmark / "benchmark.json"),
                                     "benchmark_blocks": fingerprint(benchmark / "blocks.csv")}
    fields = {**MODELS, "ida1-guard": "ida1_guard_model_sha256"}
    hashes = {fields[key]: fingerprint(path) for key, path in models.items()}
    manifest = {"definition": read_json(plan_path), "models_sha256": hashes, "source_code_sha256": code_fingerprint(),
                "reference_artifacts_sha256": reference_artifacts,
                "baseline_sha256": {file: fingerprint(source["baseline"] / file) for file in ("run.json", "dispatch.csv")}}
    if day_ahead_refit:
        manifest["day_ahead_refit"] = {"design_end": design_end, "trade_timing": trade_timing, "adaptive_errors": adaptive_errors}
    elif fixed_ida1_only:
        manifest["fixed_ida1_only"] = True
    else:
        joint_paths = fingerprint(models["lsmc"].with_name("joint_paths.npz"))
        if joint_paths != model_settings["lsmc"]["joint_paths_sha256"]:
            raise ValueError("The frozen continuation model needs its own matching scenario archive")
        manifest["joint_paths_sha256"] = joint_paths
    stamp = output / "holdout_manifest.json"
    if stamp.exists() and read_json(stamp) != manifest:
        raise ValueError("Choose a new output folder for changed policy files, code or a different holdout plan")
    atomic_write(stamp, json.dumps(manifest, indent=2).encode())
    by_window = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for name, (control, benchmark, slices) in windows.items():
            runs = []
            for first, last in slices:
                target = output / name / f"{first}_to_{last}"
                options = {**source, **models, "control": control, "solver": solver, "start": first,
                           "end": last, "output": target}
                if fixed_ida1_only:
                    options["fixed-ida1-only"] = []
                if day_ahead_refit:
                    options["design-end"] = design_end
                if trade_timing:
                    options["trade-timing"] = []
                if adaptive_errors:
                    options["adaptive-errors"] = []
                runs.append((target, executor.submit(execute_slice, options, hashes, day_ahead_refit=day_ahead_refit)))
            by_window[name] = runs, control, benchmark
        for name, (runs, control, benchmark) in by_window.items():
            for _, future in runs:
                future.result()
            subprocess.run(study_command("score", {"replays": [path for path, _ in runs], "control": control,
                                                  "benchmark": benchmark, "output": output / name}), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fixed-ida1-only", action="store_true", help="Compare the frozen IDA1 fixed rule with the control")
    mode.add_argument("--day-ahead-refit", action="store_true", help="Compare monthly day-ahead refits with the stored auction control")
    parser.add_argument("--ida1-guard", type=Path, help="Add the frozen charge guard to the IDA1 comparison")
    parser.add_argument("--design-end", default="2026-04-27", help="Latest development date for the day-ahead refit experiment")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--trade-timing", action="store_true", help="Compare dispatch-weighted price shapes in the day-ahead refit")
    comparison.add_argument("--adaptive-errors", action="store_true", help="Compare updates using published price forecast errors")
    args = parser.parse_args()
    run(args.plan.resolve(), args.output.resolve(), args.workers, fixed_ida1_only=args.fixed_ida1_only, ida1_guard=args.ida1_guard,
        day_ahead_refit=args.day_ahead_refit, design_end=args.design_end, trade_timing=args.trade_timing, adaptive_errors=args.adaptive_errors)


if __name__ == "__main__":
    main()
