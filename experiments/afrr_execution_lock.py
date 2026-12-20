"""Freeze the aFRR prospective replay and scoring code before any reserved decision."""

import argparse
import json
from pathlib import Path

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.pilot.schedule import utc_timestamp
from experiments.afrr_da_forecast_evidence import first_validation_gate
from experiments.afrr_prospective_lock import verify as verify_recipe
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc
from experiments.forecast_calibration_prepare import require_local_execution


DEFAULT = Path("docs/afrr-prospective-execution-lock.json")


def signature(recipe):
    paths = (Path(__file__), *(Path("experiments") / name for name in (
        "afrr_auction_receipts.py", "afrr_award_receipts.py", "afrr_da_issuance_audit.py", "afrr_prospective_planning.py",
        "afrr_prospective_replay.py",
        "afrr_study_report.py",
        "forward_prospective_planning.py",
        "forward_prospective_replay.py", "forecast_coordination_study.py", "pilot_replay_inputs.py", "market_scope_reference.py",
        "recovery_budget_study.py", "recovery_budget_report.py")))
    return {"kind": "afrr_prospective_execution", "recipe_sha256": fingerprint(recipe),
            "first_gate_utc": first_validation_gate().isoformat(),
            "sources": {path.as_posix(): fingerprint(path) for path in paths}}


def verify(path, recipe, *, clock=now_utc):
    saved = json.loads(path.read_bytes())
    signed = utc_timestamp(saved.pop("locked_at_utc"))
    if not signed <= clock() or signed >= first_validation_gate() or saved != signature(recipe):
        raise ValueError("The prospective replay needs the original execution code sealed before its first decision")
    return {**saved, "locked_at_utc": signed.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lock", "verify"))
    parser.add_argument("--record", type=Path, default=DEFAULT)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--earlier-model", type=Path, required=True)
    args = parser.parse_args()
    require_local_execution()
    verify_recipe(args.recipe, args.earlier_model)
    if args.command == "lock":
        descriptor = signature(args.recipe)
        signed = now_utc()
        if signed >= first_validation_gate():
            raise ValueError("Reserve a fresh untouched window because its first decision has passed")
        atomic_create(args.record, json_bytes({**descriptor, "locked_at_utc": signed.isoformat()}))
    verified = verify(args.record, args.recipe)
    print(f"Verified prospective replay and scoring code sealed before {verified['first_gate_utc']}")


if __name__ == "__main__":
    main()
