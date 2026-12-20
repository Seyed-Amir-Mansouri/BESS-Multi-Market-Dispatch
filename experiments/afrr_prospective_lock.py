"""Bind aFRR candidate settings and the operator evidence tools to the reserved window."""

import argparse
import json
from datetime import date
from pathlib import Path

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.market import MADRID
from bess_optimizer.pilot.schedule import utc_timestamp
from experiments.afrr_bid_evaluation import PLAN, RECOVERY_PREMIUM_EUR_MWH
from experiments.afrr_capacity_bid_evidence import REFERENCE_MW
from experiments.afrr_da_forecast_evidence import environment, first_validation_gate, load_model
from experiments.capacity_gate_evidence import atomic_create, json_bytes, now_utc
from experiments.forecast_calibration_prepare import require_local_execution


def signature(earlier_model):
    registration = json.loads(PLAN.read_bytes())
    evaluation = registration["untouched_evaluation"]
    _, model_hash, model_locked = load_model(earlier_model)
    sources = (Path(__file__), PLAN, Path("docs/forward-horizon-selection.json"), Path("docs/forward-prospective-protocol.json"),
               Path("docs/capacity-gate-evidence-lock.json"),
               *(Path("experiments") / name for name in (
                   "afrr_da_forecast_evidence.py", "afrr_shadow_headroom.py", "afrr_capacity_bid_evidence.py",
                   "afrr_book_quote_policy.py", "afrr_curve_receipts.py", "afrr_recovery_evidence.py", "afrr_bid_evaluation.py", "linked_afrr_pilot.py",
                   "pilot_da_challenger.py", "pilot_capacity_forecast.py", "forward_prospective_inputs.py")),
               *(Path("bess_optimizer") / name for name in (
                   "reserve.py", "reserve_day_ahead.py", "reserve_commitment.py", "activation_risk.py", "afrr_public.py",
                   "afrr_energy.py", "reserve_activation.py", "reserve_acceptance.py", "rolling_continuous.py",
                   "dispatch.py", "settlement.py", "auction_stack.py", "ida1.py", "five_market_benchmark.py",
                   "overnight_hindsight.py", "pilot/afrr_capture.py", "pilot/imbalance_capture.py", "pilot/schedule.py")),
               Path("runs/forecast_calibration_study/prepared/audit.json"),
               Path("runs/forecast_calibration_study/prepared/manifest.json"))
    return {"kind": "afrr_prospective_candidate_recipe", "window": [evaluation["start"], evaluation["end"]],
            "first_gate_utc": first_validation_gate().isoformat(), "environment": environment(),
            "earlier_model_sha256": model_hash, "earlier_model_locked_at_utc": model_locked.isoformat(),
            "sources": {path.as_posix(): fingerprint(path) for path in sources},
            "control": "signed_cash_screened_two_day",
            "headroom": {"expected_fraction": .5, "solver_seconds": 5., "daily_handoff": "same_as_control",
                         "missing_verified_history": "use_control_dispatch"},
            "bid": {"book_reference_mw": REFERENCE_MW, "no_visible_books": "lower_quartile",
                    "activation_recovery_allowance_eur_mwh": RECOVERY_PREMIUM_EUR_MWH,
                    "pending_ida1": "size_against_independent_fill_extremes"},
            "comparisons": ["control", "headroom_only", "capacity_quote_only", "activation_allowance_only",
                            "pending_ida1_only", "capacity_and_activation_bids",
                            "capacity_and_activation_bids_with_pending_ida1", "headroom_and_all_bid_changes"],
            "evaluation": "Use one paired market-access calendar and the registered acceptance criteria. Owner approval is required for promotion."}


def lock(path, model, *, clock=now_utc):
    cutoff = first_validation_gate()
    if clock() >= cutoff:
        raise ValueError("The first gate passed before the candidate recipe was locked")
    recipe = signature(model)
    signed = clock()
    if signed >= cutoff:
        raise ValueError("The first gate passed while the candidate recipe was being locked")
    atomic_create(path, json_bytes({**recipe, "locked_at_utc": signed.isoformat()}))


def verify(path, model, *, clock=now_utc, require_closed=False):
    recorded = json.loads(path.read_bytes())
    signed = utc_timestamp(recorded.pop("locked_at_utc"))
    now = clock()
    if not signed <= now or signed >= first_validation_gate() or recorded != signature(model):
        raise ValueError("Use the original candidate recipe, code and earlier model locked before the first gate")
    if require_closed and now.tz_convert(MADRID).date() <= date.fromisoformat(recorded["window"][1]):
        raise ValueError("Keep the reserved outcomes unopened until the last Spanish delivery day closes")
    return {**recorded, "locked_at_utc": signed.isoformat()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("lock", "verify"))
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--earlier-model", type=Path, required=True)
    args = parser.parse_args()
    require_local_execution()
    if args.command == "lock":
        lock(args.record, args.earlier_model)
    result = verify(args.record, args.earlier_model)
    print(f"Verified aFRR candidate recipe for {result['window'][0]} through {result['window'][1]}")


if __name__ == "__main__":
    main()
