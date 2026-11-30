"""Combine the frozen ranking and low-confidence risk decisions."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import read_json
from bess_optimizer.auction_validation import write_json
from bess_optimizer.omie import atomic_write
from experiments.auction_timing_carry import PRIMARY_DATES
from experiments.auction_timing_confidence import CONTROL, score, target_checks
from experiments.auction_timing_rank import POLICY as RANK, code_fingerprint as rank_fingerprint
from experiments.auction_timing_risk_guard import POLICY as CAUTIOUS, code_fingerprint as risk_fingerprint


POLICY = "dual_guard"
FIELDS = ["opening_soc_mwh", "closing_soc_mwh"]


def code_fingerprint():
    code = Path(__file__).read_text(encoding="utf-8").encode()
    return sha256(code + rank_fingerprint().encode() + risk_fingerprint().encode()).hexdigest()


def choose(rank, risk, caution_flags):
    if (rank.index.empty or not rank.index.is_unique or not rank.index.equals(risk.index)
            or not rank.index.equals(caution_flags.index) or rank["used_rank"].isna().any() or caution_flags.isna().any()):
        raise ValueError("Both policies and the risk flags must cover the same complete delivery dates")
    np.testing.assert_allclose(rank[FIELDS], risk[FIELDS], atol=1e-6, rtol=0.)
    ranking = rank["used_rank"].astype(bool) & ~caution_flags
    rows = pd.concat([rank.loc[ranking], risk.loc[~ranking]]).sort_index()
    rule = np.where(caution_flags, CAUTIOUS, np.where(ranking, RANK, "reliable_error"))
    return rows.assign(policy=POLICY, selected_rule=rule).reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("rank", "risk", "selection", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    rank = read_json(args.rank / "timing_rank_comparison.json")
    risk = read_json(args.risk / "timing_risk_comparison.json")
    selection = read_json(args.selection)
    if (selection["policy"] != POLICY or selection["code_sha256"] != code_fingerprint()
            or rank["code_sha256"] != rank_fingerprint() or risk["code_sha256"] != risk_fingerprint()
            or rank["dates"][0] <= selection["development_dates"][-1]):
        raise ValueError("Use the two complete replays with their frozen development rules")
    for field in ("dates", "days", "markets", "control_settings", "market_inputs_sha256", "control_daily_sha256",
                  "overnight_bounds_mwh", "submission_audit", "perfect_foresight_eur", "fallback_daily_sha256"):
        if rank[field] != risk[field]:
            raise ValueError(f"The paired replays differ in {field}")
    if rank["submission_audit"] != "partial_fill_extrema":
        raise ValueError("Both source replays must pass the complete auction execution audit")
    outcomes = pd.read_csv(args.rank / "daily.csv", dtype={"used_rank": "boolean"})
    cautious = pd.read_csv(args.risk / "daily.csv")
    first = outcomes.loc[outcomes["policy"].eq(RANK)].set_index("date").sort_index()
    second = cautious.loc[cautious["policy"].eq(CAUTIOUS)].set_index("date").sort_index()
    risk_flags = pd.DataFrame(read_json(args.risk / "forecast_audit.json")["published_feedback"])
    flags = risk_flags.set_index("date").sort_index()["uses_risk_guard"]
    rows = choose(first, second, flags)
    data = pd.concat([outcomes.loc[outcomes["policy"].ne(RANK)], rows], ignore_index=True)
    metrics = score(data, rank["perfect_foresight_eur"])
    candidate = metrics[POLICY]
    targets = {POLICY: target_checks(candidate)} if tuple(rank["dates"]) == PRIMARY_DATES else {}
    write_json(args.output / "timing_dual_guard_comparison.json", {**rank, "dual_guard_selection": selection,
               "results": metrics, "targets": targets})
    atomic_write(args.output / "daily.csv", data.to_csv(index=False).encode())
    print(f"Dual guard: {candidate['gain_vs_fixed_eur']:+.2f} EUR vs fixed, weakest days {candidate['worst_days_change_vs_fixed_eur']:+.2f} EUR")


if __name__ == "__main__":
    main()
