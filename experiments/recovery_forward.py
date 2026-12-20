"""Check prospective evidence coverage and the economic screens. Never authorize a strategy."""

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np
import pandas as pd

from bess_optimizer.auction_holdout import fingerprint
from bess_optimizer.auction_validation import write_json
from bess_optimizer.market import MADRID
from experiments import recovery_cohort as cohort
from experiments import recovery_safeguards as safeguards
from experiments.recovery_results import uncertainty


VALUES = ["control_eur", "trial_eur", "control_activation_mwh", "trial_activation_mwh",
          "depth_change_eur", "delay_change_eur", "error_mwh", "residual_eur", "missed", "late_unsafe"]


def screens(days):
    """Use one matched day per row. Depth and delay gains must use matched stressed controls."""
    if days.empty or not days.date.is_monotonic_increasing or not days.date.is_unique:
        raise ValueError("Provide unique chronological pairs")
    data = days[VALUES].apply(pd.to_numeric, errors="raise")
    if (not np.isfinite(data).all().all() or
            (data[["control_activation_mwh", "trial_activation_mwh", "error_mwh", "residual_eur", "missed",
                   "late_unsafe"]] < 0.).any().any()):
        raise ValueError("Missing or invalid economic and delivery evidence")
    net = data.trial_eur-data.control_eur
    penalty = 10.*(data.trial_activation_mwh-data.control_activation_mwh).clip(lower=0.)
    monthly = net.groupby(days.date.str[:7]).sum()
    n = int(np.ceil(.1*len(data)))
    tail = data.trial_eur.nsmallest(n).mean()-data.control_eur.nsmallest(n).mean()
    low, high = uncertainty(net)
    tests = dict(after_cost=net.sum() > 0., stressed=(net-penalty).sum() > 0.,
                 depth=data.depth_change_eur.sum() > 0., delay=data.delay_change_eur.sum() > 0.,
                 months=(monthly > .005).sum() > len(monthly)/2, excluding_best=monthly.sum()-monthly.max() > 0.,
                 tail=tail >= 0., delivery=data.missed.sum() == 0 and data.error_mwh.max() <= 1e-6,
                 cash=data.residual_eur.max() <= .02, timely=data.late_unsafe.sum() == 0)
    return dict(control_eur=float(data.control_eur.sum()), trial_eur=float(data.trial_eur.sum()),
                change_eur=float(net.sum()), stressed_eur=float((net-penalty).sum()),
                half_depth_eur=float(data.depth_change_eur.sum()), delay_eur=float(data.delay_change_eur.sum()),
                monthly_eur={k: float(v) for k, v in monthly.items()},
                excluding_best_month_eur=float(monthly.sum()-monthly.max()),
                worst_trial_eur=float(data.trial_eur.min()), worst_control_eur=float(data.control_eur.min()),
                worst_change_eur=float(net.min()), tail_change_eur=float(tail),
                paired_interval_eur=[float(low), float(high)], failed=[k for k, v in tests.items() if not v])


def evidence(folder, days, *, as_of):
    """Check file identity. A digest alone cannot establish contemporaneous capture."""
    template = safeguards.blank_register()
    if (not set(template) <= set(days) or days[list(template)].isna().any().any()
            or days.date.tolist() != template.date.tolist()):
        raise ValueError("Register must retain all 91 original dates in order")
    rules = cohort.protocol()["prospective"]
    complete = days[days.state == "complete"]
    if (not days.state.isin(["unobserved", "complete", "excluded"]).all()
            or days.loc[days.state == "excluded", "reason"].str.strip().eq("").any()):
        raise ValueError("Missing exclusion reason or unknown status")
    result = dict(status="unvalidated", approved=False, complete=len(complete), excluded=int((days.state == "excluded").sum()),
                  unobserved=int((days.state == "unobserved").sum()))
    if (result["unobserved"] or len(complete) < rules["minimum_complete_days"]
            or complete.date.str[:7].nunique() < rules["minimum_observed_months"]):
        return result
    end = pd.Timestamp(rules["dates"][1], tz=MADRID)+pd.Timedelta(days=1)
    now = pd.Timestamp(as_of)
    if pd.isna(now) or now.tz is None or now < end:
        raise ValueError("The prospective period is still open")
    if (days.candidate.str.strip().eq("").any() or days.candidate.nunique() != 1
            or days.manifest_digest.nunique() != 1):
        raise ValueError("Expected one pre-registered candidate and manifest")
    manifest = folder/"manifest.json"
    if fingerprint(manifest) != days.manifest_digest.iat[0]:
        raise ValueError("Manifest differs from register")
    for row in days.itertuples():
        for field in ("decisions", "outcomes"):
            if field == "outcomes" and row.state == "excluded":
                continue
            digest = getattr(row, field+"_digest")
            if not re.fullmatch("[0-9a-f]{64}", digest) or fingerprint(folder/row.date/(field+".json")) != digest:
                raise ValueError(f"{row.date} missing or changed {field}")
        evidence_row = json.loads((folder/row.date/"decisions.json").read_bytes())
        if (evidence_row["date"] != row.date or evidence_row["manifest_digest"] != row.manifest_digest
                or evidence_row["state"] != row.state or evidence_row["reason"] != row.reason
                or (row.state == "complete" and evidence_row["timing_and_fills_verified"] is not True)):
            raise ValueError("Check decision evidence, timing, fills and exclusions")
    # Reconciliation and signed economic inputs are part of the hashed
    # outcome. Never trust a second editable profit column on the register.
    manifest_data = json.loads(manifest.read_bytes())
    stamp = pd.Timestamp(manifest_data["locked_at"])
    if (pd.isna(stamp) or stamp.tz is None or stamp >= pd.Timestamp(rules["first_delivery_da_gate_utc"])
            or manifest_data["candidate"] != days.candidate.iat[0]):
        raise ValueError("Lock identity or timing mismatch")
    rows = []
    for row in complete.itertuples():
        data = json.loads((folder/row.date/"outcomes.json").read_bytes())
        if (data["date"] != row.date or data["decisions_digest"] != row.decisions_digest
                or data["manifest_digest"] != row.manifest_digest or data["audit_complete"] is not True):
            raise ValueError("Missing signed outcome reconciliation")
        if not all(type(data[k]) in (int, float) for k in VALUES):
            raise ValueError("Invalid outcome units")
        rows.append(dict(date=row.date, **{k: data[k] for k in VALUES}))
    measures = screens(pd.DataFrame(rows))
    return dict(result, status="review required" if not measures["failed"] else "failed screens", **measures,
                exclusion_break_even_eur_per_date=(-measures["change_eur"]/result["excluded"]
                                                  if result["excluded"] else None))


def run(register, output):
    if output.exists():
        raise FileExistsError("Keep the earlier audit and choose a new output path")
    data = pd.read_csv(register, dtype=str, keep_default_na=False)
    value = evidence(register.parent, data, as_of=datetime.now(timezone.utc))
    write_json(output, dict(register=fingerprint(register), code=fingerprint(Path(__file__)), **value))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=safeguards.OUT/"forward-register.csv")
    parser.add_argument("--output", type=Path, default=cohort.OUT/"forward-coverage-v1.json")
    args = parser.parse_args()
    run(args.register, args.output)
