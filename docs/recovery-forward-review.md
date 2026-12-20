# Forward test and operator review for charge recovery

**No candidate locked. No deployment clearance.** This is the procedure for a future independent test if participant evidence becomes available and the design qualifies. The [registration](recovery-study-protocol.json) and [earlier rolling lock](recovery-rolling-lock.json) remain in force. Both coordinated policies were rejected during design. Do not select either by examining the later gains.

## What must be established first

1. Obtain time-stamped participant confirmations, amendments, cancellations, actual fill and call events, meter quality and private settlement invoices. Reconcile assigned capacity, activation and the ramp adjustment to the same asset, delivery interval, BRP perimeter and obligations. Establish provider qualification, charging and discharging unit arrangements, qualified MW, ramp capability, grid limits, BRP costs and the contractual authority for each correction. Verify the then-current market rules and deadlines against dated operator publications. The [aFRR](recovery-afrr-standalone.md) and [scheduled mFRR](recovery-mfrr-standalone.md) notes document the historical assumptions only.
2. Keep the existing holdouts through 30 November 2027 untouched. Use **1 December 2027 through 29 February 2028** inclusive, all 91 Madrid delivery dates. Before **30 November 2027 at 11:00 UTC**, freeze at most one qualifying candidate together with A, the gate calendar, asset configuration, fees, forecast cutoff rules, training data and model identifiers, allowed venues, versions, limits, fallback behavior, review process and run environment. The private evidence archive must independently establish when the lock was made. Without that lock keep the status unvalidated.
3. Run only a paired historical or parallel read-only simulation. The same opening charge, required closing charge, DA position and actual receipts apply to both sides of the recovery-only comparison. Use the same wholesale orders, awards, mandatory energy, costs, partial fills and meter assumptions. For any future proposal changing market actions, register its own matched reference and protections before evaluation. No use of the reserved period to select alternatives.

## Per-quarter procedure

* Use UTC timestamps with explicit offsets. Keep both event and local receipt times. Require all inputs at the forecast vintage and at the decision time. Archive input hashes and outputs before observing the settlement. Record requests, fills, solver status, fallbacks and all times from data availability to verified recommendation. A publication timestamp alone cannot demonstrate private confirmation. A missing assignment message cannot release a pending obligation.
* Preserve the signed schedule and honor confirmed service. Without timely private evidence or with an unknown meter, withhold any new recommendation and escalate to the operator. With a confirmed final position and no remaining reserve obligations, call [review](../experiments/recovery_review.py) with the actual outstanding schedule through Madrid midnight. Its signed result is interval MWh, positive for discharge. Review the independently feasible backup if the planner is invalid or exceeds its calculation budget while time and valid telemetry remain. A missed delivery deadline produces no recommendation. No module here sends instructions to a counterparty or battery.
* Store both paths and every fallback. After the close, independently check the full meter, 20 MW power, 0–40 MWh charge, all independent fill extremes, reserve calls and ramps. Require the registered closing charge within 0.000001 MWh. Rebuild the budget and net ledger with scheduled fees, discharge wear, calls and signed deviations counted once. Reconcile each net within €0.02 and document unexplained differences.

## Reproducible evidence check

From the repository root with the [local research inputs](recovery-portfolio.md), the first command verifies the historical fallback study and creates an **empty** review register. The second audits that empty register without opening outcome files. It reports 91 unobserved, zero complete, unvalidated and approved false. Preserve the original and copy the register to private storage for a later real test.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_safeguards
    .\.venv\Scripts\python.exe -B -m experiments.recovery_forward

For an actual registered test, use one private directory. Store the evidence files in immutable storage and have the reviewer sign the evidence. Use the SHA-256 digest of each file's exact bytes. Keep files, tokens, bids and invoices out of Git.

| File | Required evidence |
|---|---|
| manifest.json | One nonempty candidate identifier in candidate, offset-aware locked_at, and the full signed lock described above |
| forward-register.csv | Original dates in order. Set each state to complete or excluded. Supply candidate, manifest_digest, decisions_digest and, for complete dates, outcomes_digest. Give a reason for every exclusion. Retain outages and zero-award days |
| YYYY-MM-DD/decisions.json | date, manifest_digest, state and reason matching the register, including exclusions. Include the timestamped receipt log and proof. For complete dates require the independent reviewer to attest timing_and_fills_verified as true |
| YYYY-MM-DD/outcomes.json | date, manifest_digest, decisions_digest, signed reconciliations, audit_complete true and the numeric measures below |

* control_eur and trial_eur are full daily net after costs. control_activation_mwh and trial_activation_mwh are the respective absolute activation volumes. depth_change_eur and delay_change_eur are daily paired changes after halving executable IDA and scheduled mFRR depth or stressing receipt delay as in the rolling study. Keep the matched stressed controls with the evidence.
* error_mwh and residual_eur are the maximum absolute handoff and cash discrepancies across both paths. missed counts failed delivery and other unsafe or infeasible actions. late_unsafe counts decisions without either a timely verified action or a timely safe fallback. Review data leakage, changing availability, imbalance authority, reserve deliverability and receipt completeness before attestation. Never attest a day with incomplete evidence.

After all outcomes are archived, run the checker with fresh paths, for example from an operator-controlled private directory mounted as D.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_forward --register D:\review\forward-register.csv --output D:\review\screen.json

The [checker](../experiments/recovery_forward.py) validates identity, chronology of the lock, completeness and aggregate economic screens. File digests and assertions cannot establish actual publication times, signature validity or dispatch feasibility. Those checks require external evidence and an independent reviewer. Even a complete pass leaves approved false.

Require at least 60 complete days across all three months. Report every exclusion and the mean excluded-day loss that would remove the observed gain. Repeat the historical [paired seven-observation block analysis](recovery-dispatch-design.md). Require positive after-cost profit improvement, including an extra €10/MWh on positive daily increases in absolute activation, and positive depth and delay scenarios. Require gains in a strict majority of months, a positive gain excluding the best month and no reduction in mean net on the worst ceiling of 10% of days. Apply delivery, timing and cash checks separately. If an exclusion could conceal a missed obligation, the evidence is insufficient. Report the result and obtain owner approval before any promotion.
