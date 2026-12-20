# Prospective evidence and operator checks

**No candidate qualified.** The [register](multistage-forward-register.csv) is empty. All 92 delivery dates from 1 March to 31 May 2028 remain untouched. Existing reservations through 29 February 2028 remain separate. The validator reads the register only when invoked. With all dates unobserved, it opens no evaluation files.

## Rehearsal

Use the project Python environment from the study worktree. The first command checks the committed empty register. Initialize a separate register in an unused private directory for any later approved study. The tests use artificial records in a temporary directory. They include a shortened spring clock-change day, future receipts, changed files, a new hindsight domain and the required minimum of 60 paired dates across three months.

```powershell
python -B -m experiments.multistage_forward --check docs/multistage-forward-register.csv
python -B -m unittest discover -s tests -p "test_multistage_forward.py"
python -B -m experiments.multistage_forward --init runs/forward-review.csv
```

For prospective use, keep the index and its artifacts together in a dedicated directory. Do not edit the committed register. A passing screen still requires independent audit and separate owner approval. No operation here submits orders.

## Admission

1. Obtain fresh development evidence and owner authorization for one eligible policy. The three rejected policies have no admission. Before the first day-ahead gate, archive the strategy and equal-access comparator, feasibility and cost rules, exchange calendar, model and data versions, applicable participant rights, outage policy, decision cutoffs, stress cases and verified fallbacks. Reconfirm future market rules and clock changes with the operator. A changed rule requires a reviewed protocol before use.
2. Store one immutable manifest.json beside the private index. Include locked_at with an offset, asset equal to [20, 40, 2] for MW, MWh and days, protocol equal to the SHA-256 of the [study protocol](multistage-protocol.json), development_qualified and operator_review_only both true. Each key in [LOCKED](../experiments/multistage_forward.py) is the SHA-256 of the corresponding JSON file beside the index, such as control.json. Keep independent timestamp evidence of locking. The checker verifies bytes and chronology. Operators must independently authenticate the underlying evidence.
3. Preserve every date in order. Record unobserved, complete or excluded. Exclude only documented external outages under the frozen rule. Retain poor forecasts, missed eligibility, operational failures, no orders and zero fills. Never backfill decisions or replace dates. Index entries bind the exact manifest, decisions and outcomes with SHA-256. Store each day's decisions.json and outcomes.json under its ISO date.
4. In decisions.json, retain date, manifest_digest, state, reason and recorded_at. For excluded dates, supply objective_outage and outage_evidence, leave outcomes_digest empty and document the reason. For complete dates, logs contains control and candidate, each keyed by every gate from the gates function. Log a hold even at unused gates. Record action, decided, latest_receipt, commitments_verified and the snapshot and decision fingerprints. Each action must precede its own deadline. Archive the full raw snapshots, order changes, cancellations, acknowledgments, actual partial fills and meter records independently. No hindsight signal may enter the decision log.
5. Periods use UTC instants derived from Europe/Madrid delivery days. The template includes the four auctions, capacity, mandatory energy backup, initial scheduled bids, continuous and scheduled cutoffs for each quarter and the final five recovery decisions. Validate the real gate rules, latency and authorized dispatch rights before collection. Missing position evidence requires a hold. A live 96-round execution model and DST-ready optimization require separate qualification. The register handles variable day length, while the development replay uses ordinary 96-quarter days.
6. Reconcile after delivery and before the audit. Bind outcomes.json to date, manifest_digest and decisions_digest. Supply settled_at and the reconciliation fingerprint. Confirm matching_inputs, clock_audit, real_fills_only, physical_audit, feasible, fallback_audit and no_leakage. Use the exact numeric [screening fields](../experiments/recovery_forward.py) including after-cost profit, activation MWh, paired stress differences, absolute charge and cash errors, missed obligations and unsafe deadlines. Include common_domain and daily control_hindsight_low, control_hindsight_high, trial_hindsight_low and trial_hindsight_high in euros. For matching actions, pool whole feasible witnesses and use a common upper bound. Otherwise recompute both references and require a positive conservative gap reduction.
7. Run the same check on the private index after the entire window closes. Require all dates accounted for, at least 60 complete dates covering all three months, positive incremental profit under base, half-depth, delay and additional activation cost, improvement in the matched gap, a majority of positive months, gains excluding the strongest month and no worse bottom-decile mean. Safety and evidence checks take priority over profit. No screen automatically approves a policy.

The [fixture and tampering tests](../tests/test_multistage_forward.py) demonstrate the complete file format. Digest strings for snapshots, decisions and reconciliations refer to external records. This local checker cannot prove their origin, independently verify receipt times or replace the underlying commercial settlement audit.

## Failure rehearsal on the 254 development dates

[Daily fault tests](multistage-failures.csv) keep all prior commitments fixed. Run the following to reproduce them with the original private study files.

```powershell
python -B -m experiments.multistage_failures --archive ../..
```

Each of the last five quarter-hours receives a synthetic timely position and meter snapshot. Separately test a stale meter, missing final position, uncleared obligations and missing authority. All four must withhold instructions. For complete snapshots, request operator review two seconds before delivery, with a 100 millisecond decision budget. Verify the remaining closing trajectory after every step. Recompute settlement and wear at the actual historical rates.

| Fault | Fallback decisions | Total net change | Slowest review in recorded run |
|---|---:|---:|---:|
| Normal planner | 0 | €0 | 3.03 ms |
| Unavailable for all five steps | 1,270 | +€298.88 | 1.06 ms |
| Interrupted after the first step | 1,016 | +€246.67 | 2.10 ms |

All 762 daily paths met closing targets within 0.000001 MWh. The fallback happened to settle better in aggregate. The all-step outage cost up to €346.01 on an individual date. Changing the closing policy on these results would reuse exposed outcomes. These timings exclude telemetry, exchange response and operator action.
