# Milestone: identify recoverable intraday value

Status: complete. The two-day default remains the control.

The annual control was reproduced at EUR 1,517,936.57. With DA fixed, auction
hindsight earned EUR 1,890,125.88–1,930,212.96. Retaining necessary independent-fill
limits reduced the generous ceiling to EUR 1,549,645.14, at most EUR 31,708.57
above the control. These are diagnostic results, not an improved trading policy.
See [the full report](auction-gap-diagnostic.md) and its accompanying CSV tables.

The first decision is whether to improve price forecasts, market coordination, or
the treatment of uncertain fills. The annual profit gap alone cannot distinguish
them. No strategy change or publication follows automatically from this study.

## Scope

Use the existing 1 November 2025–31 October 2026 two-day replay, with its original
day-ahead commitments, daily opening and closing charge, fees, liquidity caps,
quote choices and recovery window. Start with DA and IDA1–3 because this is the
longest consistently observed market combination. Retain the shorter recovery
window used in the annual control on eligible aFRR dates.

Run the following nested diagnostics on every delivery day:

1. Keep all auction fills fixed; optimize only final physical recovery.
2. Keep DA, IDA1 and IDA2 fixed; allow IDA3 to use realized prices and fills.
3. Keep DA and IDA1 fixed; allow IDA2 and IDA3 to use realized prices and fills.
4. Keep DA fixed; allow all three auctions to use realized prices and fills.
5. Repeat case 4 with necessary inventory limits for independent partial fills.
6. Compare case 4 with the saved daily hindsight benchmark that can change DA.

Cases 1–4 form an ordered decomposition of total net profit, not independent
market profit maxima. Case 5 is a generous ceiling subject to necessary partial
fill constraints; its incumbent is not an executable robust policy. Case 6 keeps
the strategy's overnight targets, so it does not measure the additional value of
changing those targets. Realized prices and fills are diagnostic inputs only.

## Completion criteria

- Reproduce the annual auction strategy profit before interpreting differences.
- Preserve daily chronology and verify the overnight handoffs, including DST.
- Independently reconstruct feasible schedules, physical charge and cash.
- Record feasible values and solver upper bounds; propagate both into every gap.
- Checkpoint dates with input and code fingerprints so interrupted runs can resume.
- Report monthly results and an explicit next experiment based on the findings.
- Leave `bess_optimizer/reconcile_settlement.py` and the default policy unchanged.

## Following milestone: recovery-aware auction bidding

Test a deployable change against this control after the diagnostics identify its
target. Reuse existing forecast recalibration, continuation-value and overnight
target studies before adding another model. Evaluate any candidate after costs,
with independent fill and delivery protections, daily loss risk and solve time.
Historical development results do not replace a genuinely unseen evaluation.
Continuous and aFRR require separate matched execution and activation studies.

Start with predeclared terminal tolerances of 2 MWh (control), 4 MWh and 6 MWh.
Keep the DA schedule, overnight charge commitments, fees, quote choices and
liquidity assumptions fixed. Preserve worst-case physical feasibility for
independent fills and reachability of the closing target; include the actual
corrective energy and its charges in profit. First compare DA + IDA1–3 on the
same year, then validate any candidate with continuous and aFRR enabled on
matching verified dates. Report total net profit, corrective MWh, daily and
worst-decile losses, turnover, monthly consistency and solve time. These dates
are development data; no historical winner becomes the default automatically.

Rebuild the report from the saved verified blocks:

```powershell
.\.venv\Scripts\python.exe -m experiments.auction_gap_report
```

For a fresh annual diagnostic with a larger solve allowance:

```powershell
.\.venv\Scripts\python.exe -m experiments.auction_gap_diagnostic --seconds 15 --output runs/auction_gap_reproduction/annual --resume
.\.venv\Scripts\python.exe -m experiments.auction_gap_report --root runs/auction_gap_reproduction --output docs/auction-gap-reproduction.md
```

Solver bounds can tighten with a larger solve allowance. The reproduced
strategy profit and operating assumptions must remain the same.
