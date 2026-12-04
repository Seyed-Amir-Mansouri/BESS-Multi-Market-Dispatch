# Milestone: identify recoverable intraday value

Status: complete. The two-day default remains the control.

The annual control was reproduced at EUR 1,517,936.57. With DA fixed, auction
hindsight earned EUR 1,890,125.88Ã¢â‚¬â€œ1,930,212.96. Retaining necessary independent-fill
limits reduced the generous ceiling to EUR 1,549,645.14, at most EUR 31,708.57
above the control. These are diagnostic results, not an improved trading policy.
See [the full report](auction-gap-diagnostic.md) and its accompanying CSV tables.

The first decision is whether to improve price forecasts, market coordination, or
the treatment of uncertain fills. The annual profit gap alone cannot distinguish
them. No strategy change or publication follows automatically from this study.

## Scope

Use the existing 1 November 2025Ã¢â‚¬â€œ31 October 2026 two-day replay, with its original
day-ahead commitments, daily opening and closing charge, fees, liquidity caps,
quote choices and recovery window. Start with DA and IDA1Ã¢â‚¬â€œ3 because this is the
longest consistently observed market combination. Retain the shorter recovery
window used in the annual control on eligible aFRR dates.

Run the following nested diagnostics on every delivery day:

1. Keep all auction fills fixed; optimize only final physical recovery.
2. Keep DA, IDA1 and IDA2 fixed; allow IDA3 to use realized prices and fills.
3. Keep DA and IDA1 fixed; allow IDA2 and IDA3 to use realized prices and fills.
4. Keep DA fixed; allow all three auctions to use realized prices and fills.
5. Repeat case 4 with necessary inventory limits for independent partial fills.
6. Compare case 4 with the saved daily hindsight benchmark that can change DA.

Cases 1Ã¢â‚¬â€œ4 form an ordered decomposition of total net profit, not independent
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

## Milestone 2: recovery-aware auction bidding (complete)

The registered 2, 4 and 6 MWh policies were tested on the full year, followed by
62 combined-market dates in July and August. Actual annual auction profit rose
by EUR 1,768.34 (0.1165%) with 4 MWh and EUR 3,081.74 (0.2030%) with 6 MWh.
The combined-market gains were EUR 103.07 and EUR 150.77 respectively. Both
activation orders gave the same paired gains. The combined-market improvement
was concentrated on two dates and was zero on aFRR-eligible dates.

The 2 MWh default remains unchanged. See [the results](recovery-budget-results.md)
and the immutable [registered plan](recovery-budget-plan.json). Physical charge,
independent fills, daily cash, chronology, closing targets and applicable reserve
delivery were checked before the results were aggregated.

Test a deployable change against this control after the diagnostics identify its
target. Reuse existing forecast recalibration, continuation-value and overnight
target studies before adding another model. Evaluate any candidate after costs,
with independent fill and delivery protections, daily loss risk and solve time.
Historical development results do not replace a genuinely unseen evaluation.
Continuous and aFRR require separate matched execution and activation studies.

The tested late-stage terminal tolerances were 2 MWh (control), 4 MWh and 6 MWh.
IDA1 and awarded reserve retained their original 2 MWh protection.
Keep the DA schedule, overnight charge commitments, fees, quote choices and
liquidity assumptions fixed. Preserve worst-case physical feasibility for
independent fills and reachability of the closing target; include the actual
corrective energy and its charges in profit. First compare DA + IDA1Ã¢â‚¬â€œ3 on the
same year, then validate any candidate with continuous and aFRR enabled on
matching verified dates. Report total net profit, corrective MWh, daily and
worst-decile losses, turnover, monthly consistency and solve time. These dates
are development data; no historical winner becomes the default automatically.

The next development milestone is decision-time forecast calibration and
accepted-fill economics. Compare the existing calibration options before
introducing another predictor, retain the present physical protections, and
evaluate gains after recovery costs. A new perfect-foresight capture claim for
the broader budget needs a matched reference; the former 2 MWh oracle is not
automatically an upper bound on the new policy.

## Milestone 3: forecast calibration (complete)

The earlier shell-startup blocker is resolved. The original Gurobi DA control
reproduced; recent calibration added EUR 15,714.47 (1.0373%) to annual DA-only
net profit and EUR 1,690.77 (0.4721%) in the matched summer DA-only window.
The five-variant replay covered all 365 annual auction dates and 62 combined-market
dates. All three corrections together added EUR 13,500.23 across the auctions
and lost EUR 86.51 in the combined window under both activation orders. Neither
single intraday correction improved the annual result. The annual gain came
from six improving and six weakening months. October added EUR 11,418.45.
See the [calibration results](forecast-calibration-results.md),
[registered plan](forecast-calibration-plan.json) and
[continuation goal](continuation-handoff.md).

## Milestone 4: charge-matched calibration (complete)

In the summer replay, recent DA calibration increased gross DA cash and
reduced capacity and activation cash. DA overnight carry also moved net cash
between adjoining delivery days. The [registered follow-up](forecast-coordination-plan.json)
tests the recent DA median with a fixed two-day control charge commitment at
each boundary. Intraday execution, costs and reserve protections use their
original models. The [follow-up replay](forecast-coordination-results.md) lost
EUR 4,244.69 across the annual auctions and EUR 487.59 in the combined window
against the two-day control. It lost EUR 4,142.14 on annual day-ahead dispatch
alone. Preserving the daily target removed the earlier annual gain. The
next forecast comparison should measure the value of the second-day forecast
and carried charge, with the first-day forecast and execution model held fixed.
The [prospective window](pilot-validation-plan.md) stays sealed for that review.

## Milestone 5: second-day forecast alignment (complete)

The [second-day study](forward-horizon-results.md) changed the forward price
curve with the first-day forecast, execution policy and costs fixed. Aligning
the two forecast levels added EUR 56,039.45 across the annual auctions and
EUR 5,348.07 in the combined summer market replay under each activation order.
It improved 11 of 12 auction months. Annual worst-decile daily cash fell by
EUR 84.28. A common forecast-based inventory mark improved the marked tail,
which identifies cash timing as a consideration for the owner. The raw daily
cash threshold stays in force for the prospective selection.

The recent residual correction lowered price MAE and reduced profits. The
realized second-day input also reduced day-ahead profits with the original
first-day forecast still in place. The evidence supports testing the forecast
level relationship and its effect on cash before adding new predictor inputs.

## Milestone 6: first-day forecast cash screen (complete)

The [cash-screen follow-up](forward-cash-screen-results.md) accepts alignment
when its lower-decile first-day forecast cash relative to the original schedule
is within the existing EUR 500 budget. The screened policy added EUR 65,576.13
across the annual auctions (4.32%) and EUR 5,251.76 in the summer portfolio
(1.45%). Worst-decile daily cash improved EUR 218.91 and EUR 1,170.50 respectively.
It improved 11 auction months and both summer months. It lost EUR 1,493.55 on
aFRR-eligible summer dates. The [prospective selection](forward-horizon-selection.json)
freezes the screened challenger for March–May 2027, with the original two-day
policy as control. Default promotion requires the independent evaluation and
owner approval.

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
