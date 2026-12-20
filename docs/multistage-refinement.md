# Final design trial for coordinated dispatch

## Reason for the change

The [initial linked trial](multistage-linked-design.md) overestimated the capacity payments of its selected bids by €21,979.03. Within the first 145 dates, 13 of the 15 lowest realized daily nets were in the weakest quarter of the signed schedule's forecast distribution, ranked by average profit on the lowest four of 32 wholesale price paths. The original model constrained losses **relative** to the signed schedule, leaving substantial risk when that schedule itself earned little.

## Fixed changes before the final design replay

1. Penalize absolute downside. Charge one euro in the optimization objective for each euro by which the lowest 10% mean of the plan's day-ahead cash falls below €500, the original daily risk budget. The penalty is a soft preference, excluded from settlement. Keep the existing €500 relative downside limit, trading permissions, offers and physical limits.
2. Discount uncertain capacity earnings in both post-DA price branches. Deduct one sample standard deviation divided by the square root of the number of earlier price scenarios from the estimated value of each MW, floored at zero. This is a risk penalty, with no statistical confidence claim.
3. At the reserve gate, rank each next feasible 1 MW lot by its incremental portfolio value after the same dispersion penalty. Update the dispersion using simultaneous historical price shocks across quarters. A concentrated allocation bears more risk when quarters tend to move together. Compare with abstention and the feasible projection of the control quantities. Quote at the same 25th percentile. Retain all full-call, closing, partial-fill and pending-order checks.

Keep both stress and base comparisons against the reduced C control. The original C remains the economic hurdle. The design has one remaining candidate, with no grid search or rolling tuning. Freeze the resulting rules for all later diagnostic checks even if this design fails. No promotion or forward performance claim.

```powershell
python -B -m experiments.multistage_refinement --archive ../.. --target runs/refined-design
python -B -m experiments.multistage_results --archive ../.. --source runs/refined-design --csv runs/refined-results.csv
```
