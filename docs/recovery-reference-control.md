# How much is better charge restoration worth?

Across the [same 254 development dates](recovery-portfolio-dates.csv), the two-day control earned €1,032,269.14. Distributing the charge correction earned €1,034,455.31. On the identical trades, an optimizer that knew the closing settlement prices in advance earned **€1,036,542.68**. The change earned €2,186.17 of the €4,273.54 timing opportunity, leaving **€2,087.37**. Even a perfect closing-price forecast would therefore have limited value unless the underlying market decisions changed.

## Two different comparisons

**Fixed market decisions.** The [recovery study](recovery-dispatch-design.md) retains the actual DA and intraday schedules, capacity awards, activation, charges, fees and five or eight closing quarters. Re-solving each day with the recorded inventory and common handoff gives the sharp timing comparison above.

**Variable market decisions.** Re-open the portfolio choices on these dates with the original 2 MWh guard. Compare compulsory late correction on the reserve branch with freedom to time a necessary one-way correction. The resulting bounds are wide. They are useful for checking the scale of the problem, unsuitable for ranking policies by capture.

| Portfolio | Strategy | Feasible lower | Upper bound | Gap | Captured |
|---|---:|---:|---:|---:|---:|
| A, original reserve repair | €1,032,269 | €1,100,773 | €1,631,187 | €68,504–598,917 | 63.28–93.78% |
| Same markets with one-way repair timing | €1,034,455 | €1,102,294 | €1,711,881 | €67,839–677,425 | 60.43–93.85% |

The [earlier €1.617m incumbent](balancing-reference.md) represents a different execution test. Its sizing could rely on simultaneous outcomes at the intraday auctions. Of the best newly reconstructed paths, 239 dates failed a unilateral-fill stress. This count cannot be assigned to undocumented archived schedules. The newly scored lower estimates retain the actual control trades as one option. Those trades passed the necessary stress on the known fills but unfilled exposure cannot be independently established from those fills. Excluding that option entirely leaves lower witnesses of €1,075,894 for A and €1,076,319 for flexible timing, each with zero intraday orders. All results share the original public execution assumptions and confirmation limitations.

The [separate coordinated references](recovery-reference.md) have their own quote, inventory, mFRR and scenario constraints. They cannot be used as bounds here.

## How to verify the portfolio estimates

* Lower estimates take the best daily value from the actual control trades, a new full-information DA dispatch, or that dispatch with conservative capacity offers. For the third choice, re-clear the original q25 offers, protect full calls throughout the nominal path, allow one quarter per direction of at most 7 MW, submit mandatory energy, replay the physical meter and value restoration. Restricting the search this way yields feasible schedules but sacrifices possible upside. Cash respects the same plant, prices, import fee, discharge wear and charge endpoints. The run took 56.9 seconds including checks.
* The ordinary eight-quarter branch already allows one-way timing. The five-quarter reserve branch previously forced a late correction. For any one-way feasible schedule the late projection can still reach the handoff in the same direction. For a required discharge, following the nominal schedule until the upper reachable boundary keeps the largest possible remaining state. It cannot fall below the lower reachable boundary if a feasible one-way path exists. The argument reverses for charging. Both timings therefore distribute the same total stored-energy correction. The original upper bound still applies to the corresponding late schedule.
* Bound how much the timing could improve. Write v for the nominal ending error towards the chosen side, c for its remaining admissible margin from the target (at most 2 MWh, clipped at the battery boundary) and d for the opposite margin. Then −d ≤ v ≤ c. The original single-call and repeated-call guards require each full shift and the sum weighted by the duty assumptions to be at most c−v. This follows from [full-call protection](../bess_optimizer/afrr_capacity_hindsight.py) and [cumulative protection](../bess_optimizer/activation_risk.py). Normalize by c−v. With a unit budget and individual limits of one, maximize the historical activation-weighted sum by taking the highest activation per unit duty first. Zero-duty items consume no budget. Calling this value R, the directional correction cannot exceed the larger of c and (c+d)R−d. This deliberately ignores offsetting activation.
* For directional settlement price p the marginal cash per stored MWh before any change in sign is either p/0.95 or 0.95(p−5), up to a common sign. The scheduled fee is fixed. Multiply the range of these slopes in the closing window by the directional bound. Add the larger direction's allowance only on days with reserve access. The resulting **€80,694** is slack in the upper bound. It is neither earned income nor a forecast of the timing opportunity. This argument relies on the registered fixed-mode guard, signed one-way recovery, linear wear and the archived upper bound.

Run from the root with the verified study inputs, archived portfolio receipts and Gurobi. Local output under runs/recovery-study/reference-recovery-v1 includes daily results, DA and reserve witnesses and run hashes.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_reference_control
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_reference_control
