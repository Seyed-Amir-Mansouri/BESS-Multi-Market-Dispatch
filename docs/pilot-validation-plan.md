# Prospective pilot evaluation

## Reserved delivery window

Reserve **1 March through 31 May 2027**, inclusive, in the Spanish market delivery calendar. The first day-ahead decision is on 28 February. Record the reservation on 4 December 2026, before further policy tuning. The existing December 2026 through February 2027 window belongs to the previously registered four-auction study.

Exclude the reserved outcomes from development, policy selection and interim performance reports. After policy lock, a frozen rolling policy may use earlier outcomes from the window only after their verified publication and strictly before the applicable decision gate. Keep raw records, original receipt times, dependencies and the data manifest so the sequence can be reconstructed.

The cash-screened second-day alignment is the challenger for the reserved period. It passed the historical net-profit and worst-decile daily cash checks across both comparison windows. The [frozen selection](forward-horizon-selection.json) records the exact rule, dates, source fingerprints and measured outcomes. The local shadow release uses the current two-day policy as the control.

## Freeze before the first gate

Finish the registered historical comparisons before selecting a candidate. Record the selected commit and artifact hashes, asset settings, allowed market actions, timestamps and fallback rules. Lock the end-to-end control, candidate and evaluation code. The [forward study](forward-horizon-study.md#prospective-lock) includes a command to verify and record that selection before the gate. Where data permits, replay the one-day baseline as well. If the freeze misses the first gate, record a new untouched window before opening its outcomes.

Compare policies over identical dates with common opening and closing charge, asset limits, trading and battery costs, and modeled execution. Keep daily charge handoffs from each policy. Check chronological order from raw receipt timestamps through each decision, including days with daylight-saving changes. Check for late prices, incomplete dispatch, independent partial fills, unearned capacity cash, missing activations and reserve delivery failures. Rerun the matched hindsight reference whenever eligible actions or execution assumptions change.

## Review after the final close

Use the full reserved window for the primary comparison. Show auction results and the combined portfolio using a single date-by-market availability ledger. State how many dates have verified auction, continuous and reserve evidence, which reserve cash uses modeled activation, and which live inputs remain missing. Report both aFRR activation orders separately. Interval counts and overlapping date counts accompany any partial-coverage result. Report eligible and unavailable reserve dates separately. The historical screened variant improved combined cash overall and lost EUR 1,493.55 on the 24 aFRR-eligible dates, so the reserved portfolio review needs independent evidence on that subgroup.

Report paired net profit and the euro and percentage gaps to matched hindsight, monthly gains and losses, downside by worst day and worst-decile daily average, execution costs, corrective energy, market cash contributions and runtime. Show how gains vary with day-ahead price spread and market availability. Keep forecast accuracy and quantile coverage distinct from profit capture.

For pilot policy review, require positive paired after-cost improvement on the primary scope, gains in at least two of the three delivery months, a worst-decile average at least as high as the control, and verified physical and execution invariants. Require those checks separately on the combined scope when claiming a combined-market improvement. Record the largest losing month and the share of the total gain contributed by the strongest month. Approval is required before changing default settings.
