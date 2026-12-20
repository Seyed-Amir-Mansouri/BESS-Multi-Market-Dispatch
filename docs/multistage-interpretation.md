# How to read the multistage comparisons

## Decision sequence

The decision date is the Madrid delivery day. At noon on the preceding day the day-ahead optimizer uses the signed two-day proposal, known opening and closing energy, forecast price paths and pre-auction reserve values. Both linked policies choose a single program across the price scenarios. Later hypothetical volumes are only used to estimate the benefit of preserving flexibility.

On this calendar the reserve bid is due at 16:00 on the preceding day. A late or absent DA confirmation prevents that bid. The capacity decision chooses a quote and MW before seeing the day's public offer ladder. The simulated award triggers mandatory energy pricing. At 22:00 and at 10:00 on delivery day the IDA2 and IDA3 controllers respectively re-evaluate the residual schedule. IDA3 is limited to the afternoon. An outstanding auction decision blocks dependent trading until confirmed. The scheduled mFRR controller checks the 22:55 position, protects pending outcomes and re-evaluates at 27 minutes before delivery. A paid correction in the last five quarters restores the agreed charge. Its direction cannot alternate to harvest imbalance spreads.

The older event replay and IDA1 require additional gate and liquidity evidence. They are outside these core amounts. No scheduled imbalance speculation, voluntary balancing, direct exchange connection or verified participant execution is assumed.

## Controls and actions

| CSV name | Meaning |
|---|---|
| A | Frozen two-day control with DA, IDA2, IDA3, aFRR capacity, mandatory activation and residual settlement. |
| C | A with scheduled mFRR. Primary economic hurdle for any new policy. |
| restore | Earlier isolated correction-timing variant. |
| coord-original | Earlier coordination with €500 adverse-decile wholesale limit and every offered call protected. Same reference domain as the new policies. |
| coord-revised | Earlier €100 version. Uses its own, tighter hindsight calculation. |
| selector | First design test choosing between the signed plan and prior coordination. |
| protected-C | C day-ahead positions with C capacity sizes reduced to fit full-call protection and repriced at the common quote. Later trading follows the trial rules. |
| fixed-DA | C day-ahead positions with the linked policy's subsequent decisions. |
| linked | Joint wholesale planning and conditional reserve, activation, scheduled balancing and intraday valuation. |
| refined-fixed-DA | C day-ahead positions with the final trial's subsequent decisions. |
| refined | Final trial with absolute downside and a penalty for variable portfolio payments. |

Use the difference between linked and fixed-DA to isolate changing the DA plan when later rules are held fixed. Use fixed-DA minus C to measure the combined change in later rules. The two effects add to linked minus C. The same attribution applies to the refined pair. The individual market cash lines are accounting contributions and can move in opposite directions.

## Metrics

- All euro changes in the core and monthly tables are relative to C on the same dates. Percent change divides by C's total net. The stress table identifies the comparator separately. The adverse cost subtracts €10 for each MWh of combined aFRR and scheduled activation above the comparator **on that day**. Reductions do not earn a credit.
- An MW-quarter is one MW of reserve power for one 15-minute delivery period. Divide the total by four to express reserved MW-hours. This is separate from energy delivered. Gross traded and activated MWh count both directions positively. Signed euro cash distinguishes purchases from sales.
- The mean of the worst 10% uses the lowest 15, 11 or 26 net days in the design, later or combined sets. Each portfolio gets its own worst dates. The lowest paired change instead compares the same date. The 2.5% and 97.5% paired resampling endpoints use 10,000 circular seven-observation block draws. Eligible dates have gaps and there are few months.
- For common feasible actions, compare every controller to the same hindsight bounds. The lower endpoint takes the highest **whole feasible daily net** among earlier witnesses and newly verified portfolios. Every candidate uses the same fixed daily charge handoff, so these daily schedules can be compared consistently. The upper endpoint uses the previous €500 mathematical relaxation. The net gap is the bound minus net profit. The capture range divides net by the upper and lower bounds, respectively. Prior €100 and €500 actions have different bounds. Blank ratios mean no matching calculation is claimed.
- The reference CSV sums the market cash of the feasible witness. The optimistic upper bound has no asserted executable market split. Auction fees are included in IDA cash. Wear and final import fees are negative costs. The residual settlement line is signed.
- Timing uses prepared local data. The median, 95th percentile and maximum include preparation of the day's history and the policy replay where measured. The selector's earlier design measurements cover prepared replay only. Fixed DA controls reuse an archived program. Input reconstruction, training, live feeds, private acknowledgments and telemetry are outside those timings. Forecast mean absolute error measures daily capacity cash on selected bids on confirmed dates. It is separate from hindsight capture.

## Evidence

The [calendar and receipt protocol](multistage-protocol.json), [design diagnosis](multistage-linked-design.md), [final trial rules](multistage-refinement.md) and [chronological lock](multistage-rolling-lock.json) identify what was fixed. Both linked trials failed the initial design gates. All later results are diagnostics. No further tuning on those results or claim of independent validation is permitted by the study design.
