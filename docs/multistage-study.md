# Valuing battery flexibility before day-ahead bidding

The decision is how much energy and power to keep available for later markets. The [study protocol](multistage-protocol.json) freezes the controls, trial limit and acceptance criteria. The published branch at `8fa028e` supplies the 20 MW / 40 MWh two-day portfolio. All 254 dates in the [daily inventory](multistage-coverage.csv) have prior exposure. They can identify problems and reject weak designs. They cannot establish future performance.

## What the controls tell us

The largest prior coordinated result was **€1,075,384.44** across 254 nonconsecutive delivery dates from 1 November 2025 through 21 September 2026. It failed its design and downside requirements. Its [matched hindsight range](recovery-reference.md) was €1,341,255.56–€1,417,461.58. Of the **€265,871.12** difference to the feasible schedule at the lower end, €130,764.93 came from aFRR capacity and €87,714.08 from activation cash. These lines explain **82.17%** of that gap. Changing the schedule also changes wholesale profits, settlement, wear and the ability to meet other commitments. The sum cannot be treated as independently available revenue.

The primary economic control C earned **€1,032,899.94** including scheduled mFRR. Control A earned €1,032,269.14. Both prior coordination variants stay rejected. Reusing the earlier hindsight figure for a different action set would invalidate the comparison.

## Was spare power enough?

For the original signed day-ahead schedule, test one hypothetical 1 MW call in one quarter, with no other service awards. Require sufficient power in the current mode, energy for a full call under the independent-direction safeguard, every later scheduled movement and a feasible return to the same closing charge. Keep the final five quarters for restoration. Each quarter is tested separately. The counts measure flexibility under this safeguard and cannot be summed as deliverable offers.

| Delivery dates with timely DA confirmation for capacity | Days | Upward slots with spare power | Also pass energy checks | Days with no feasible upward slot |
|---|---:|---:|---:|---:|
| 1 Nov 2025 – 30 Apr 2026 | 114 | 8,885 | 305 (3.4%) | 105 |
| 1 May – 21 Sep 2026 | 92 | 7,575 | 2,646 (34.9%) | 14 |
| Total | 206 | 16,460 | 2,951 (17.9%) | 119 |

A 1 MW downward call passed the same test in 2,158 of 16,159 quarters with spare power. Three of the 206 days had no downward slot. The large difference between periods makes a single all-date average a weak guide to the value of rescheduling. The next comparison must charge for the foregone wholesale opportunity, actual activations and replenishment, including days when a bid earns nothing.

## Which market decisions can be reconstructed?

- **Day-ahead and capacity.** All 254 signed plans have a two-day horizon. The public DA receipt preceded the modeled capacity gate on 206 dates. Withhold dependent orders on the other 48.
- **IDA1.** There were 220 cleared dates and 34 cancellations. A timely DA receipt preceded 174 cleared sessions. On 51 cleared dates the volume report timestamp was at or before IDA1 close. Exclude these timestamps from confirmation evidence. Across the 220 dates, only 86 reports fall strictly after the IDA1 cutoff and before capacity bidding closes. On 71 dates both public clocks are in sequence. These are screening counts before adding processing time, checking forecast availability or simulating fills. A later receipt can still support a later decision.
- **IDA2 and IDA3.** The frozen inputs include forecasts on 217 and 240 dates, respectively. Check the actual position and previous confirmations at each gate. A missing forecast cannot justify placing a new order.
- **Continuous intraday.** Pinned August and September files contain both prior and delivery-day order and transaction sessions for 26 dates. The previous September timing and price reconciliation overlaps nine of those dates, on 1–5, 7–8 and 10–11 September 2026. Four also pass the strict IDA1 clock sequence, on 4, 7, 8 and 10 September. August 6 and 24 pass the clock sequence and archive checks but require further event reconciliation. These are all in the 24-round regime. No 96-round delivery date overlaps the core. Public events alone do not prove executable access, queue priority or actual fills.
- **Scheduled mFRR and settlement.** Recheck assigned quantities, ramps and earlier awards at each gate. Treat remaining deviations as signed settlement. No voluntary imbalance positions.

Do not condition orders on later report availability. For example, if IDA1 is pending at capacity close, protect both potential positions or abstain from the dependent action. Retain outages, cancellations and zero orders in each declared comparison. Report both the same-date event comparison and the whole core separately.

## Reproduce the input checks

Run from the study checkout. Supply the original archive workspace containing the frozen source files and runs. The private market and model archives are excluded from Git. Omit `--dates` for a read-only summary or specify an unused file for an exact inventory comparison.

```powershell
python -B -m experiments.multistage_coverage --archive ../.. --dates inventory-check.csv
python -B -m unittest discover -s tests -p "test_multistage*.py"
```

The check verifies the prior strategy lock, exact dates, original source hashes, both sets of daily tapes, six portfolio outputs, two reference outputs and four event ZIPs. It reconciles daily signed cash, volumes and published aggregate bounds before calculating the inventory. It does not open the saved model pickle for execution or fit any model.

## Independent check

Reserve **1 March through 31 May 2028** inclusive, after all existing study reservations through 29 February 2028. Before the first day-ahead gate, freeze one qualifying candidate at most and record the control, dated rules, receipts, input hashes, deadlines, costs and fallbacks. Preserve all 92 dates and require at least 60 complete dates across all three months. Missing prior decision logs or inadequate evidence leave the strategy unvalidated. No default setting, public release or live order changes in this study.
