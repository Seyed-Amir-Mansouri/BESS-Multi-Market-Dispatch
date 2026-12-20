# Scheduled mFRR on the two-day battery strategy

**Case C adds a small, uncertain gain.** For the 20 MW / 40 MWh reference asset the protected quotes with distributed recovery added **€630.80 (+0.059%)** in the limited-depth replay. Other execution assumptions gave **€505.98 to €977.09**. These are development scenarios for an incremental 5 MW service with a 2 MWh stored-energy risk limit. A full-size market opportunity and a commercial earnings forecast would need separate evidence.

Keep this as an operator-review benchmark. Do not promote it. The gain is sensitive to the cost of restoring charge. Seven of the eleven represented months improved with protected pricing, three deteriorated and one was flat. The strongest month alone supplied €410.19 in the limited-depth case. Test earlier wholesale and redispatch coordination before increasing bid size.

## Matched days and markets

The control reconstruction covers 281 dates from **1 November 2025 through 21 September 2026**. The [scheduled offer and pricing audit](mfrr-scheduled-evidence.md) flags 22 active direction-quarters on 19 of those days. Exclude all 19 dates in the primary paired comparison. They account for €45,139.62 of control earnings. The remaining **262 days** include 220 with timely day-ahead and IDA2 confirmations and 42 using A unchanged because the first mFRR submission could not be supported. The 220 confirmed dates span 1 November 2025 to 17 September 2026 and account for €927,057.15 of baseline net. Neither eligibility nor quotation uses subsequent archive completeness. Use the checked and ready flags in daily.csv for exact dates.

Both cases retain day-ahead, IDA2, IDA3, aFRR capacity, its mandatory activation and imbalance recovery. IDA1 and continuous intraday remain off. Each day starts and ends at the original charge. The asset retains 95% efficiency each way, €5 per discharged MWh, the existing auction fees, €0.0407 per MWh of scheduled wholesale import and no incremental tax or service fee in the base calculation. Figures are rounded separately.

| Contribution on 262 dates | A | C, protected quotes with limited depth |
|---|---:|---:|
| Day-ahead | €1,084,654.93 | €1,084,654.93 |
| IDA2 | €376.67 | €376.67 |
| IDA3 | €216.63 | €216.63 |
| aFRR capacity | €66,950.87 | €66,950.87 |
| Mandatory aFRR energy | −€1,406.51 | −€1,406.51 |
| Scheduled mFRR up | — | €1,841.26 |
| Scheduled mFRR down | — | −€772.93 |
| Imbalance settlement | €3,353.55 | €2,939.92 |
| Battery costs | −€80,199.12 | −€80,223.01 |
| **Net profit** | **€1,073,947.02** | **€1,074,577.82** |
| Worst day, 8 January 2026 | −€1,242.93 | −€1,242.93 |
| Mean of the 27 worst days | €558.46 | €560.32 |

At the limited depth, 34 quarters were assigned in the simulation. The battery delivered 10 MWh up and 16.25 MWh down. Scheduled cash was **€1,068.33**. Restoring charge reduced imbalance cash by €413.63 and wear increased by €23.89. Incremental delivery added value on 14 days and lost value on five. The average of the 27 worst daily **changes** was −€15.17. Portfolio downside and downside of the extra service are distinct.

## How prices and recovery changed the result

| Causal benchmark | Closing correction | Change at limited depth | Change at competitive full volume |
|---|---|---:|---:|
| Same-quarter day-ahead plus or minus €5/MWh | As late as feasible | −€3,512.79 | −€9,327.86 |
| Same day-ahead rule | Distributed | −€1,552.89 | −€5,261.33 |
| Include replacement cost and efficiency | As late as feasible | −€516.66 | −€909.09 |
| Include replacement cost and efficiency | Distributed | +€704.16 | +€875.76 |
| Additional €20/MWh price protection | As late as feasible | −€430.86 | −€347.59 |
| Additional €20/MWh price protection | Distributed | **+€630.80** | **+€977.09** |

The initial benchmark quotes up at day-ahead plus €5 and down at day-ahead minus €5. The replacement-cost benchmark uses the mean of the last four cleared day-ahead prices as a simple forecast for closing energy. Add €20/MWh for a purchase, floored at zero, and subtract €20/MWh for a sale. Include round-trip losses and wear when a new cycle is needed. A reduction of an existing trade has different economics. Take the higher upward hurdle and lower downward hurdle. Protected quotes add another €20/MWh of protection to these limits. Round outward to cents. No later balancing prices, assignments or provider closings are forecast inputs.

Both recovery methods preserve the baseline's actual correction plan. They address only the incremental charge difference in the original five or eight closing quarters. The distributed case attempts to remove an equal share of the remaining difference in each remaining quarter, subject to physical limits and exact handoff. The late case follows the original path until it must adjust. Neither observes future imbalance prices. Corrections enter the imbalance account once. They require operator review of permitted deviations and a viable balancing arrangement before use.

On **2 July 2026** the final quarter settled at **−€763.26/MWh**. With the replacement-cost quotes the extra daily loss was €1,459.02 under late correction and €441.89 with distributed correction. Protected pricing and distributed correction reduced that day's loss to €373.75. All dates remain in the comparison. The distributed change was investigated after seeing this exposure, so this is development evidence. No registered evaluation data were used.

### Monthly changes with protected quotes and distributed correction

| Delivery month | Days | A net | Limited-depth gain | Competitive gain |
|---|---:|---:|---:|---:|
| Nov 2025 | 26 | €101,458.01 | −€7.50 | −€15.51 |
| Dec 2025 | 23 | €47,090.23 | +€58.07 | +€58.07 |
| Jan 2026 | 22 | €43,753.53 | +€81.17 | +€100.49 |
| Feb 2026 | 22 | €66,926.30 | €0 | €0 |
| Mar 2026 | 25 | €88,625.44 | −€19.58 | −€19.58 |
| Apr 2026 | 30 | €107,579.10 | +€118.65 | +€165.82 |
| May 2026 | 29 | €137,724.84 | +€99.99 | +€118.56 |
| Jun 2026 | 27 | €125,776.02 | +€118.03 | +€118.03 |
| Jul 2026 | 27 | €128,909.79 | −€278.42 | −€155.58 |
| Aug 2026 | 18 | €121,811.78 | +€410.19 | +€519.15 |
| Sep 2026 through 21 Sep | 13 | €104,291.98 | +€50.20 | +€87.65 |

On the 148 paired days through 30 April the limited-depth gain was €230.82. On 114 days from 1 May it was €399.99. Removing the best month leaves €220.62. With 10,000 resamples of the eleven whole monthly differences the central 95% of resampled sums runs from −€362.00 to €1,644.37. This describes sample instability, with varying month lengths and incomplete coverage. It cannot certify performance on an unseen period.

## Execution and matched incremental hindsight

The following table varies the scoring assumptions while retaining the protected quotes, distributed recovery and 262-day calendar. Every proxy requires a local scheduled allocation in the offered direction, a price advantage of at least €1/MWh, and no more than the displayed local energy. At a 1 MW bid use a single whole block. Above that, model divisible whole MW with a minimum of 1 MW. Simulated assignments are conditional estimates. They are never used as evidence that the unit won an actual award.

| Assignment model | Portfolio net | Gain vs A | Best additional mFRR gain with hindsight | Gap on extra service | Share of extra gain captured |
|---|---:|---:|---:|---:|---:|
| Limited by traceable residual depth | €1,074,577.82 | +€630.80 | €6,586.32 | €5,955.52 | 9.58% |
| Competitive volume | €1,074,924.11 | +€977.09 | €10,912.60 | €9,935.51 | 8.95% |
| Half competitive volume rounded down | €1,074,452.99 | +€505.98 | €4,013.42 | €3,507.44 | 12.61% |
| Three-hour outages | €1,074,792.27 | +€845.26 | €9,222.53 | €8,377.28 | 9.17% |
| Reject downward calls at negative prices | €1,074,924.11 | +€977.09 | €10,158.09 | €9,181.00 | 9.62% |

Limited depth uses the conservative marginal volume in the [historical bid study](mfrr-scheduled-evidence.md). It missed many actual allocations. The competitive assumption permits the full eligible block and can overstate fills. Outages remove one in five successive three-hour groups, with the offset set by the date ordinal. The negative-price sensitivity reflects correlated misses observed in the storage evidence. There is no assumed guaranteed minimum profit. Zero awards everywhere would add €0 before access costs. An extra €10 per activated MWh reduces the protected gain to **€368.30** with limited depth and **€622.09** with competitive volume. The corresponding variable fee break-even points are €24.03 and €27.52 per MWh. Even a small fixed cost could consume the remainder.

**Interpretation of hindsight.** For each execution and recovery rule the reference changes the prices of the available mFRR bids. It preserves A's earlier trades, mandatory aFRR calls, gate sequence, automatic available volume, risk limits and handoffs. A has zero incremental mFRR cash by construction. The percentages divide the improvement by the corresponding best incremental improvement. They are distinct from the full portfolio profit capture for A. Comparing the entire estate to a reference that can change only a small service would misleadingly approach 100%. A full multi-market hindsight solve remains separate.

The price oracle can seek a qualifying upward assignment, a downward assignment or neither. It assumes the market participant can quote within a technical ±€2,000/MWh window, subject to operator verification. The observed price range is inside that window. Dynamic programming keeps cumulative gross MW by direction, the previous dispatch level, the next locked bid and the cash versus stored-energy combinations needed for the closing window. Labels with identical future actions are discarded only when dominated across the full range of possible marginal recovery prices, adjusted for efficiency and wear. Both recovery rules are monotone with respect to starting charge and cannot amplify a charge difference. Every selected path is resubmitted through the gate and award model and checked against independent physical settlement. Small cases also agree with exhaustive enumeration.

## Delivery, gate timing and limits of the evidence

1. Reconstruct IDA2 and IDA3 orders from the signed auction inputs, checking fills and cash against A. On 281 dates, orders appeared on 12 and 13 dates respectively. One IDA2 and two IDA3 responses lacked usable timestamps. The OMIE report issue time proxies the availability of the complete result. Model receipt five minutes later. Provisional offers at 22:55 Madrid on the previous day require confirmed day-ahead and any submitted IDA2 position. Keep the pending IDA3 risk before the 10:00 auction and until a submitted order's response arrives. Even a no-order outcome becomes available only at the gate. Retain the pre-auction envelope for a missing IDA3 time.
2. Model the available incremental tranche in both directions. The original auction's 2 MWh terminal tolerance constrains any one-sided IDA3 fill. Withhold capacity that would require knowing those results early. Apply the original repeated aFRR call margin plus a full call, respect the sale or purchase program when reducing it, reserve both ramp shoulders and keep closing charge reachable. The separate 2 MWh incremental allowance caps the conservative change to stored energy, with no credit for a future balancing trade. The first and last ramp cannot spill across a handoff or into recovery. An explicit qualified tranche and absence of additional site restrictions are assumptions. [P.O. 7.3 and initial submission requirements](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) require all technically available reserve to be offered and updated. The modeled volume, qualification and fallback handling need provider sign-off. An unconfirmed date is an access limitation in this study, never a recommendation to omit mandatory submissions.
3. At 27 minutes before delivery update the available volume two minutes before the regular cutoff. The provisional submission protects simultaneous fills. A later binding update allows for the full previous pending offer. Model the scheduled instruction at 7.5 minutes before delivery and one minute of receipt latency. Only calls two or more quarters earlier can affect the current bid. This assumes successful refreshes before each gate. The replay logs first and final sizes and does not model exchange message acknowledgments. Holding just the initial protected orders would yield €220.32 at limited depth and €322.27 at competitive volume. Changing the assumed OMIE delay to one or fifteen minutes leaves the protected results unchanged. At thirty minutes 218 dates remain available, with gains of €619.90 and €993.28 respectively.
4. [P.O. 7.2 Annex II and P.O. 7.3 Annex I](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) distinguish the provider's real-time program from quarter schedules. Approximate the incremental PC2 response by linear ten-minute ramps centered at each transition with five minutes at the assigned level. Integrate both signs separately even when consecutive calls reverse. For 1 MW isolated, the three quarter contributions are 1/48, 10/48 and 1/48 MWh. Assume the baseline is carried by the existing portfolio and the incremental ramp is allocated to this battery under continuous provider program tracking. The ramp difference from the square award enters the deviation adjustment. The same energy cannot also earn imbalance cash. See [P.O. 14.4 on EPTR, compliance and imbalance adjustments](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076). Actual provider dispatch, control cycles, performance penalties, telemetering, aggregation and settlement revisions require operator records.
5. The 97.092 MWh of mandatory modeled aFRR calls on the matched dates remain unchanged. Both order stresses have matching interval meters. The incremental action cannot cross their active power mode. Every measured case closed on target without extra pre-recovery imbalance. A further 952 one-sided full-call checks across 238 timely development dates tested the provisional and rolling submissions. These tests are separate from accepted-volume assumptions. Fresh [REE upward](https://www.esios.ree.es/es/analisis/763) and [downward](https://www.esios.ree.es/es/analisis/764) prices covered all 26,976 control quarters. Five upward and two downward values changed on 17 August, outside recovery and with zero deviations. All recovery prices agreed.

## Reproduce

Use the reconstructed control, the [scheduled execution archive](mfrr-scheduled-evidence.md), prepared auction stages and a compatible Gurobi installation. From the project root, choose new output directories when preserving previous experiments.

    .\.venv\Scripts\python.exe -B -m experiments.mfrr_positions
    .\.venv\Scripts\python.exe -B -m experiments.mfrr_scheduled_study
    .\.venv\Scripts\python.exe -B -m experiments.mfrr_scheduled_sensitivity --capture
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_mfrr_scheduled_replay tests.test_mfrr_scheduled_evidence

Only the optional receipt refresh needs ESIOS_API_KEY. Omit --capture to reuse the responses. Under runs/balancing-opportunity, mfrr-positions-v1 has the order confirmations, mfrr-replay-v2 has daily and monthly comparisons and the distributed-recovery orders, and mfrr-sensitivity-v2 has timing, cost and delivery checks. The outputs retain the archive flags. Do not combine alternative policy runs or count the disabled dates twice.

Reconstructing orders took 137.4 seconds. The 8,430 day, pricing, recovery and execution combinations including hindsight and verification took 75.3 seconds. On the 262 matched days, the original A strategy recorded 1,001.57 summed seconds. The protected limited-depth case added 1.86 seconds of computation for scheduling and settlement, excluding shared preparation, logging and the separate 1.62-second hindsight calculation. These local historical runtimes exclude external data transfer and live messaging.
