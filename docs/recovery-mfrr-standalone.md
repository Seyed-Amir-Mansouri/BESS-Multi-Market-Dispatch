# Scheduled mFRR and the cost of restoring charge

**A downward activation can buy cheap energy. The value depends on how that energy is subsequently sold.** With 20 MW available in the standalone replay, scheduled mFRR cash was **−€23,074.84**. Closing imbalance settlement contributed **+€229,722.23**. After €14,360.56 of wear, the modeled service result was **+€192,286.83**. This depends on systematic late corrections being physically possible and paid at the modeled prices. A participant needs a verified route for the energy and an agreed balance-responsibility arrangement before relying on this result.

Use the same [254 registered mainland Spain dates](recovery-study.md) between **1 November 2025 and 21 September 2026**. Each date has 96 quarters and reconciled active scheduled mFRR observations. Preserve the earlier conservative readiness filter, including its confirmation of submitted IDA2 positions even though the isolated battery trades no IDA. **214 dates** passed. Keep the 40 others at zero service. The calendar has gaps and the results are from development data.

## Where the money comes from

The pilot's original protected quote formula is applied to an idle battery. With the original handoffs, the same front-loaded DA inventory transfer as the [standalone aFRR study](recovery-afrr-standalone.md) costs €14,487.32 across the sample. Incremental results exclude this common transfer. Wholesale arbitrage, intraday trading, aFRR and direct mFRR are all absent. It would double count flexibility to add this table to the existing portfolio.

| 20 MW, original endpoints, limited depth | Protected prices | Feasible hindsight schedule |
|---|---:|---:|
| Upward energy | 148.50 MWh | 330.00 MWh |
| Downward energy | 3,034.75 MWh | 4,687.75 MWh |
| Upward cash | +€24,809.58 | +€48,982.43 |
| Downward cash | −€47,884.42 | −€16,270.80 |
| Closing correction | 2,871.26 MWh | 4,210.99 MWh |
| Closing imbalance | +€229,722.23 | +€325,740.02 |
| Discharge wear, including restoration | −€14,360.56 | −€21,889.47 |
| **Incremental net** | **€192,286.83** | **€336,562.18** |
| Net including inventory transfer | €177,799.50 | €322,074.85 |
| Incremental net after an additional €10/MWh on activation and correction | €131,741.75 | €244,274.73 |

With the corresponding upper bound of **€338,109.69**, this is **56.87% to 57.13%** of conditional hindsight, leaving **€144,275.35 to €145,822.86**. The protected quote rule uses known day-ahead prices at the decision. Both the assumed execution and recovery model affect capture. This percentage says nothing about forecast accuracy or total portfolio capture.

Restoration for the protected prices exported 2,723.61 MWh and imported 147.65 MWh. A change of roughly €66.97/MWh against the strategy on all correction energy exhausts its incremental net. Scheduled energy and wear alone total **−€37,435.40**. Simply omitting the restoration would violate the required final charge. Replacing it by a guaranteed trade would assume liquidity we have not established. The closing imbalance is the largest dependency.

## Availability and execution sensitivities

The price-only screen takes the best positive gross payment each idle quarter, up to the stated power and screened volume. It ignores energy, restoration, prices of opposite calls and pending requests. The two hindsight columns below bound net achievable within the stated model. The same causal quote rule is used throughout. Amounts in euros use the same 254 dates.

| Inventory | Tranche | Energy budget | Depth | Gross screen | Protected net | Hindsight net, feasible to upper | Worst day | Mean of worst 26 |
|---|---:|---|---|---:|---:|---:|---:|---:|
| Original | 5 MW | 2 MWh | Limited | 883,654 | 10,061 | 26,317 to 26,545 | −1,449 | −107 |
| Original | 5 MW | Physical | Limited | 883,654 | 96,556 | 246,031 to 247,402 | −4,086 | −191 |
| Original | 20 MW | Physical | Limited | 2,736,568 | 192,287 | 336,562 to 338,110 | −4,174 | −218 |
| Original | 20 MW | Physical | Half | 2,214,688 | 187,943 | 329,398 to 330,885 | −4,172 | −209 |
| Original | 20 MW | Physical | Competitive | 6,240,104 | 202,676 | 404,754 to 406,393 | −4,553 | −247 |
| 20 MWh | 5 MW | 2 MWh | Limited | 892,665 | 15,277 | 54,638 to 56,959 | −1,449 | −110 |
| 20 MWh | 5 MW | Physical | Limited | 892,665 | 104,191 | 361,846 to 383,365 | −4,086 | −223 |
| 20 MWh | 20 MW | Physical | Limited | 2,764,521 | 180,744 | 498,679 to 523,667 | −4,163 | −311 |
| 20 MWh | 20 MW | Physical | Half | 2,236,954 | 175,888 | 479,449 to 504,145 | −4,101 | −292 |
| 20 MWh | 20 MW | Physical | Competitive | 6,307,138 | 190,756 | 590,005 to 615,621 | −4,395 | −373 |

Moving from 2 MWh to the physical allowance at the same 5 MW adds €86,494.19 in this isolated model. Increasing to 20 MW adds another €95,731.20. Both changes worsen downside. The half-full case increases potential while reducing protected-price performance at 20 MW. Fixed charge handoffs explain part of the opportunity, but changing them alone does not ensure better decisions.

The 20 MW matched limited-depth rule earned positive net across all 11 represented months with ten individual loss days. The worst was **2 July 2026** at **−€4,174.10**. A downward purchase and subsequent 24.82 MWh correction exposed the battery to unfavorable closing prices. The recorded monthly amounts below are before transfer, rounded independently.

| Month | Included / ready days | Protected net | Feasible hindsight net |
|---|---:|---:|---:|
| Nov 2025 | 26 / 19 | €12,257 | €20,257 |
| Dec 2025 | 23 / 17 | €12,542 | €16,126 |
| Jan 2026 | 21 / 19 | €17,183 | €27,059 |
| Feb 2026 | 21 / 19 | €1,494 | €4,181 |
| Mar 2026 | 24 / 19 | €11,060 | €21,780 |
| Apr 2026 | 30 / 24 | €11,800 | €34,529 |
| May 2026 | 26 / 25 | €21,473 | €46,436 |
| Jun 2026 | 27 / 24 | €18,045 | €40,754 |
| Jul 2026 | 26 / 20 | €23,772 | €42,807 |
| Aug 2026 | 17 / 17 | €39,713 | €52,708 |
| Sep 2026 | 13 / 11 | €22,948 | €29,925 |

## What the simulation assumes

* [P.O. 3.1 in 2025](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) and the [2026 publication, section 13.1](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-17285) require available volumes in both directions before 23:00 the previous day, updates with changes to availability and a normal T−25 minute deadline. Keep the earlier study's 22:55 readiness and five-minute wholesale receipt delay. At T−27 minutes, assume receipt of scheduled assignments through t−2. The preceding bid remains fully at risk. Missing or delayed award messages beyond this assumption need a separate fallback. No trading messages were sent.
* A conditional qualification of 5 or 20 MW applies to a 20 MW / 40 MWh, 95%-each-way battery. At the initial gate allocate the independent directional budgets to the earliest feasible intervals first. At each subsequent gate the first available interval gets up to its tranche, after subtracting known awards and the outstanding previous bid. Later capacity can be released only after confirmed results. This is a conservative energy-limited nomination model. Qualification, split pumping and generation units, ramp limits and the operator's treatment of energy-limited availability require confirmation.
* For upward calls protect available charge and ability to recharge. For downward calls protect empty space and ability to discharge. No headroom is recycled from an opposite call. Use a fixed final five quarters and leave one idle quarter on each side of the service window for the shoulders of the ramps. No decision depends on the later aFRR outcome. The 2 MWh variant also limits each cumulative direction. No reliance on a future unconfirmed corrective order.
* [P.O. 7.3, Annex I](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) describes scheduled increments of 1 MW and cent-priced energy blocks. Assume scheduled-only divisible blocks. A 10-minute linear transition between adjacent calls, plus five-minute plateaux, is integrated through zero. A 20 MW reversal can require 4 MW/min. The battery and controller must be capable of this. The measured ramp energy difference relative to the square assignment is treated as an explicit PTR adjustment under the same tracking assumption as the [original scheduled study](mfrr-scheduled-replay.md). It is never sold again.
* [P.O. 14.4 sections 6 and 12](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) distinguish scheduled marginal energy payments from quarter-hour BRP imbalance. The model assumes a single-asset balance perimeter and no extra fees beyond the pilot costs. Public prices cannot establish the BRP's actual invoice, operator safeguards, intentional correction permissions, network constraints or the battery's acceptance. A separate [storage bid audit](mfrr-scheduled-evidence.md) found material execution uncertainty.
* The protected formula uses the last four known DA prices, efficiency, wear, a €20/MWh recovery adjustment, a DA spread floor and an additional €20/MWh hurdle. The execution screen requires at least €1/MWh price advantage. Competitive depth is bounded by the local assigned MW. Limited depth also caps at estimated residual divisible MW. Half depth halves that smaller cap and rounds down. The price of a new entrant, congestion, participant eligibility, cross-border matches and direct activations are unresolved. No additional feed was acquired.

## Hindsight method and checks

For each direction, a dynamic program retains free MW-quarters a and previously offered but ultimately unfilled MW-quarters b. With p = min(a, tranche) offered and x awarded, the next state is (a+b−p, p−x). Thus the next bid cannot use the just-observed award early. The program finds the highest signed cash less nominal wear at each total quantity. Combining the two directional tables relaxes simultaneous price consistency. Every feasible joint path is covered.

At a reversal from u to v MW of opposite signs, ramp integration cancels z = |uv| / (12 × (|u|+|v|)) MWh from each square direction. The total cancellation cannot exceed the sum of absolute MW-quarters divided by 24 or the smaller directional sum divided by 6. Bound its value with the largest marginal closing rate plus saved wear. For the lower bound replay candidate schedules through the actual pending-volume rule. Resolve competing directions, allow a competitively priced sub-block, and quote the remaining approved MW outside the historical range. Include the protected and zero schedules. The result is a feasible witness plus a relaxation bound under this specific model. A smaller depth is recomputed separately.

Tests enumerate short paths and check the directional values, two-sided bounds, delayed release, activation signs, ramps, and absence of price leakage into earlier offers. Both account equations agree on each saved schedule. Maximum closing error is below 0.000001 MWh. A future strategy should explicitly price secured restoration and curtail service when delivery and restoration cannot be supported. No live-use or portfolio improvement is inferred.

## Reproduction

From the repository root with the original local control and scheduled market evidence available, run

    .\.venv\Scripts\python.exe -B -m experiments.recovery_mfrr_study
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_mfrr_standalone tests.test_mfrr_scheduled_replay

Use --output with an unused path to repeat. The run took 88.0 seconds including local checks, ten configurations, both reference bounds and reporting. That is offline computation time. The default runs/recovery-study/mfrr-standalone-v1 directory contains bid and award arrays aligned to daily.csv, monthly and total cash files and an audit receipt. The protected future sample remains unopened.
