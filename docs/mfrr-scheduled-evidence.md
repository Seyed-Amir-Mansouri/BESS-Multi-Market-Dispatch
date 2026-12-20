# Scheduled mFRR in mainland Spain

## What the public records support

A simulation that fills every competitive order substantially overstates some storage awards. The first correction is to check the unit's scheduled energy before estimating the award. On **324 comparable historical storage bids across 79 days from 13 February through 14 September 2026**, this reduced absolute settlement cash error by **63.25%**. The remaining error is concentrated in downward bids. These are replay errors against observed assignments, separate from forecasting accuracy and from profit for the 20 MW / 40 MWh strategy.

| Hypothesis tested against the same 324 offers | Quantity within display precision | Sum of absolute cash errors | Calculated cash less observed cash |
|---|---:|---:|---:|
| Fill all offered MW after a favorable price | 223 (68.8%) | €5,271.88 | +€4,812.86 |
| Also cap reductions at scheduled whole MW | 296 (91.4%) | €1,937.67 | +€1,143.79 |
| Additionally cap at inferred divisible volume remaining at the margin | 174 (53.7%) | €8,698.85 | −€6,635.07 |

All three calculations use the same reported marginal rate and displayed unit energy. Absolute errors sum each observation's absolute euro difference before any cancellation. Aggregate errors retain their signs. The schedule check helped in seven months and tied in February. From May through 14 September, the absolute error fell from €4,992.66 to €1,925.68 on 284 bids. The early and late groups are retrospective development diagnostics. No reserved evaluation dates were used.

### The unit-level evidence

The [OMIE register of offering units](https://www.omie.es/informes_mercado/listados/lista_unidades.pdf) identifies UPXENC and UPXENV as Spanish storage purchase and sale codes. The case study uses only those codes, with no scaling to the research battery. The register does not establish a common meter, its available power or energy, or qualification for our hypothetical operator.

Across the 325-day archive, those codes offered on 181 days between 12 February and 18 September 2026. A total of 342 scheduled awards appeared on 84 days from 13 February through 15 September. Here are all their scheduled mFRR awards, including indivisible offers and outcomes outside the restricted error comparison.

| Direction | Assignments | Displayed MWh | Reconstructed gross settlement |
|---|---:|---:|---:|
| Up | 132 | 122.10 | +€15,870.19 |
| Down | 210 | 198.15 | −€1,762.55 |
| Total | 342 | 320.25 absolute | +€14,107.64 |

Gross settlement is the signed scheduled energy times the quarter's price, before wholesale energy, capacity, direct activation, other movements, charge recovery, losses, fees or wear. Display rounding alone permits up to €283.88 of aggregate absolute variation at those prices. No private invoice or metered delivery was available. A negative downward payment can purchase energy that has later value.

The closing program (I90DIA02, P48) minus the final continuous intraday program (36, PHFC) matched scheduled plus any direct mFRR assignment within display precision for **100 of 100 awards** with both program values printed. An additional 221 matched if blanks on existing rows count as zero. On 11 September the purchase program was absent for the entire day, leaving 21 awards without this check. On 10 September at 11:15 Madrid time the −1.3 MWh closing figure includes a separate −1.0 MWh direct assignment and −0.25 MWh scheduled assignment, with a blank starting cell. Only the scheduled component enters the table.

### Why some allocations were partial

[P.O. 7.3, Annex I §3.2.1](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) limits upward reductions of a purchase to the amount scheduled to be bought, and downward reductions of a sale to scheduled generation. A divisible block can be truncated if its minimum is respected. An indivisible block that breaches a limit is rejected. Technical limits, unavailability, minimum volumes and complex conditions can further restrict awards.

The comparison selects one divisible block of 1–20 integer MW per unit, direction, offer type and quarter with at least €1/MWh of price advantage. It includes zero awards. Of 325 such offers, one downward reduction on 4 August lacked an explicit starting program and is excluded from all three calculations. The program check floors the signed PHFC quantity converted to MW on the reducing side. It makes no assumption about the asset's nameplate on the increasing side. This is a retrospective approximation of the eligible program at validation. PHFC and P48 reports are unavailable to historical bids.

* **Up.** On 133 offers the quantity match improved from 48 to 121 and absolute error fell from €3,588.22 to €254.01. For example, on 24 June a program of −1.15 MWh implies a 4.6 MW scheduled purchase. A 5 MW offer to reduce that purchase could provide 4 whole MW, consistent with several 1 MWh awards.
* **Down.** On 191 comparable offers the match stayed at 175 and absolute error at €1,683.66. On 12, 14, 15 and 18 May, **eleven** 4 MW downward bids at favorable negative prices received zero scheduled energy. Counting them in full would invent €1,444.71 of receipts. The public file does not establish the reason for each rejection. These are clustered events, so future stress cases must allow multiple consecutive missed awards.
* **Depth stress.** For each unit the calculation removes all other compatible volume from the lower end of its displayed award range. Only divisible blocks explicitly quoted to cents at the marginal price can contribute. It deducts an extra 0.05 MW per compatible or incompatible block for displayed power precision, sums by direction and leaves a further 1 MW at the margin. Unverified prices, unmatched energy or an unexplained awarded quantity block the proxy. This conservative scenario misses many real allocations. It is unsuitable as the central fill assumption and cannot establish how the marginal price would move after a new offer.

## Pricing, volumes and the broader offer sample

[REE indicator 2197](https://www.esios.ree.es/es/analisis/2197) reports the marginal price of scheduled activation. Tables 07, 15 and 30 separate local scheduled awards (TERPRO), offer blocks and the scheduled marginal price. Exclude direct calls and cross-border flows. The price is **identical** in both REE reports for all 30,698 populated quarters from 1 November 2025 through 21 September 2026. These are two reports from the same operator. There were 2,382 actual zeros and 5,188 negative prices. Both reports omitted 498 quarters, 497 without displayed scheduled volume. At 17:45 Madrid time on 19 March 2026, 105.5 MWh up and 95.5 MWh down had no such price. Leave that quarter unvalued.

The earlier directional feeds 10398 and 10399 are weighted averages. They differed from the marginal price by over half a cent in 25,104 active direction-quarters. The absolute valuation difference on **system** quantities is €82,192,313.59. Never credit this to a battery. Use matched marginal prices to reconstruct ordinary scheduled settlements with direction applied to the energy. Special safeguard pricing still requires an operator check. [REE's settlement guide](https://www.ree.es/sites/default/files/12_CLIENTES/Documentos/normativa_guias/Guia_comprobacion_liquidacion_servicios_ajuste_sistema.pdf) identifies private closing and settlement records needed for an invoice check.

Of 54,885 active direction-quarters, 45,833 reconcile directly to the system feed within 0.05 MWh. The other 9,052 are consistent with cumulative display rounding. On 54,343 observations where each positive unit quantity permits a whole-MW interpretation, summing those MW reproduces the separate system volume within 0.05 MWh every time. Another 2,362 individual assignments contradict that interpretation. The ledger preserves their original values. Two unpriced direction-quarters and 21 with a quantity beyond compatible blocks leave 54,862 for the execution screen, of which 47,126 are on control dates.

Across all units, the price screen found 432,268 strictly favorable small single-block offers. Excluding 18 with awards above the displayed block plus tolerance leaves 385,126 full, 12,174 partial and 34,950 zero awards. That is **88.76%** of offered energy after treating awards within rounding of full size as full. Near the displayed marginal price the energy share falls to 47.07%. All 3,303,591 clearly unfavorable observations were unassigned. On a €1/MWh threshold the monthly share varied from 75.0% in May to 95.9% in February. For 6–20 MW offers the early versus late shares fell from 90.84% to 82.85% up and 94.00% to 80.23% down. Neither the broad sample nor the two storage codes establish a fixed probability of winning an order.

## Requirements for a battery replay

[REE's participation requirements](https://www.ree.es/es/clientes/generador/participacion-en-servicios-de-balance) and [P.O. 7.3](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) require qualified units and a balancing service provider. Spain joined MARI in December 2024. The local stack cannot reproduce European clearing, interconnector limits, private order conditions or all fallback decisions. Use scheduled-only blocks with a 1 MW minimum and increments, cent prices, a 12.5 minute full activation time and a quarter-hour energy commitment. For units also providing secondary regulation, Annex I specifies preparation, ramp, delivery and deactivation intervals. A quarter-hour energy balance alone does not establish deliverability.

Both the [2025 scheduling procedure](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) and [2026 revision](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-17285) call for initial available tertiary reserve offers before 23:00 the previous day, with revisions for schedule and availability changes. Final updates close 25 minutes before delivery. A qualified provider must reflect available reserve in both directions. Use price and technically available volume, with explicit protection for aFRR, previous calls and feasible charge recovery. Do not equate voluntarily qualifying for the service with selectively submitting only profitable quarters after observing results.

Indicator 2197 is published after delivery, nominally within 30 minutes after the period. The captured monthly files contain later updates. Both 2197 and I90 are scoring records here. Never expose their revised values to a bidding model. Evaluate the schedule limit, uncertain allocation and clustered misses separately from price prediction. Reprice the hindsight comparator whenever the strategy gains a new feasible action.

## Reproduce

After the supplemental archive audit, use a fresh output directory.

    .\.venv\Scripts\python.exe -B -m experiments.mfrr_scheduled_evidence --output runs/balancing-opportunity/mfrr-v4
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_mfrr_scheduled_evidence tests.test_balancing_archive_audit tests.test_balancing_public_capture tests.test_ree_afrr_i90

The four-worker execution took 26.07 seconds. The folder contains quarterly prices, quantities and screen flags, grouped observations, monthly checks, early versus late diagnostics, the storage ledger and an evidence file with timestamps and checksums. This runtime covers evidence processing only.
