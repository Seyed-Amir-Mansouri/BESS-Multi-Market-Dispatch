# What the 20 MW battery could earn from aFRR in isolation

**The earlier €125,647.52 was capacity cash in a portfolio optimized for total profit.** That portfolio also traded wholesale. It never tried to maximize capacity revenue. On the same 254 development dates, a separate capacity-only objective reaches **€310,206.31** with the same opening and closing energy, enough stored energy for every award to be called in full, and no competing wholesale arbitrage. The trade-off is the wholesale income surrendered to run that schedule. Subtracting these two capacity figures cannot tell us the portfolio improvement.

The [frozen control and registered cohort](recovery-study.md) cover **254 nonconsecutive delivery dates from 1 November 2025 through 21 September 2026** in mainland Spain. A had a confirmed wholesale position by the capacity decision on 206 dates. The other 48 get no capacity or balancing energy in every variant here. The control received €64,880.77 of capacity cash and −€1,109.07 of mandatory activation cash in the replay. Total net was €1,032,269.14 across all included markets. All figures below are conditional hindsight diagnostics. No forecasting or production settings changed.

## Separate price, capacity and energy questions

The 20 MW / 40 MWh asset has 95% efficiency each way. For matched endpoints, one day-ahead transfer at the beginning of each day brings it from the original opening inventory to the original closing inventory as quickly as possible. It then sits idle except for reserve calls and recovery. No other day-ahead, intraday or mFRR activity is included. This **particular** transfer timing matters. The 20 MWh sensitivity starts and ends each day half full. It changes the asset's commitments and is unsuitable for a performance comparison with the control.

| Inventory policy | Available quarters | 20 MW at best published price | After fixed-volume re-clearing |
|---|---:|---:|---:|
| Original endpoints | 18,511 | €2,776,951 | €2,660,898 |
| 20 MWh at both ends | 18,746 | €2,804,674 | €2,687,547 |

Both screens ignore energy constraints and the cost of serving the awards. The first takes the best direction each quarter. The second can split 20 MW across directions under the bid and pricing rules below. **Neither screen is a feasible annual income estimate.**

| Endpoints | Protection | Gross capacity objective, feasible to upper bound | Net objective, feasible to upper bound | Net after extra €10/MWh stress | Days outside all-full protection under net objective |
|---|---|---:|---:|---:|---:|
| Original | 2 MWh limit | €155,165.23 to €155,165.25 | €202,527.05 to €202,527.10 | €192,784 | 31 |
| Original | Every call full | €310,206.31 to €310,206.32 | €467,302.59 to €467,302.59 | €435,044 | 0 |
| Original | Repeated duty plus one full call | €766,201.78 to €766,422.16 | €1,003,295.78 to €1,004,218.21 | €939,258 | 206 |
| Half full | 2 MWh limit | €294,127.95 to €294,127.98 | €364,405.28 to €364,405.31 | €352,595 | 56 |
| Half full | Every call full | €542,989.32 to €542,989.32 | €760,900.89 to €760,900.90 | €729,610 | 0 |
| Half full | Repeated duty plus one full call | €1,436,082.13 to €1,437,107.24 | €1,741,125.05 to €1,777,721.81 | €1,687,215 | 206 |

The two objectives produce **different bids**. Each range sums the feasible witnesses and the corresponding daily solver bounds for that objective only. The ranges measure optimization tolerance within a model. Execution uncertainty is separate. The stress simply debits €10 per MWh of absolute activation and closing correction on the same net schedules. No reoptimization.

* **Repeated duty plus one full call** protects each direction separately against the sum of lagged activation fractions and the additional energy for any one full interval. In hindsight, the same test using realized fractions also has to pass. No netting against an opposite call. That retrospective filter cannot be used to select live bids.
* **2 MWh limit** adds the control's 2 MWh cap on each isolated full call and on cumulative forecast duty, applied to this idle schedule. It can still allow multiple awards whose simultaneous full use would exceed available energy.
* **Every call full** budgets the entire upward volume against available charge and the entire downward volume against empty space. It also checks the closing window's recovery power independently in both directions. Removing the 2 MWh cap and requiring every call changes two constraints. Neither of these two stricter cases contains the other.

The half-full sensitivity increases all-full gross capacity by €232,783.01. Daily handoffs and the timing of wholesale trades are therefore material. The higher repeated-duty estimates depend heavily on the assumed call pattern. On **every** eligible day, their net schedules fail the stronger all-full test. Use the all-full case as a conservative starting point for studying actual joint decisions.

## What makes up the modeled net

The following rows use the original handoffs and the **net** objective. Average reserved power includes every quarter on all 254 dates, including zeros. Activated energy is measured at the AC meter.

| Protection | Average MW | Up / down MWh | Capacity | Activation | Closing imbalance | Wear | Incremental net |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 MWh limit | 0.61 | 56 / 487 | €137,900 | €40,381 | €26,557 | −€2,311 | €202,527 |
| Every call full | 0.96 | 117 / 1,639 | €261,454 | €121,659 | €91,840 | −€7,651 | €467,303 |
| Repeated duty plus one full call | 4.71 | 212 / 3,260 | €708,042 | €105,692 | €204,751 | −€15,189 | €1,003,296 |

The common transfer costs **€14,487.32 net** across all dates, including €0.0407/MWh scheduled import fees and €5/MWh discharge wear. With that transfer, the three totals become €188,039.73, €452,815.27 and €988,808.46. No transfer is needed in the half-full sensitivity. Totals use unrounded values.

In the all-full net case, €230,558.77 of capacity came from downward reserves and €30,895.64 from upward reserves. The closing meter imported 56.25 MWh and exported 1,413.31 MWh. The positive imbalance entry comes from restoring stored energy after calls. It is not a bid in another market. Removing the entire **net** imbalance entry leaves €375,462.48 before transfer, an accounting sensitivity only. The required correction would still need to take place. Extreme energy prices also matter. On 11 April 2026, 7.31 MWh of upward activation contributed €10,510.73 under the historical price proxy. A new asset's activation volume and rate at such times are unknown.

## Scope of the evidence

[Spanish P.O. 7.2, sections 5 and 9 and Annex I](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) and the [2026 revision](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-17285) distinguish capacity awards from mandatory balancing energy availability. A provider must offer at least its awarded MW into energy and is responsible for necessary wholesale programme changes. [P.O. 14.4 section 17](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) values capacity in MW times €/MW per quarter. Activated energy uses MWh separately.

* The 254 archived directional books reconcile to historical marginal prices. Fix the accepted volume in each direction and insert one divisible block of 1–20 whole MW, with at most 20 MW across both directions. Bid one positive cent below the first displaced price, require enough strictly more expensive volume and reprice the marginal MW. No guessed allocation of tied marginal blocks. A separate merit-order implementation checks each change of quote. Real procurement can vary with price, tolerance, divisibility, eligibility and system constraints. Fixed procurement is conditional.
* Use a mandatory energy offer on every awarded MW at the pilot's replacement-cost calculation using the mean known DA price in the five closing quarters. Use a cent spread if necessary. A quarter's historical normalized duty applies only if its effective directional energy rate clears that limit. This proxy lacks the battery's actual qualification, BSP allocation, second-by-second instructions, telemetry, ramps, energy price impact and non-delivery penalties. Full-call energy cover cannot certify ramp tracking or participation.
* During the last five quarters no reserve is sold. Restore the exact target at rated power as late as physically necessary. Charge the signed imbalance settlement on the residual meter adjustment and €5 per discharged MWh. Activation is removed before settling the deviation. No corrective trade is credited. This reproduces the pilot convention. Permission to rely on such systematic deviations and the actual costs of approved replacement trades require operator evidence. No actionable revenue claim follows from the closing cash.
* Replay both activation orders and independently rebuild the meter, reserve exposures, cash and final inventory. Across 3,048 day, policy, guard and objective combinations, zero modeled activation MWh were missed and maximum closing error was below 0.000001 MWh. Those checks apply to the modeled profiles. They do not prove availability on other call sequences.

## Reproduction

Use the [registered inputs](recovery-study.md), original local curve archive and a working local Gurobi license. Run from the repository root in order.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_capacity_books
    .\.venv\Scripts\python.exe -B -m experiments.recovery_afrr_study
    .\.venv\Scripts\python.exe -B -m experiments.recovery_afrr_report
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_afrr_standalone tests.test_recovery_single_call

The study can resume verified dates or run disjoint --months partitions. The measured run used four partitions and one solver thread per problem, with a one-second limit per objective. Cumulative day processing took 884 seconds across workers, excluding book assembly, startup and reporting. Time limits affected 33 and 49 matched repeated-duty gross and net problems respectively, and 152 and 187 half-full ones. Other settings reached solver tolerance. Time-limited incumbents can vary across runs. Keep the receipt and bounds with each result. The local runs/recovery-study tree holds the capacity-books-v1 inputs, afrr-standalone-v1 daily schedules and afrr-report-v1 verified daily, monthly and total cash files. A separate prospective sample remains reserved.
