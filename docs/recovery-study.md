# Can the battery restore its charge after providing balancing energy?

**The frozen schedule rejects upward reserve on every empty-close day.** A first physical test found that allowing a change to the final five quarters could restore 1 MW upward eligibility on 68 of the 174 empty-close days with a timely DA position. Simply removing the 2 MWh planning allowance recovered none at that size. The test measures isolated physical opportunities. It does not award bids or book revenue.

## Frozen comparison and independent evaluation

The [registered protocol](recovery-study-protocol.json) fixes the mainland Spain 20 MW / 40 MWh two-day control, exact date membership and evidence checksums before tuning. The fresh calculation used the archived decisions, market data and solver traces from the [prior comparison](balancing-reference.md). It rechecked portfolio branches, revalued the meter, and reproduced the ten strategies, 2,540 daily entries and 110 monthly entries. It did not refit the old policies or rerun their timed optimization. The independent physical and cash check uses directional aFRR energy, signed DA and intraday positions, imbalance, import fees and wear. Historical prices and fills are simulation inputs. The battery did not receive these payments.

* The 254 nonconsecutive dates from 1 November 2025 through 21 September 2026 contain 24,384 Madrid quarters. Control A earned €1,032,269.14 net. Its modeled capacity payments totaled €64,880.77, with €10,360.86 upward and €54,519.91 downward. Mandatory energy was −€1,109.07. Opening and closing charges are fixed by date. A uses DA, IDA2, IDA3, aFRR capacity, mandatory activation and imbalance settlement.
* The first 145 dates through 30 April are for design. The remaining 109 in May through September are for chronological development checks. Prior work has already inspected this history. None of it is independent evaluation.
* The first unused three-month window after existing reservations runs **1 December 2027 through 29 February 2028**. Those 91 future dates are excluded from development. No candidate has been locked. Missing participant evidence, incomplete coverage or changed market rules must be disclosed before any prospective result. No automatic promotion.

## Capacity unit and clock check

[P.O. 7.2, secondary reserve offer format](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2024-11535) specifies MW and €/MW per quarter-hour. [P.O. 14.4, sections 17.1 and 17.2](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) multiplies the assigned MW in each direction by its respective marginal price. A quarter-hour MW payment at that quoted unit requires no additional factor of 0.25 or 4. Activated energy uses measured MWh. The 15-minute conversion applies when deriving energy from average MW.

Holding the **published prices** unchanged and multiplying by our simulated awards gives €10,505.01 upward and €55,455.96 downward, or €65,960.97 gross. Inserting bids and re-clearing the book in the earlier backtest gives €1,080.20 less. This cross-check does not establish real battery acceptance. The difference is much smaller than the gap in the reported revenue mix.

[P.O. 3.1 section 9 in 2025](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2025-13076) and the [2026 publication](https://www.boe.es/diario_boe/txt.php?id=BOE-A-2026-17285) specify a normal 16:00 Madrid reserve gate and a provision tied to publication of the revised schedule. Keep the frozen control’s earlier normal deadline. Any use of an extension requires dated operator evidence. On 48 dates A lacked a confirmed position for this gate. No reserve income or further access was inferred on those dates.

## Which constraint prevents one more MW?

Before any capacity awards, take A’s confirmed DA plan. Apply just one full quarter of activation in one direction. For a signed AC injection x, positive for sales, the change in stored MWh is 0.95 × max(−x, 0) − max(x, 0) / 0.95. Check rated power, mode, the entire charge trajectory and reachability of the original closing target. The five protected closing quarters are never offered. The denominator for each direction is 206 eligible dates × 91 quarters = 18,746 possibilities.

| Test on each quarter independently | 1 MW up | 1 MW down | 10 MW up | 10 MW down |
|---|---:|---:|---:|---:|
| Power only | 16,550 | 16,250 | 16,294 | 16,139 |
| Also preserve operating mode | 16,539 | 16,199 | 16,022 | 15,941 |
| Frozen trajectory with 2 MWh allowance | 1,124 | 6,817 | 0 | 0 |
| Frozen trajectory without 2 MWh allowance | 1,124 | 6,817 | 933 | 5,775 |
| Final five quarters adjustable, still 2 MWh | 3,423 | 6,830 | 0 | 0 |
| Final five quarters adjustable without 2 MWh limit | 3,423 | 6,830 | 2,946 | 5,830 |
| Also allow hypothetical earlier 5 MW adjustments | 9,564 | 13,086 | 8,931 | 12,506 |
| Also permit an activation across zero power | 9,574 | 13,137 | 9,113 | 12,643 |
| Actual A bid at least this large | 238 | 2,069 | 0 | 0 |
| Simulated A award at least this large | 174 | 1,783 | 0 | 0 |

**Mechanism.** The current [reserve planner](../bess_optimizer/reserve.py) calculates the smallest remaining margin including the scheduled final charge. A loss caused by activation persists through all remaining programmed intervals in this test. If the battery is scheduled to end at zero, even a small extra discharge fails. The [hindsight guard](../bess_optimizer/afrr_capacity_hindsight.py) imposes a related constraint. It is a modeling choice. In the actual dispatch engine, the battery can already adjust power near the end to restore charge. The alternative screen tests whether that physical flexibility exists before making a bid.

**Magnitude.** A full 10 MW call represents 2.5 MWh of AC energy and at least 2.375 MWh of stored-energy change under the fixed modes. It always exceeds 2 MWh. For smaller calls, removing the terminal allowance alone still leaves the entire future discharge schedule unchanged. This distinction matters when selecting the next experiment.

**Caution.** These quarter counts cannot be added into one feasible daily bid or valued at observed prices. They exclude repeated activation, alternative fills, dispatch latency, pricing, liquidity, charges and market permissions. Actual A bids also face price selection, repeated-call stress and competing obligations. Neither an unaccepted corrective order nor a future deviation is treated here as a source of profit.

### Independent physical replay

The alternative first checks the available charge margin after each signal through the start of the final window. At the window entry the closing target must be reachable in five quarters at rated power. For the earlier-adjustment sensitivity, allow at most 5 MW of change from the original schedule starting one hour after the signal quarter ends. Cap total power at 20 MW. Backward propagation calculates how much deviation can be absorbed before each future constraint. A second forward calculation greedily restores the original energy trajectory as soon as possible. It verifies the largest eligible whole MW and, where mode permits, rejects the next MW. These checks cover both directions on every date. A higher planning allowance or a modeled imbalance repair requires separate economic and operational justification.

## Reproduce from local artifacts

Use the prior study’s local inputs, verified comparison artifacts and matching environment. Run from the repository root. Choose new output folders for new runs. Previous reports are preserved.

    .\.venv\Scripts\python.exe -B -m experiments.balancing_reference_report --output runs/recovery-study/recheck-1
    .\.venv\Scripts\python.exe -B -m experiments.recovery_cohort --recheck runs/recovery-study/recheck-1
    .\.venv\Scripts\python.exe -B -m experiments.recovery_single_call --recheck runs/recovery-study/recheck-1
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_single_call tests.test_balancing_reference tests.test_balancing_control_trace tests.test_mfrr_scheduled_replay

The single-call run took 26.4 seconds including local checks. The output under runs/recovery-study/single-call-v1 contains maximum MW by direction and quarter in probes.csv, counts by closing inventory and eligibility in summary.csv, and digests and units checks in audit.json.
