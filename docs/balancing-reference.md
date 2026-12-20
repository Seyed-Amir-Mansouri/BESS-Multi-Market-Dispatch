# Spanish balancing and redispatch backtest against matched hindsight

**Keep the current two-day strategy.** On 254 matched days from 1 November 2025 through 21 September 2026 the best public-data variation earned **€2,330.27 more (+0.226%)**. It gave aFRR capacity more weight before day-ahead and added scheduled mFRR. It improved six months, lost five and earned €220.70 less over the last 109 dates. Mean net on the worst 26 days slipped from €536.93 to €527.32. The strongest private-confirmation scenario gained €3,595.44. Its timing assumption is unverified and September alone contributed €3,216.72. No improvement meets the evidence standard for a change in defaults.

## Portfolio comparison

A trades day-ahead (DA), intraday auctions 2 and 3, aFRR capacity and mandatory aFRR energy. Residual imbalance is settled. C adds scheduled mFRR. D adds Phase 2 redispatch. E adds both. F uses E’s markets and increases the pre-DA weight on aFRR capacity. The two reserve-weighting rows isolate that change without redispatch. “Public” uses our historical confirmation proxy. “Private” assumes the participant already knows its executed DA position at first publication of the initial wholesale schedule.

**B, voluntary aFRR energy, is unpriced.** Across 2,212 comparable provider bids the simple competitive-fill estimate was €20,818.96 against €10,496.26 observed gross settlement. The shorter merit model missed 78 actual activations and assigned 87 that did not occur. The provider study explains why neither can support a battery revenue claim. E and F include only the observable additions. Unpriced income is unknown.

The first hindsight number is the best verified profit found in the perfect-information model. The second is an upper bound. Capture is strategy net divided by those endpoints, shown lowest first. The wider ranges for scheduled mFRR reflect the separate bound on the new decisions. A lower percentage in a wider market set need not mean lower earnings. No point estimate of the true optimum is implied.

| Case | Strategy net | Change from A | Portfolio hindsight | Euro gap | Captured |
|---|---:|---:|---:|---:|---:|
| A | €1,032,269.14 | €0.00 (0.000%) | €1,616,723.69–€1,631,186.58 | €584,454.55–€598,917.44 | 63.28–63.85% |
| C | €1,032,899.94 | €630.80 (+0.061%) | €1,620,015.90–€1,797,534.08 | €587,115.96–€764,634.14 | 57.46–63.76% |
| D public | €1,031,600.06 | −€669.08 (−0.065%) | €1,620,194.91–€1,638,300.22 | €588,594.85–€606,700.16 | 62.97–63.67% |
| E public | €1,032,281.13 | €11.99 (+0.001%) | €1,623,497.31–€1,804,709.89 | €591,216.18–€772,428.75 | 57.20–63.58% |
| F public | €1,033,414.80 | €1,145.66 (+0.111%) | €1,623,497.31–€1,804,709.89 | €590,082.51–€771,295.09 | 57.26–63.65% |
| Reserve weighting | €1,033,735.82 | €1,466.68 (+0.142%) | €1,616,723.69–€1,631,186.58 | €582,987.87–€597,450.76 | 63.37–63.94% |
| Reserve weighting + mFRR | €1,034,599.41 | €2,330.27 (+0.226%) | €1,620,015.90–€1,797,534.08 | €585,416.49–€762,934.67 | 57.56–63.86% |
| D private | €1,035,041.68 | €2,772.54 (+0.269%) | €1,640,752.49–€1,674,244.50 | €605,710.81–€639,202.82 | 61.82–63.08% |
| E private | €1,035,864.58 | €3,595.44 (+0.348%) | €1,644,316.72–€1,840,657.50 | €608,452.14–€804,792.92 | 56.28–63.00% |
| F private | €1,034,211.97 | €1,942.83 (+0.188%) | €1,644,316.72–€1,840,657.50 | €610,104.75–€806,445.53 | 56.19–62.90% |

Additional feasible schedules and bounds tightened A’s earlier range of €1,616,528.71–€1,631,280.36. The strategy, dates and cash are unchanged. The case report provides the strategy market cash, monthly changes, the worst day, mean worst decile, execution sensitivities, decision-specific hindsight and component runtimes. Full ledgers include all ten rows on every date.

### What explains the gap?

A’s verified €584,454.55 gap comprises **€464,319.76 (79.44%)** of net DA and intraday cash differences, **€91,643.73 (15.68%)** in combined aFRR capacity and energy, €27,371.95 in imbalance and €1,119.11 in costs. The capacity component alone differs by €60,766.75. These are simultaneous accounting differences. They cannot establish how much a single improved forecast would earn. The hindsight portfolio gives up DA revenue to earn much more on later auctions.

**Independent-fill stress.** Take the better of the two newly solved A branches each day, before using any better archived incumbent. At each intraday auction, replay all its filled purchases without its sales and vice versa, holding the prior position fixed. On **239 of 254 dates** at least one such path breached power, charge or recovery reachability even before additional reserve stresses. IDA2 failed on 212 dates, IDA3 on 228, both on 201. The actual control passed these necessary tests and its 2 MWh planning check on all 254 dates. A pass cannot certify all unfilled order exposure. This diagnostic uses known fills in the fresh solves. The archived reference has no corresponding saved quarter trades and supplied the better solution on 247 dates. The stress explains why the full information advantage is difficult to monetize. It does not estimate a probability of non-delivery.

### Cash of the feasible reference schedules

Signed cash in euros, with the control strategy in the first column. Hindsight values are whole-portfolio solutions at the lower endpoints. Negative redispatch cash includes purchases to reduce earlier sales. IDA1 and continuous intraday are disabled for all cases. Imbalance reflects settlement and charge recovery.

| Market or cost | A | A hindsight | C hindsight | D public hindsight | E and F public hindsight | E and F private hindsight |
|---|---:|---:|---:|---:|---:|---:|
| DA | €1,042,786.39 | €508,832.62 | €509,720.23 | €509,982.47 | €510,929.94 | €513,845.25 |
| IDA1 | €0.00 | €0.00 | €0.00 | €0.00 | €0.00 | €0.00 |
| IDA2 | €336.34 | €643,536.66 | €640,857.94 | €645,082.68 | €642,335.89 | €651,724.33 |
| IDA3 | €215.21 | €355,288.42 | €356,818.37 | €353,954.38 | €355,493.05 | €354,537.60 |
| Continuous | €0.00 | €0.00 | €0.00 | €0.00 | €0.00 | €0.00 |
| aFRR capacity | €64,880.77 | €125,647.52 | €125,435.99 | €131,030.71 | €130,821.49 | €143,466.79 |
| aFRR energy | −€1,109.07 | €29,767.91 | €29,830.88 | €31,772.72 | €31,836.07 | €46,854.31 |
| Imbalance | €2,826.83 | €30,198.78 | €26,855.77 | €28,890.28 | €25,838.03 | €24,195.26 |
| Battery costs | −€77,667.33 | −€76,548.22 | −€76,702.60 | −€76,472.19 | −€76,635.01 | −€76,569.73 |
| Phase 2 | €0.00 | €0.00 | €0.00 | −€4,046.14 | −€4,046.14 | −€21,109.41 |
| scheduled mFRR | €0.00 | €0.00 | €7,199.33 | €0.00 | €6,923.99 | €7,372.33 |
| Net | €1,032,269.14 | €1,616,723.69 | €1,620,015.90 | €1,620,194.91 | €1,623,497.31 | €1,644,316.72 |

## From price potential to deliverable value

* **Scheduled mFRR.** Under favorable operation, allowing all local priced volume up to the pilot tranche and the earliest possible entry gave a relaxed ceiling of €230,413.17. Restricting quantity to the remaining traceable volume at the marginal price reduced this to €169,107.81. Delaying credit for the previous call reduced it further to €167,384.85. These are sums of the more favorable eligible recovery branches before coupling to earlier decisions. They ignore battery headroom already consumed elsewhere. On the actual A positions, choosing bid prices with advance knowledge added only **€6,423.38**. The protected causal rule earned **€630.80**, or 9.82% of that narrower opportunity.
* **Phase 2.** On the original DA program, picking prices after seeing the narrowly verified book produced €12,047.73 of spread relative to DA with the public clock, or €89,610.93 under assumed private access. A fixed €15/MWh spread produced €4,121.46 and €30,912.85 respectively. These quarter-by-quarter price screens omit cumulative charge risk, recovery and displaced reserve. Once those effects were included, D changed net by **−€669.08** and **+€2,772.54** respectively.
* **Combined.** E public earned **€618.81 less than C**. E private earned €822.90 more than D private. The public E gain of €11.99 became a loss of €383.76 with an extra €10 per incremental MWh. On the same stress the higher-weight mFRR alternative retained €2,037.77. A positive aggregate sensitivity is insufficient to establish stability.

### Verification and runtime

The reference run evaluated 918 daily branches. It retained 899 delivery traces. The solver returned 16 bounds without an incumbent and three capacity branches with no award, for which the ordinary branch was used. Of the retained traces, 363 lacked timely initial mFRR access, 497 used only the period after IDA3, 27 admitted the full pricing calculation and 12 rejected a proposed mFRR addition that exhausted stored energy. Rejected additions contribute no mFRR cash. Each retained delivery was checked against the trade ledger, signed cash and charge handoff. No main causal strategy missed a modeled obligation.

The four parallel month groups finished in 898.7 seconds for the slowest group. Summed daily computation across groups was 3,040.8 seconds, including reference preparation within each day. These retrospective timings are separate from strategy processing. The latter used 972.8 component seconds for A and 609.6 for higher-weight mFRR. They reuse previously timed components and omit live feed and communication time. They do not measure production latency.

## Ranked recommendation for Goal 2

1. **Value flexibility before day-ahead, then protect later auction bids against unequal fills.** Estimate the net value of keeping another MW and another MWh available in each direction, conditional on stored energy, time left, auction spreads, expected capacity awards, activation and the cost of restoring charge. Compare a simple calendar rule, the current weight, the higher weight and a learned continuation value. Use forecasts available at each gate and optimize total after-cost cash. Keep full-call and independent-fill protections. This tests where a change is actionable before training a more complex forecaster. In an earlier diagnostic on 30 selected capacity shortfalls, changing day-ahead unlocked 80.3% of the additional capacity cash possible without reducing each day's modeled net. Those selected dates do not represent the average year.
2. **Improve scheduled mFRR pricing and delivery only where inventory is already available.** Compare a causal price and depth classifier to the simple protected bids. Target adverse execution and recovery costs. Keep this optional until the assumed bid and telemetry path can be confirmed. The fixed-position price oracle shows the size of the immediate opportunity.
3. **Verify Phase 2 message arrival before developing more sophisticated prices.** Measure participant DA confirmation, first PDBF, revised PDVP, site restrictions and eligibility on a common clock. Reassess buybacks only with those receipts. Treat the assumed-private result as a sensitivity. Do not book location-specific Phase 1 cash.
4. **Defer voluntary aFRR income.** Obtain provider-level bid, activation, acknowledgement, baseline and settlement records before building a battery-specific execution model. The observed false positives and missed calls make an additional revenue estimate unreliable.

### Proposed acceptance and stopping criteria

These are proposed research thresholds for owner review. No settings have been promoted and no next goal has been started.

* Register the exact baseline, available feed timestamps, cohorts, fallback, fees and decision deadlines before tuning. Reserve a new, unused chronological evaluation period outside all existing study reservations. Do not consume the March–May 2027 evaluation period or reopen other holdouts.
* Start with one simple forecast of the value of unused flexibility and one joint scheduling alternative. On rolling validation, require positive net improvement after operating costs and the additional fee stress, a gain without the best month, gains in a majority of months and no deterioration in average worst-decile net profit. Require no missed obligations or out-of-bounds charge, no future inputs and timely safe fallback at every gate. Report the worst day and incremental loss separately.
* Advance at most one locked candidate. For independent evaluation, target at least three full calendar months and 60 eligible days with different price and activation conditions. Check the same criteria, report paired uncertainty and measure end-to-end tail latency against each decision deadline. Treat inconclusive results as inconclusive. If neither initial approach passes validation, stop and identify the binding constraint. Seek owner approval before any change in defaults.

The release remains a backtest and operator-review tool. Commercial use still needs verified data permissions and live receipt history, site and provider qualification, participant order and fill evidence, operator telemetry, delivery and settlement reconciliation, and independent end-to-end operational validation. No backtest here establishes live access or expected investment returns.

## What hindsight means

1. **Theoretical opportunity** measures how much price or volume could matter without committing the same limited battery to every trade. A spread on its own does not pay for replacement energy, lost capacity or delivery.
2. **Portfolio hindsight** can change the entire day with advance knowledge of prices, awards and activation. It respects modeled clearing, the battery, daily handoffs and realized delivery. The lower endpoint is an attainable solution **inside this perfect-information model**. The upper endpoint allows additional flexibility for bounding. The endpoints do not describe the uncertainty of future profit.
3. **Conditional hindsight** keeps the specified earlier policy positions or chooses among the tested policies and then optimizes the later decision. The case study uses it to isolate the smaller decision opportunities. Its incremental capture and portfolio capture have different denominators.
4. **Strategy net** uses only the information modeled as available by each gate. The additional bid rules use simple reference prices and recovery allowances. Actual realized outcomes are used only for clearing, physical delivery and scoring. Rule development and selection used these dates, including inspection of September losses. These are development results.

### Exact cohort

Madrid delivery dates from **1 November 2025 through 21 September 2026**, inclusive. The 325-day operator archive intersects the verified control on 281 dates. Requiring resolved scheduled mFRR pricing and bid evidence leaves 262 dates. Requiring checked Phase 2 prices as well leaves **254 dates, 24,384 quarters**. No imputed days or scaling to a year. See archive coverage, [mFRR evidence](mfrr-scheduled-evidence.md) and Phase 2 evidence. All days in that range are included except the following.

| Month | Included | Days excluded |
|---|---:|---|
| Nov 2025 | 26 | 11, 15, 16, 21 |
| Dec 2025 | 23 | 4, 10, 15, 17, 19, 22, 23, 31 |
| Jan 2026 | 21 | 4, 6, 9, 10, 17, 18, 19, 21, 27, 29 |
| Feb 2026 | 21 | 5, 9, 10, 23, 25, 26, 28 |
| Mar 2026 | 24 | 2, 3, 4, 5, 19, 29, 30 |
| Apr 2026 | 30 | None |
| May 2026 | 26 | 4, 15, 17, 25, 30 |
| Jun 2026 | 27 | 21, 22, 30 |
| Jul 2026 | 26 | 11, 19, 25, 26, 27 |
| Aug 2026 | 17 | 1, 2, 8, 15, 16, 22, 23, 25, 26, 27, 28, 29, 30, 31 |
| Sep 2026 through 21 Sep | 13 | 6, 9, 12, 13, 16, 18, 19, 20 |

### What the solver can change

* Match the 20 MW / 40 MWh battery, 95% efficiency each way, €5 per discharged MWh, €0.10 per intraday auction MWh, €0.0407 per MWh of final scheduled imports and each date’s original opening and closing energy. Keep 2 MWh planning protection. Use import-first activation. The two activation orders agreed on the main strategy traces. No new overnight optimization.
* Free the day-ahead plan, retain the original IDA2 and IDA3 bid limits, modeled partial fills and trading clocks, and rebuild the aFRR capacity price and whole-MW choices from the earlier books. Keep mandatory offers, fixed power modes, repeated activation and one full-call protection. Use the actual profile and directional settlement rates for modeled calls. Solve a separate branch without awards. Closing recovery uses eight quarters without capacity and five with it. As in the original benchmark, the ordinary branch can select the timing of same-direction repair. The reserve branch follows the physical recovery rule.
* For Phase 2, model the schedule before and after the assignment. The initial DA plan must itself be feasible and end at target. Reprice the first reduction block anywhere in the study band in one-cent steps. Enumerate only prices where strict displacement changes and keep fractional final fills at their required offer size. The full remaining committed quantity is offered defensively. A historical price able to clear a defensive residual would invalidate this shortcut. There were none under the strict execution rule on these dates.
* The first block has a maximum of 5 MW at 0.1 MW increments until the last eight quarters. In each direction its total stored-energy exposure is at most 2 MWh. Verify all-purchase-reduction and all-sale-buyback extremes and both recovery windows. Correct the DA valuation of the revised program exactly once and settle redispatch at the bid price. Re-optimize later commitments. An untimely first confirmation excludes redispatch. Where a submitted program’s revision was late, remove capacity access even for a defensive bid. A first submission was possible on 43 public-proxy dates or 254 assumed-private dates. The later report was late on one and three of these respectively.
* For scheduled mFRR, take each new verified earlier portfolio and run the [price-selection calculation](mfrr-scheduled-replay.md). Recompute actual auction receipt eligibility, mandatory aFRR commitments, pending volume, power, charge, ramp delivery, the tracking adjustment, incremental wear and distributed recovery. If known IDA3 outcomes exceed the provisional position envelope, take no earlier mFRR fills and recheck after confirmation. Reject the entire addition if the chosen calls cannot be delivered. A bid priced out of the market preserves the earlier solution.
* Retain the best realizable modeled portfolio among the fresh solves, compatible prior incumbents and the matched strategies. Use the tighter of valid bounds where the earlier problem is unchanged. The aFRR planning weight changes a forecast decision, so E and F have the same hindsight action set. Private confirmation only changes the Phase 2 assumption. Voluntary aFRR energy is excluded throughout. No IDA1, continuous intraday or Phase 1 revenue is introduced.

### How the mFRR upper bound works

Every modeled earlier portfolio has to stand on its own before adding mFRR. For each eligible branch, add a separate upper bound on incremental mFRR profit to the solver’s earlier-market upper bound. Maximize over branches. This deliberately relaxes competition between the earlier markets and mFRR. The result can overstate the true maximum. The lower endpoint adds only a physically replayed delivery.

For cumulative upward and downward awards U and D in MW-quarters, the risk cap requires U ≤ 4 × 0.95 × 2 + 0.95² × D and the reverse. The current action cannot use credit from an opposite award still awaiting confirmation. A finite dynamic program tracks both counters and the last step. It respects the 5 MW tranche, historical local volume, residual depth, protected first and last ramps and two-quarter confirmation rule. For an upper bound it permits smaller arbitrary whole-MW bids and ignores position-specific headroom. It allows entry whenever a timely DA position without IDA2 could suffice. Every candidate schedule is separately checked using its actual IDA2 issue time.

An incremental ramp integrates to 0.25 MWh per MW. Its effect on total exports lies between zero and the signed change in injection, even when ramps overlap. Closing recovery is monotone and absorbs the stored-energy change at a marginal value bounded by the extremes of price / 0.95 and (price − 5) × 0.95 across both imbalance directions and the applicable closing quarters. For each endpoint take the more favorable of reducing imports and increasing exports per positive MW, with the symmetric calculation for negative MW. Maximize across the two slopes. This bounds wear and recovery together without selling ramp energy a second time.

### Reproduce

Use the local archives and receipts described in the linked studies, the earlier-cutoff capacity study, the frozen forecasts and the matched case report. The portfolio solver requires a compatible Gurobi installation. Licensed inputs and raw market archives are not included. The runners reject network access and operate on the development cohort.

    .\.venv\Scripts\python.exe -B -m experiments.balancing_reference_run
    .\.venv\Scripts\python.exe -B -m experiments.balancing_opportunity_bounds
    .\.venv\Scripts\python.exe -B -m experiments.balancing_reference_report
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_balancing_reference tests.test_phase2_policy tests.test_mfrr_scheduled_replay

Under runs/balancing-opportunity, portfolio-reference-v1 saves a receipt and compressed quarter traces for each date. It supports disjoint month batches via --months YYYY-MM and validates saved outputs before resuming. Portfolio-ceilings-v1 stores the position-independent ceilings. Portfolio-report-v1 contains daily and monthly cash, strategy and reference summaries, branch status, theoretical opportunity and receipts. Use a fresh report directory for a new aggregation. The timed solver uses 2.5 seconds per branch and one thread. Timing, incumbents and bounds can vary across reruns. Reported net and capture use ratios of sums, with no division by a nonpositive denominator.
