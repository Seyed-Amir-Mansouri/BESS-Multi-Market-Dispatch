# How much profit remained in the coordinated backtest?

**The largest observed difference was in aFRR.** On the same [254 delivery dates](recovery-portfolio-dates.csv) the higher-earning trial collected €137,716 from capacity and mandatory energy. The best feasible portfolio schedules found with hindsight collected €356,196 in those two lines. Their €218,479 difference accounts for **82.2% of the €265,871 net difference**. These are components of two whole schedules. Extra capacity affects wholesale trades, recovery, activation and wear. This attribution cannot establish the return from an isolated change to bids.

**Keep the frozen control.** The higher-earning trial lost €2,675 against it in the first 145 dates. Its mean profit on the weakest 26 dates across both windows was €427 versus €537. The tighter trial gave up €26,236 of total strategy profit and still missed the design criteria. See [policy results and execution stresses](recovery-portfolio.md).

## What the two ranges mean

Each row allows a different **daily day-ahead downside budget**. This limits the average loss relative to the signed two-day schedule in the worst 10% of its 32 forecast scenarios. Cash includes wear and fees. The first hindsight amount is the best independently replayed net found. The second is an optimistic upper bound. Capture divides aggregate strategy net by those two amounts, in reverse order. A tighter constraint shrinks the denominator. The percentage measures economic capture within that constraint. It does not measure forecast accuracy.

| Delivery dates, mainland Spain | DA budget | Strategy net | Hindsight range | Net gap | Captured |
|---|---:|---:|---:|---:|---:|
| 1 Nov 2025 – 21 Sep 2026, 254 dates | €500 | €1,075,384 | €1,341,256–1,417,462 | €265,871–342,077 | 75.87–80.18% |
| Same 254 dates | €100 | €1,049,148 | €1,170,904–1,237,987 | €121,756–188,839 | 84.75–89.60% |
| 1 Nov 2025 – 30 Apr 2026, 145 dates | €500 | €439,611 | €582,494–628,351 | €142,883–188,741 | 69.96–75.47% |
| Same 145 dates | €100 | €434,761 | €489,440–529,229 | €54,679–94,468 | 82.15–88.83% |
| 1 May – 21 Sep 2026, 109 dates | €500 | €635,774 | €758,762–789,110 | €122,988–153,337 | 80.57–83.79% |
| Same 109 dates | €100 | €614,387 | €681,463–708,758 | €67,077–94,372 | 86.68–90.16% |

Both windows have prior exposure. There are calendar gaps. No annualization, independent evaluation or setting change. The earlier unconstrained [benchmark](balancing-reference.md) has different permitted trades, terminal protections, price menus and risk limits. The new percentages cannot establish an improvement against that denominator.

### Market cash in the replayed portfolios

| Cash line | €500 trial | €500 hindsight | €100 trial | €100 hindsight |
|---|---:|---:|---:|---:|
| Day-ahead | €1,019,072 | €1,057,467 | €1,052,323 | €1,072,995 |
| IDA2 | €4,235 | −€2,665 | €1,495 | −€8,352 |
| IDA3 | €4,761 | €16,485 | €2,097 | €11,811 |
| aFRR capacity | €123,534 | €254,299 | €70,512 | €124,510 |
| Mandatory aFRR energy | €14,182 | €101,897 | €3,085 | €42,079 |
| Scheduled mFRR | €6,017 | €13,835 | €1,823 | €8,182 |
| Imbalance settlement | −€18,145 | −€21,365 | −€3,415 | −€1,695 |
| Wear and scheduled import fees | −€78,271 | −€78,697 | −€78,771 | −€78,626 |
| **Total net** | **€1,075,384** | **€1,341,256** | **€1,049,148** | **€1,170,904** |

Figures rounded independently. IDA fees are already charged in their own rows. IDA1, continuous intraday, redispatch and voluntary energy were excluded throughout. The €500 schedules averaged 0.57 versus 0.71 MW of assigned capacity per quarter across both directions and all intervals. Mandatory activation rose from 104.46 to 512.81 MWh, scheduled mFRR from 49.25 to 254.75 MWh and absolute recovery from 198.00 to 531.10 MWh. Timing and direction of awards therefore matter as well as total awarded MW. [Monthly bounds, reference MW-quarters and MWh](recovery-reference-results.csv) pair with [strategy volumes](recovery-portfolio-months.csv). Cash and physical columns in the reference CSV are for the feasible schedules only.

## Construction and checks

* The new sizing benchmark may see outcomes in advance when selecting DA energy, capacity sizes and IDA2 and IDA3 submissions. This foresight replaces the sizing and economic ranking heuristics only. Signed daily endpoints, efficiencies, 20 MW / 40 MWh, 32-path cash constraint, opposing depth, fixed forecast quotes, reserve protections and five-quarter closing window are as in [coordination](recovery-coordination.md). The signed position is assumed executed, even on dates with missing or late public confirmation. No new dependent orders are permitted without their required confirmation.
* For every quarter and direction, re-clear the historical capacity book at all whole-MW sizes from 0 to 20 with the policy quote. Price steps and prorated whole-MW awards enter the optimization. Mandatory energy quotes use the same recovery mark, mode and crossing rule. For IDA the strategies quote the median plus €5 for buys and minus €5 for sales. Both may be marketable but only one can be chosen. Minimum submission sizes account for marginal half fills and 0.1 MW rounding. The earlier liquidity cap and realized opposing depth each bind. At each gate, all submitted sales alone and all purchases alone must remain feasible. No reversal across a nonzero scheduled mode is allowed.
* For the **lower bound**, re-execute the resulting schedules through the actual auction and scheduled mFRR rules, retaining pending offers, confirmation times, three-quarter ramp coverage, effective mandatory activation and the distributed restoration controller. Also evaluate skipping intraday orders and retain the original causal portfolios as alternatives. Either budget can use any replay physically eligible under its own scenario limit. Recheck every selected ledger against the independent auction, pending-call, meter and settlement calculations. No unresolved cash or delivery discrepancy in 508 final ledgers. Every terminal error was below 0.000001 MWh.
* For the **upper bound**, preserve the size menus, DA risk, power, energy and independent prefix constraints. Permit favorable fractions of price-eligible activation and scheduled depth, relax pending calls and exact ramp overlap, and let one-way restoration choose its timing perfectly. With AC upward and downward totals U and D, the change E in metered exports lies between −D and U by monotonicity of the positive part. Linear ramp averaging preserves these bounds. The state adjustment before closing is −0.95(U−D) − (1/0.95−0.95)E. Charge actual discharge wear and keep the import fee on the scheduled volume. Include the solver dual bound even at a time limit. The €100 set is contained within the €500 set, so both upper estimates constrain the tighter case. A relaxed incumbent is never booked as cash.
* All 508 optimizations supplied schedules. Of these, 105 original and 127 revised solves reached the four-second limit. Remaining solves reached the 0.3% solver tolerance on the relaxation. Summed solver time was 713 s and 755 s respectively. Total per-case computation including construction and replays summed to 1,049 s and 1,088 s. Month workers ran concurrently. These are offline research costs. The production decision times are separate in the [timing notes](recovery-portfolio.md).

The bands are conditional on this market model, depth and protected bid rules. They cannot price a different product, unobserved private fills or real BSP performance. The reference does not use evaluation dates to change the decision rules.

## Reproduction

Use the [frozen design and rolling artifacts](recovery-portfolio.md), the original local inputs and licensed Gurobi. These commands start from the project root. Interrupted studies can resume from matching dated checkpoints. Use a fresh output directory for another report. Machine speed can change the best incumbents at a time limit.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_reference_study
    .\.venv\Scripts\python.exe -B -m experiments.recovery_reference_report
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_reference

For parallel execution, pass disjoint months using the --months argument, for example 2025-11 2026-09. Run the report only after all dates are present. The verified report under runs/recovery-study/reference-coord-report-v1 contains daily records, a summary and receipts. The published results CSV is the summary. References to original and revised in the CSV mean the €500 and €100 trials respectively.
