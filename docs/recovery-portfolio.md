# Coordinated Spanish battery backtest on the frozen two-day account

**Keep the control.** The first coordination trial increased aggregate net profit by €43,115.30 (+4.18%). It lost money relative to the control in the design window and reduced average profit on the worst 26 dates by €110.18. Neither coordinated version qualified for selection. The smaller change in recovery timing improved five of five later months, but participant timing and execution evidence remain incomplete.

The [protocol](recovery-study-protocol.json) and [chronological lock](recovery-rolling-lock.json) separate a 145-date design window from 109 later checks. Both sets have prior research exposure. None of the earlier holdouts or the prospective window from **1 December 2027 through 29 February 2028** has been used here. Portfolio gains compare simulated after-cost cash across **254 nonconsecutive dates from 1 November 2025 through 21 September 2026**. No annualization.

[Exact included dates](recovery-portfolio-dates.csv) · [Totals by period, policy and execution](recovery-portfolio-results.csv) · [Monthly cash and physical volumes](recovery-portfolio-months.csv)

## How much did coordination earn?

A is the frozen two-day dispatch across DA, IDA2, IDA3, aFRR capacity, its mandatory activation and imbalance settlement. C adds the prior scheduled mFRR service. Recovery changes the timing of A's required charge correction only. The coordinated versions plan those wholesale and balancing services together with scheduled mFRR. IDA1, continuous intraday, redispatch and voluntary energy are off. Each row uses the same dates, 20 MW / 40 MWh asset, 95% efficiencies, initial and required final stored energy by date, €5/MWh discharge wear, €0.10/MWh IDA costs and €0.0407/MWh scheduled import fees.

| Policy | Total net | Change from A | Change from C | Months ahead of A | Worst day | Mean of worst 26 |
|---|---:|---:|---:|---:|---:|---:|
| A | €1,032,269.14 | — | −€631 | — | −€1,243 | €537 |
| C | €1,032,899.94 | +€631 (+0.06%) | — | 7/11 | −€1,243 | €539 |
| Recovery | €1,034,455.31 | +€2,186 (+0.21%) | +€1,555 | 10/11 | −€1,242 | €537 |
| Coordinated, original | €1,075,384.44 | +€43,115 (+4.18%) | +€42,485 | 7/11 | −€1,655 | €427 |
| Coordinated, revised | €1,049,148.10 | +€16,879 (+1.64%) | +€16,248 | 5/11 | −€1,620 | €535 |

**A high aggregate gain does not reopen selection.** The [first trials](recovery-coordination.md) failed the design-period profit, consistency and downside requirements. The later dates were evaluated after the policies and exclusions were frozen. They measure persistence and help diagnose market conditions. Using them to reverse the design decision would reuse evidence for selection.

| Net change from A | Design, 1 Nov 2025–30 Apr 2026 | Later, 1 May–21 Sep 2026 | Later months positive | Later gain excluding best month | Later mean of worst 11 |
|---|---:|---:|---:|---:|---:|
| A | — | — | — | — | €2,044.71 |
| C | +€231 | +€400 | 4/5 | −€10 | €2,025.67 |
| Recovery | +€346 | +€1,840 | 5/5 | +€726 | €2,068.66 |
| Coordinated, original | −€2,675 | +€45,790 | 5/5 | +€32,195 | €2,106.61 |
| Coordinated, revised | −€7,524 | +€24,403 | 4/5 | +€15,745 | €2,290.74 |

In the later window the original coordination trial still had 37 losing days against A and its worst daily net was −€1,559 versus A's −€786. On the full period the worst day for all versions was 8 January 2026. Recovery's worst-decile change is small and sensitive to the period. Its full-sample mean falls from €536.93 to €536.65, even though its separate design and later means both improve. Each comparison reorders its own lowest ceil(10% of days).

## Where the money moved

| Cash, all 254 dates | A | Original coordination | Revised coordination |
|---|---:|---:|---:|
| Day-ahead | €1,042,786 | €1,019,072 | €1,052,323 |
| IDA2 | €336 | €4,235 | €1,495 |
| IDA3 | €215 | €4,761 | €2,097 |
| aFRR capacity | €64,881 | €123,534 | €70,512 |
| Mandatory aFRR energy | −€1,109 | €14,183 | €3,085 |
| Scheduled mFRR energy | €0 | €6,017 | €1,823 |
| Imbalance settlement | €2,827 | −€18,145 | −€3,415 |
| Wear and scheduled import fees | −€77,667 | −€78,271 | −€78,771 |
| **Net** | **€1,032,269** | **€1,075,384** | **€1,049,148** |

The original trial increased aFRR capacity and energy cash by about €73,945. It sacrificed €23,715 of DA cash and incurred €20,972 more in net imbalance costs. The €6,017 of scheduled mFRR cash also needs its charging and wear costs. Holding the same plan and suppressing scheduled mFRR execution gives €1,073,435 net. That makes its marginal contribution about **€1,949** under this allocation, including restoration. The lost opportunity to bid other services in its place is outside this removal test.

| Absolute volume | A | Original coordination | Revised coordination |
|---|---:|---:|---:|
| DA MWh | 32,347.03 | 32,625.53 | 32,852.92 |
| IDA2 / IDA3 MWh | 8.48 / 7.15 | 26.72 / 29.62 | 13.42 / 13.70 |
| Mean reserved MW across all 24,384 quarters | 0.47 | 0.57 | 0.52 |
| Activated aFRR MWh | 91.56 | 104.46 | 83.03 |
| Scheduled mFRR MWh | 0 | 49.25 | 13.75 |
| Closing adjustment MWh | 79.59 | 198.00 | 102.52 |

### Why were the later months different?

On 99 later dates the operator required an empty battery at the close. A's fixed inventory guard prohibited upward reserve on all 99. The first coordinated version held **20.81 MWh on average** in the DA schedule at the start of the final 75 minutes on those dates, compared with A's 3.74 MWh. An earlier upward call could be offset by discharging less later. A full directional call still had to fit every earlier charge limit and leave the handoff reachable at rated power. The modeled schedule correction was settled at the applicable signed imbalance rate.

These 99 dates accounted for **€75,735 of upward capacity cash** and **€44,859 of net gain**. Across all 109 later dates, upward capacity rose from €5,918 to €84,460, while downward capacity fell from €24,904 to €4,334. During design the same trial raised upward capacity by €9,743 and lost €9,062 downward. This shows why the revenue mix changed with charge requirements and price conditions. It cannot isolate a single causal driver or establish future profitability.

### Sensitivity and uncertainty

* The original trial's gain remains €42,494 after €10/MWh on net additional absolute activation turnover. Charging only positive daily increases, without credit for lower turnover, leaves €41,886. The gain is €42,527 if IDA and scheduled mFRR depth are halved and €42,359 with delayed receipts. These are separate sensitivities against ordinary A. Capacity auction depth, call profiles and settlement rules remain assumptions.
* A paired seven-observation circular block bootstrap, as [specified here](recovery-dispatch-design.md), gives an aggregate 95% resampled gain range of €15,782 to €72,748 for the original version. The revised range includes a loss, −€1,260 to +€36,440. Recovery's range is +€511 to +€4,841. These sample diagnostics exclude changes to the execution model, model selection bias and future regime changes.
* The recovery-only change adjusts A's existing commitments. The exact one-way correction oracle on those fixed trades earned €1,036,542.68, leaving €2,087.37 over recovery. This is a timing comparison. The earlier total-portfolio hindsight cannot be used to calculate capture for the new joint decisions. The new rules change the set of feasible actions and require separate matched reference solves.

## What was verified

Each coordinated version was evaluated on all 254 dates with four execution scenarios. Independent checks of all **2,032 schedules** reconstructed the price ladders and cash, one-sided IDA fills, power and stored-energy limits, ramp shoulders, outstanding awards, activated energy, PTR adjustments, closing meter and net. No modeled obligation was missed and the maximum terminal error was below 0.000001 MWh. All DA models reached solver tolerance. The separate recovery-only controller recorded zero failed correction decisions. The [backstop tests](../tests/test_recovery_dispatch.py) exercise invalid, late and failed decisions. The original verified schedule remains the fallback for a failed new decision.

The original coordinated decision and replay time had a 0.236 s median and 0.582 s maximum per date. Revised values were 0.275 s and 0.737 s. Both use prepared features and forecasts. Building dated inputs for both windows took 483 seconds in total including checks, forecast reconstruction and reading archived books. Full two-day model fitting, feed latency, BSP acknowledgements, telemetry and network order handling were not timed as live transactions. These timings cannot establish a live end-to-end deadline.

The public DA report was missing on two dates and late on another 19 relative to the first modeled movement. Five of these 21 were in the later segment. The control and comparison share the full DA execution assumption. Missing later confirmation prevents dependent new orders. For the original coordinated version the 104 later dates with timely public evidence gained €46,986. The other five lost €1,196. These records cannot prove private receipt, exact energy activation, prequalification, network availability, cancellation rights, BRP costs, or permission to rely on systematic physical adjustments. No live-use approval follows. The public-curve, meter, deadline and execution conventions are detailed in the [aFRR](recovery-afrr-standalone.md), [scheduled mFRR](recovery-mfrr-standalone.md) and [coordination](recovery-coordination.md) notes.

## Reproduce

After [design recovery](recovery-dispatch-design.md) and [both coordinated design runs](recovery-coordination.md), run from the project root using the original local inputs. Use new output paths for exports. The lock checks normalized source hashes. The rolling reader revalidates the 109 exact dates, the two coordinated versions and the four scenarios per version.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_coord_inputs --segment rolling
    .\.venv\Scripts\python.exe -B -m experiments.recovery_rolling
    .\.venv\Scripts\python.exe -B -m experiments.recovery_results
    .\.venv\Scripts\python.exe -B -m experiments.recovery_export --output runs/recovery-study/tables
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_results tests.test_recovery_coord tests.test_recovery_dispatch

Use the --verify-only switch on experiments.recovery_rolling to recheck saved schedules. The local results-v2 folder includes every date, cash, exposure, timing status, restoration reference and the DA publication audit. Exported CSVs omit raw feeds and timestamps of participant activity. MW-quarters sum awarded MW across intervals. Divide by the number of intervals for mean MW. Activated MWh and signed cash are separate fields.
