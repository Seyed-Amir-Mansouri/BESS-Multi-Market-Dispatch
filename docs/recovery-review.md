# Recovery and balancing optimization review

**Retain the frozen two-day control.** The higher-profit coordination trial gained **€43,115 (+4.18%)** across all 254 historical delivery dates but lost €2,675 during design. Its worst-decile daily net was €427 versus €537. The tighter trial also failed design. The small change to recovery timing is worth retaining for research. There is no candidate cleared for independent evaluation or operation.

[Protocol](recovery-study-protocol.json) · [Dates](recovery-portfolio-dates.csv) · [Market and risk comparison](recovery-portfolio.md) · [Monthly results](recovery-portfolio-months.csv) · [Matched hindsight](recovery-reference.md) · [Forward review](recovery-forward-review.md)

### Findings for owners

The mainland Spain replay uses a 20 MW / 40 MWh battery on 254 nonconsecutive dates from **1 November 2025 to 21 September 2026**. The first 145 dates were design data. The remaining 109 dates were chronological checks of frozen policies. Both periods had prior research exposure.

| After-cost cash | Net | Difference from control | Mean on weakest 26 dates | Decision |
|---|---:|---:|---:|---|
| Two-day control | €1,032,269 | — | €537 | Retain |
| Control plus scheduled mFRR | €1,032,900 | +€631 | €539 | No change |
| Change timing of required charge recovery | €1,034,455 | +€2,186 | €537 | Await participant evidence |
| Coordinate wholesale and reserves, €500 downside limit | €1,075,384 | +€43,115 | €427 | Reject |
| Coordinated revision, €100 downside limit | €1,049,148 | +€16,879 | €535 | Reject |

**Why the old result understated balancing potential.** The earlier €125,648 in perfect-foresight capacity cash was one income line in a mixed portfolio. The [unit and physical audit](recovery-study.md) reproduced the MW payment without a factor-of-four error. A 2 MWh guard precluded every 10 MW full call. The fixed path often emptied the battery before any opportunity to replace energy. Allowing five final quarters of recovery increased eligible 1 MW upward quarters from 1,124 to 3,423. Allowing a hypothetical reversal of operating mode after earlier adjustments added only ten more such possibilities.

**Scale of the opportunity.** [Isolated aFRR](recovery-afrr-standalone.md) could earn €310,206 gross capacity under the all-full stress and original handoffs. Optimizing instead for net including service and restoration gave €467,303 incremental under the model. Starting and ending at 20 MWh raised the gross capacity maximum to €542,989 but changed the commitments. [Isolated scheduled mFRR](recovery-mfrr-standalone.md) produced €192,287 incremental with protected prices, including a €229,722 credit for closing imbalance. This makes receipt timing, physical replacement and the actual BRP settlement terms critical to any commercial interpretation. The two isolated schedules compete for the same battery.

**Remaining gap.** The €500 trial captured 75.87–80.18% under its own risk limit. Its €265,871 gap to the best verified portfolio included €130,765 of capacity and €87,714 of mandatory activation cash. This is a strong reason to study the timing and direction of awards once verified outcomes exist. It does not justify raising bid size across all dates. The €100 trial has a higher ratio and lower cash under a smaller feasible set.

**Stopping rule.** No post-rolling tuning. The €500 trial lost 4 of 6 design months against A and the €100 trial lost 5. The [recovery-only change](recovery-reference-control.md) improved each later month, while its average on the weakest dates pooled across both windows decreased by €0.27 before rounding. It captures about half of the limited fixed-trade timing opportunity. On 2 July 2026, spreading 1.8724 MWh of corrective discharge over four intervals reduced exposure to a final −€763.26/MWh settlement and saved €1,088.25. Excluding the five highest-gain dates leaves €562.07. Concentration, assumptions about late adjustment and missing participant confirmations preclude promotion.

### Failure tests

The [operator-review calculation](../experiments/recovery_review.py) checks the asset, quarter, timestamp ordering, pending positions, release from service, correction permission, meter freshness, inventory and remaining trajectory. Under missing evidence it withholds a recommendation. A verified backup can be returned for review after planner failure only if telemetry remains valid and the delivery deadline has not passed. These checks are offline. A synchronous timeout check can reject a delayed result but cannot stop a hung process. A production controller would need an independent watchdog, qualified local fallback and authenticated acknowledgements.

[Fault injection](../experiments/recovery_safeguards.py) assumed timely synthetic evidence two seconds before each quarter, five-second maximum meter age and a 100 ms local computation allowance. These are test settings. Real authority, state and communications were not observed.

| Recovery planner | Decisions | Backups | Gain against control | Cost vs normal recovery | Peak absolute adjustment |
|---|---:|---:|---:|---:|---:|
| Working | 1,426 | 0 | €2,186.17 | €0 | 4.61 MW |
| Failed after first decision each day | 1,426 | 1,172 | €196.74 | €1,989.42 | 12.13 MW |
| Unavailable for entire close | 1,426 | 1,426 | €0 | €2,186.17 | 12.13 MW |

All 4,278 decisions reached their scheduled handoffs within 0.000001 MWh. Maximum measured local review time was 4.35 ms or less. Four separate invalid-evidence variants at each of 1,426 normal decisions returned no energy recommendation. Public DA confirmation was missing or late relative to first movement on 21 dates, including five in the later segment. The recovery-only change on those dates was zero. Treating public release as private control evidence would still be inappropriate.


### Standing commitments and timing

[Independent replay](../experiments/recovery_pending.py) reproduced all 508 normal coordinated outcomes within €0.02 per portfolio-date. At 26,784 update states on days with scheduled mFRR bids it also checked the earlier pending bids and the **future standing offers** together. Before the IDA3 receipt, both the sales-only and purchases-only cases had to fit. Power on the three quarters of each ramp, prior capacity awards, cumulative directional energy and closing reachability passed. The experiment assumes modeled award notices arrive on time. If an actual award message is missing the operator must continue to protect all outstanding energy, withhold new recommendations and reconcile the obligation.

| Failure on every study day | €500 trial net | Change from normal | €100 trial net | Change from normal |
|---|---:|---:|---:|---:|
| Retain initial scheduled mFRR offers, no updates | €1,073,457 | −€1,928 | €1,048,310 | −€838 |
| DA optimizer fails, use verified signed DA schedule | €1,037,228 | −€38,156 | €1,030,001 | −€19,147 |

In the first test dispatch messages still arrive. The retained offers delivered only 2.50 and 0 MWh of scheduled activation respectively. No canceled bids are assumed. In the second, the already available DA plan must be physically valid and downstream markets can still operate. The model cannot price a real market-wide outage or unavailable physical backup.

| Local runtime per date | €500 trial | €100 trial |
|---|---:|---:|
| Archived forecast and scenario input to all decisions and settlement, median | 0.236 s | 0.275 s |
| Same, maximum | 0.582 s | 0.737 s |
| Input read, decisions, settlement and independent checks, median | 0.532 s | 0.614 s |
| Same, maximum | 1.064 s | 1.645 s |
| Total read and checked replay, 254 dates | 138.5 s | 166.9 s |
| Add one full shared forecast and data preparation batch | 621.8 s | 650.2 s |

These last estimates add 483.3 seconds of measured historical input preparation once to each separate run. Preparation checks archived forecasts, reconstructs scenarios and books and loads market outcomes for the simulation. The batch timings were measured in different runs. Neither fitting all models from scratch nor private feed, order, dispatch and acknowledgement latency is established. The prospective test requires timestamped end-to-end decisions. All software in this study is research and operator review only.

### Reproduce the final checks

Use the original local inputs and Gurobi environment. Follow [cohort checks](recovery-study.md), [fixed-trade recovery](recovery-dispatch-design.md), [design](recovery-coordination.md), [rolling replay](recovery-portfolio.md), [coordinated pricing and bounds](recovery-reference.md) and [control timing bounds](recovery-reference-control.md) first. Use fresh output folders. The default local runs/recovery-study tree preserves receipts and excludes private records from Git.

    .\.venv\Scripts\python.exe -B -m experiments.recovery_pending
    .\.venv\Scripts\python.exe -B -m experiments.recovery_safeguards
    .\.venv\Scripts\python.exe -B -m experiments.recovery_forward
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_single_call tests.test_balancing_reference tests.test_balancing_control_trace tests.test_mfrr_scheduled_replay tests.test_recovery_afrr_standalone tests.test_recovery_mfrr_standalone tests.test_recovery_dispatch tests.test_recovery_coord tests.test_recovery_results tests.test_recovery_reference tests.test_recovery_reference_control tests.test_recovery_review tests.test_recovery_forward

The 92 focused tests passed. The prospective register has zero complete dates. Preserve the current controls until the [forward procedure](recovery-forward-review.md), external evidence and owner review support a decision.
