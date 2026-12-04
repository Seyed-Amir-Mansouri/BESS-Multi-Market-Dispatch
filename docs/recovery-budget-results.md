# Recovery budget study

The policy profits come from verified forecast-driven replays. The conditional hindsight results use realized prices and fills to value the same budget choices.

The two-day DA schedule, overnight charge targets, forecasts, quote prices, liquidity caps, fees and risk weight were held fixed. IDA1 retains its 2 MWh protection. The 4 and 6 MWh variants expand the recovery budget for later unreserved trading; awarded reserve retains its original protection and activation checks. Closing charge is restored every day.

## Full-year DA + IDA1–3

Delivery dates: 1 November 2025–31 October 2026; 365 days.

| Late recovery budget | Net profit | Gain vs current | Gain % | Worst day | Worst-decile daily average | Better / worse months |
|---|---:|---:|---:|---:|---:|---:|
| 2 MWh | €1,517,936.57 | €0.00 | +0.0000% | €-7,238.38 | €-550.47 | 0 / 0 |
| 4 MWh | €1,519,704.91 | €1,768.34 | +0.1165% | €-7,170.10 | €-544.72 | 7 / 2 |
| 6 MWh | €1,521,018.31 | €3,081.74 | +0.2030% | €-7,185.11 | €-540.93 | 5 / 4 |

## Comparison with the earlier one-day and two-day models

| Model | Annual DA + IDA1–3 net profit | Difference vs previous two-day model |
|---|---:|---:|
| Previous one-day model | €1,500,903.23 | €-17,033.33 |
| Previous two-day model, 2 MWh budget | €1,517,936.57 | — |
| Two-day candidate, 4 MWh late budget | €1,519,704.91 | €1,768.34 |
| Two-day candidate, 6 MWh late budget | €1,521,018.31 | €3,081.74 |

## Hindsight with the same late recovery budget

Each budget has a separate conditional reference with the archived two-day DA schedule and daily opening and closing charge fixed. The reference keeps IDA1 at 2 MWh, uses the verified liquidity and quote rules, and applies the wider budget at later stages. On aFRR-eligible dates the solver considers both the unreserved path and the awarded-reserve path with its full-call and repeated-call protections. Each combined-market run uses its stated within-quarter activation order. Benchmarks include the same cost and physical recovery model as the historical comparison.

The reference can choose trades and reserve decisions with knowledge of realized fills and prices. The verified replay cash and physically checked solver schedules establish a feasible floor. The solver certifies the upper bound. These conditional results isolate late trading opportunities after DA has cleared. The [linked whole-portfolio reference](pilot-performance.md) also lets hindsight change the day-ahead dispatch and intermediate charge targets.

On the annual auction calendar, the 2 MWh control captured 78.66–81.31% of its conditional reference, with a €348,969–€411,907 gap. At 4 MWh, capture was 78.20–80.07% with a €378,351–€423,642 gap. At 6 MWh, capture was 77.83–79.15% with a €400,714–€433,166 gap.

Across the two summer activation orders, combined-market capture ranged from 82.13–87.86% at 2 MWh, 81.85–84.97% at 4 MWh and 81.37–84.06% at 6 MWh. The cash gains were positive and the reference expanded as the limit grew. The capture ranges overlap in both windows. The [comparison data](recovery-budget-reference.csv) report each activation order, downside, monthly consistency and solve time.

## Annual cash changes by market

These are changes in cash attribution within the complete strategy, not independent market performance percentages.

| Market or cost | Current cash | Change with 4 MWh | Change with 6 MWh |
|---|---:|---:|---:|
| DA | €1,625,175.18 | €0.00 | €0.00 |
| IDA1 | €5,330.66 | €0.00 | €0.00 |
| IDA2 | €4,605.07 | €7,684.02 | €14,813.56 |
| IDA3 | €1,853.15 | €595.68 | €2,576.55 |
| Imbalance | €-8,495.87 | €-6,312.05 | €-13,933.04 |
| Battery costs | €-110,531.63 | €-199.31 | €-375.32 |

## Combined-market validation

Delivery dates: 1 July–31 August 2026; 62 days. DA, IDA1–3, continuous and aFRR participate on the same verified dates as the control. Continuous is available on 62 dates and aFRR on 24. Both within-quarter activation orders are reported separately.

| Budget | Export-first activation | Net profit | Gain vs current | Gain % | Worst-decile daily average | Better / worse days |
|---|---|---:|---:|---:|---:|---:|
| 2 MWh | False | €361,864.76 | €0.00 | +0.0000% | €368.68 | 0 / 0 |
| 4 MWh | False | €361,967.83 | €103.07 | +0.0285% | €368.68 | 2 / 0 |
| 6 MWh | False | €362,015.53 | €150.77 | +0.0417% | €368.68 | 2 / 0 |
| 2 MWh | True | €361,864.76 | €0.00 | +0.0000% | €368.68 | 0 / 0 |
| 4 MWh | True | €361,967.83 | €103.07 | +0.0285% | €368.68 | 2 / 0 |
| 6 MWh | True | €362,015.53 | €150.77 | +0.0417% | €368.68 | 2 / 0 |

The strongest annual candidate changed combined-market profit on 2 of 62 dates. Its net change on aFRR-eligible dates was €0.00.

Dates with a material net change: 2026-08-28: €18.09; 2026-08-29: €132.68.

## Recovery and turnover

| Annual auction variant | Corrective energy | Discharged energy | Auction turnover | Replay and audit seconds |
|---|---:|---:|---:|---:|
| 2 MWh | 68.49 MWh | 21,909.28 MWh | 120.52 MWh | 353.0 |
| 4 MWh | 114.28 MWh | 21,949.15 MWh | 196.55 MWh | 463.7 |
| 6 MWh | 163.74 MWh | 21,984.43 MWh | 263.85 MWh | 459.9 |

The combined-market energy-path corrective MWh and turnover exclude activation-induced recovery. Their field names and metric scope distinguish these from the separately verified reserve-inclusive net profit. Candidate timing includes the extra constrained IDA1 solve used to keep its original policy fixed. Timing is measured under concurrent historical replay and is not a production latency estimate.

## Decision

The strongest annual candidate was 6 MWh, with a paired change of €3,081.74 (+0.2030%). Its combined-market changes were €150.77 to €150.77 across the two activation orders.

The paired gains come from historical development dates. Keep the 2 MWh default pending an independent evaluation and approval.

The next development target is forecast calibration and the economic value of accepted fills. The previous diagnostic found only 54.5% coverage for the nominal 80% DA price interval. Recalibration must use information published before each decision and be judged by net profit and downside, not price error alone.

## Reproduction

The registered policy is `docs/recovery-budget-plan.json`. Each replay block has an input/code manifest and complete-date checkpoints under `runs/recovery_budget_study/`. Annual and combined-market calendars, charge handoffs, energy cash and reserve delivery are verified before aggregation.

To rebuild the conditional reference from the saved replays and forecast preparation, run the three scopes into separate directories. For a fresh Git restore, set `core.autocrlf=false` before checkout so source fingerprints stay stable. Repeat an interrupted command with the same arguments to resume. For parallel execution use disjoint `--start` and `--end` blocks within each scope. The report checks full calendar coverage, input hashes, policy cash and charge targets before combining the blocks. Time-limited solver bounds and feasible schedules can vary with hardware and contention.

```powershell
.\.venv\Scripts\python.exe -m experiments.recovery_budget_reference --mode auctions --seconds 1.3 --output runs/recovery_budget_reference/reproduction/annual
.\.venv\Scripts\python.exe -m experiments.recovery_budget_reference --mode all_markets --seconds 2.5 --output runs/recovery_budget_reference/reproduction/combined-import
.\.venv\Scripts\python.exe -m experiments.recovery_budget_reference --mode all_markets --export-first --seconds 2.5 --output runs/recovery_budget_reference/reproduction/combined-export
.\.venv\Scripts\python.exe -m experiments.recovery_budget_reference_report --blocks runs/recovery_budget_reference/reproduction --output runs/recovery_budget_reference/reproduction/summary.csv
```

Commit `aa504c7` preserves the original study source and report. The conditional reference checks the saved policy replays against the original report manifest. To regenerate policy cash with the current source, use a separate output directory:

```powershell
.\.venv\Scripts\python.exe -m experiments.recovery_budget_study --output runs/recovery_budget_reproduction/auctions/annual --resume
.\.venv\Scripts\python.exe -m experiments.recovery_budget_study --mode all_markets --start 2026-07-01 --end 2026-08-31 --output runs/recovery_budget_reproduction/all_markets/summer --resume
.\.venv\Scripts\python.exe -m experiments.recovery_budget_report --root runs/recovery_budget_reproduction --output docs/recovery-budget-reproduction.md
```
