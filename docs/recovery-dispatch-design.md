# Changing recovery timing while keeping trades fixed

**Development result on 145 dates from 1 November 2025 through 30 April 2026.** Replacing last-minute correction with a recalculated share of the remaining charge error improved total net by **€345.86 (+0.078%)**. Peak absolute deviation from schedule fell from **11.76 MW to 4.61 MW**. This is a preliminary result on the [registered design dates](recovery-study.md). No strategy or default was promoted.

The two-day dispatch, original opening and closing energy, DA, IDA2 and IDA3 orders and fills, aFRR capacity and calls and every fee are unchanged. Continuous intraday, IDA1 and mFRR are inactive in this control. Only the adjustment in the original five or eight reserve-free closing quarters changes. Costs include €5/MWh discharged. The signed residual adjustment is valued through the existing imbalance model. No trade or free energy is assumed. The operator still needs to confirm the correction mandate, telemetry latency and BRP settlement terms.

| On the identical trades | Net | Difference from A | Worst day | Mean of worst 15 |
|---|---:|---:|---:|---:|
| A, correct as late as feasible | €442,285.79 | — | −€1,242.93 | €439.73 |
| Redistribute remaining error | €442,631.65 | +€345.86 | −€1,241.66 | €440.10 |
| Best one-way correction with hindsight | €443,307.10 | +€1,021.31 | −€1,240.14 | €440.56 |

The last row fixes **every market action**. The optimization can see only the closing settlement prices in advance and can choose when to restore the missing or excess energy. Each day its upper bound and feasible objective agree to the displayed precision. Redistributing closes **33.86% of this limited €1,021.31 timing opportunity** and leaves €675.45. Full portfolio hindsight must be recomputed for changed market actions. Dividing the two portfolios by this fixed-trade benchmark would be misleading.

| Month | Change |
|---|---:|
| November 2025 | −€0.44 |
| December 2025 | +€105.89 |
| January 2026 | +€139.20 |
| February 2026 | +€0.04 |
| March 2026 | +€63.48 |
| April 2026 | +€37.70 |

* The gain comprises +€348.07 in imbalance settlement and −€2.21 in additional wear. Absolute adjustment energy changed from 35.99 MWh to 35.89 MWh. The registered €10/MWh incremental activation penalty is zero because every activation is identical. Also debiting €10/MWh on positive daily increases in corrective volume leaves +€345.51.
* Five of six monthly totals increased, including a €0.04 change in February. Excluding January leaves +€206.67. There were 53 better days, 15 worse and 77 within half a cent of unchanged. The largest paired loss was €63.62 on 23 November 2025.
* A diagnostic paired circular block bootstrap of the daily differences gives a central 95% resampled range of +€66 to +€644. The blocks contain seven consecutive **observations** and can span calendar gaps. Use NumPy default_rng(20261220), draw 10,000 rows of 21 independent block starts uniformly in [0,145), wrap modulo 145 and truncate each concatenation to 145 observations. This measures sensitivity to the observed sample. It cannot replace rolling and prospective validation.

## Decisions and failure checks

The controller receives measured stored energy, the closing requirement and remaining scheduled net AC energy. Positive injection decreases stored energy by injection divided by 0.95. Imports increase it by 0.95 times imported energy. Determine the signed excess relative to following the schedule to the end. Permit changes in that direction only. This excludes intentional back-and-forth imbalance positions.

Propagate feasible stored energy intervals backward from the closing target, using the directional restriction, 0 to 40 MWh charge and ±20 MW physical limits. Divide the remaining error across remaining intervals in stored MWh. Clamp the first adjustment to the reachable interval and repeat on the new state. Neither future activations nor imbalance prices are inputs. Rebuild the meter and signed cash after the decisions. For the conditional reference, solve the exact piecewise linear cash function with the same power, trajectory, direction and target constraints.

Before accepting a decision, validate its remaining backup schedule. A missing, nonfinite, late or infeasible proposal leaves the previous verified fallback in place. Invalid confirmed state or an unreachable target requires operator intervention. No executable order is generated. Unit tests cover failures and a simulated deadline miss, repayment near battery limits, mixed schedules and a small enumerated hindsight problem.

The design run evaluated 827 corrections with zero fallbacks, unchanged service delivery, maximum terminal error below 0.000001 MWh and no unresolved accounting difference. Maximum measured decision time was 1.46 ms against a 100 ms local computation limit. Total controller replay took 0.57 s. The offline study including valuation and reference solves took 5.63 s. These exclude forecast preparation, market bidding, input loading before study entry, communications and live hardware. A historical state at a quarter boundary is assumed observable immediately. Actual telemetry and controller integration are unverified.

## Reproduction

Use the original cohort receipts and a working Gurobi installation. From the repository root run

    .\.venv\Scripts\python.exe -B -m experiments.recovery_dispatch_study
    .\.venv\Scripts\python.exe -B -m unittest -q tests.test_recovery_dispatch

Use --output with a fresh directory for a repeat. The default runs/recovery-study/recovery-only-design-v1 contains the daily and monthly comparison, decisions.csv and an audit receipt. Only the design segment is evaluated. The small conditional ceiling supports moving on to coordinated scheduling before deciding which single candidate, if any, warrants independent validation.
