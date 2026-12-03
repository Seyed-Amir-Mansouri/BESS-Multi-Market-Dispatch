# Annual auction gap diagnostic

Delivery dates: **1 November 2025–31 October 2026** (365 days).

Status: complete. The published two-day strategy remains unchanged.

The original DA + IDA1–3 strategy was replayed and reproduced at €1,517,936.57 net profit.
Every day retains its original opening and closing charge, fees, quote choices, liquidity caps and recovery window.
Physical charge and feasible reference cash were independently reconstructed. Overnight handoffs include both DST changes.

## Conditional diagnostics

| Configuration | Diagnostic net profit | Potential gain over our strategy |
|---|---:|---:|
| Our two-day strategy | €1,517,936.57 | — |
| Only final recovery knows future prices | €1,518,558.06–€1,518,558.09 | €621.49–€621.52 |
| DA, IDA1 and IDA2 fixed; IDA3 optimized | €1,574,165.01–€1,574,677.51 | €56,228.44–€56,740.94 |
| DA and IDA1 fixed; IDA2–3 optimized | €1,733,051.69–€1,745,976.34 | €215,115.12–€228,039.78 |
| DA fixed; IDA1–3 optimized | €1,890,125.88–€1,930,212.96 | €372,189.32–€412,276.39 |
| DA fixed; necessary independent-fill limits retained | €1,549,390.00–€1,549,645.14 | €31,453.44–€31,708.57 |
| DA and IDA1–3 optimized; overnight targets fixed | €2,453,374.40–€2,465,107.72 | €935,437.83–€947,171.15 |

Ranges span the best feasible model schedule and the solver upper bound. Restricted-model incumbents strengthen nested lower bounds.
The independent-fill row describes a relaxation with necessary protection limits: its incumbent is not an executable robust policy.
All hindsight cases know future auction prices, realizable fills and imbalance prices. Their gains are not forecast trading results.
The final row keeps our overnight targets; the full-year linked perfect-foresight benchmark additionally optimizes overnight inventory.

## Ordered contribution of unlocking decisions

These are changes in total net profit in this particular unlocking order, not independent market profit optima.

| Additional decision unlocked | Incremental potential value |
|---|---:|
| Only final recovery knows future prices | €621.49–€621.52 |
| DA, IDA1 and IDA2 fixed; IDA3 optimized | €55,606.92–€56,119.45 |
| DA and IDA1 fixed; IDA2–3 optimized | €158,374.18–€171,811.33 |
| DA fixed; IDA1–3 optimized | €144,149.54–€197,161.27 |
| DA and IDA1–3 optimized; overnight targets fixed | €523,161.44–€574,981.83 |

## Interpretation and next experiment

With DA fixed, unrestricted auction hindsight demonstrates at least €372,189.32 of additional modeled value. With necessary independent-fill protections retained, the generous ceiling leaves at most €31,708.57 above our strategy.

This points to treatment of uncertain fills and the cost of restoring charge as a major development target. Improving price forecasts alone cannot recover the unrestricted auction gap under the existing protections. Do not remove the protections to raise the reported capture percentage.

The next deployable experiment should compare the current 2 MWh terminal tolerance with a small, predeclared recovery budget. Retain physical limits for independently filled orders and a reachable closing target; price the corrective energy, fees and loss risk. Measure total profit, worst-day and worst-decile profit, monthly consistency, corrective MWh, turnover and solve time. Historical selection must be followed by a genuinely unseen evaluation before changing the default.

## Forecast reliability

The day-ahead Q10–Q90 interval covered **54.5%** of actual prices, against its nominal 80%. This is a price uncertainty diagnostic, not trading-profit accuracy. Monthly reliability is recorded in `forecast_calibration.csv`.

## Monthly results

| Month | Our strategy | DA fixed, auctions optimized | With necessary independent-fill limits |
|---|---:|---:|---:|
| 2025-11 | €93,100.63 | €118,667.60–€121,383.89 | €95,254.76–€95,256.09 |
| 2025-12 | €50,512.27 | €76,230.22–€78,724.98 | €52,702.98–€52,704.94 |
| 2026-01 | €53,070.94 | €81,519.11–€84,841.31 | €55,484.07–€55,486.09 |
| 2026-02 | €82,411.18 | €104,439.21–€108,567.34 | €85,311.63–€85,443.71 |
| 2026-03 | €106,284.62 | €134,564.90–€136,027.31 | €109,029.51–€109,030.50 |
| 2026-04 | €99,085.93 | €115,603.58–€117,682.19 | €101,367.93–€101,409.34 |
| 2026-05 | €128,563.82 | €157,757.43–€159,124.43 | €130,878.25–€130,890.28 |
| 2026-06 | €122,788.44 | €158,132.94–€158,796.50 | €125,077.11–€125,085.05 |
| 2026-07 | €153,685.30 | €186,712.45–€191,300.28 | €157,424.69–€157,438.79 |
| 2026-08 | €204,624.91 | €233,074.25–€239,186.40 | €206,691.19–€206,712.10 |
| 2026-09 | €226,745.83 | €275,392.06–€281,468.11 | €229,661.55–€229,667.25 |
| 2026-10 | €197,062.68 | €248,032.15–€253,110.23 | €200,506.33–€200,520.99 |

## Reproduction

Each block has its own input/code manifest and verified checkpoint under `runs/auction_gap_diagnostic/`. A stopped March block was completed by separate follow-up blocks, including a longer solve on 15 March. The annual calendar was checked for gaps and overlaps before aggregation. All solve limits remain in the manifests. The annual `daily.csv`, `summary.csv`, `effects.csv` and `forecast_calibration.csv` retain full numeric precision. The summary and ordered effects are also saved as CSV files beside this document.

```powershell
.\.venv\Scripts\python.exe -m experiments.auction_gap_report
```
