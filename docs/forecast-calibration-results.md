# Forecast calibration study

Status: complete; historical development results only.

All calibration comparisons use the original Gurobi backend and require the fixed-forecast control to reproduce. The fitted trees, two-day horizon, second-day point forecast, 2 MWh recovery allowance, battery limits, fees and risk weight remain fixed. Short-window boundaries share the control's charge.

Elapsed seconds include optimization, execution replay and verification. Each activation order reports the time for the shared replay.

## Price forecasts

| Market | Calibration | Median MAE EUR/MWh | Q10–Q90 coverage |
|---|---|---:|---:|
| DA | fixed | 20.92 | 54.5% |
| DA | recent | 16.62 | 70.8% |
| IDA2 | fixed | 8.60 | 78.6% |
| IDA2 | recent | 8.46 | 78.8% |
| IDA3 | fixed | 9.08 | 79.4% |
| IDA3 | recent | 9.09 | 79.4% |

## Annual DA + IDA1–3

1 November 2025–31 October 2026.

| Variant | Export first | Net EUR | Gain EUR | Gain % | Worst daily EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all_recent | False | 1,531,436.79 | +13,500.23 | +0.8894% | -4,020.09 | -308.48 | 6 / 6 | 584.8 |
| current | False | 1,517,936.57 | +0.00 | +0.0000% | -7,238.38 | -550.47 | 0 / 0 | 588.4 |
| da_recent | False | 1,531,424.45 | +13,487.89 | +0.8886% | -4,020.09 | -307.30 | 6 / 6 | 584.6 |
| ida2_recent | False | 1,517,848.91 | -87.66 | -0.0058% | -7,238.73 | -551.19 | 2 / 4 | 582.2 |
| ida3_recent | False | 1,517,767.54 | -169.03 | -0.0111% | -7,238.38 | -555.28 | 2 / 4 | 576.5 |

## Combined-market validation

1 July–31 August 2026.

| Variant | Export first | Net EUR | Gain EUR | Gain % | Worst daily EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| all_recent | False | 361,778.25 | -86.51 | -0.0239% | -29.24 | 1,383.56 | 1 / 1 | 878.4 |
| current | False | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 891.1 |
| da_recent | False | 361,778.25 | -86.51 | -0.0239% | -29.24 | 1,383.56 | 1 / 1 | 935.2 |
| ida2_recent | False | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 880.0 |
| ida3_recent | False | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 871.9 |
| all_recent | True | 361,778.25 | -86.51 | -0.0239% | -29.24 | 1,383.56 | 1 / 1 | 878.6 |
| current | True | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 891.2 |
| da_recent | True | 361,778.25 | -86.51 | -0.0239% | -29.24 | 1,383.56 | 1 / 1 | 935.3 |
| ida2_recent | True | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 880.1 |
| ida3_recent | True | 361,864.76 | +0.00 | +0.0000% | -14.86 | 368.68 | 0 / 0 | 872.1 |

## Coverage and settled market cash

In the combined window, 62 dates have verified continuous tapes and 24 dates have verified aFRR eligibility. Both inputs overlap on 24 dates. The aFRR energy cash uses modeled dispatch and activation. Each order of activation is an alternative replay.

[Market cash](forecast-calibration-results-markets.csv) includes the actual modeled protected energy positions, capacity receipts, activation receipts, imbalance and battery costs. [Monthly results](forecast-calibration-results-monthly.csv) report each paired difference. The summary CSV records the strongest and weakest months, corrective energy, discharge and auction turnover. [Market conditions](forecast-calibration-results-conditions.csv) groups outcomes by realized day-ahead spread in EUR/MWh and aFRR eligibility. The realized spread is a reporting measure used after the replay.

## Published control and interpretation

Published annual auction control: EUR 1,517,936.57. Local frozen control: EUR 1,517,936.57. Their difference is EUR +0.00; it is not a forecast-calibration gain.

DA-only local fixed profit: EUR 1,514,951.67; DA-only recent-calibration profit: EUR 1,530,666.14.

Price coverage measures uncertainty calibration, not profit accuracy. Revised auction quotes require a matched multimarket hindsight reference before reporting a new capture percentage. No default setting changes automatically from these development dates.
