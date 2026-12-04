# Charge-matched forecast calibration

The candidate uses recent day-ahead price calibration while preserving the original two-day strategy's charge target at every delivery-day boundary. The control target is available at the same day-ahead gate. Intraday, continuous and reserve policies keep their original decision models and protections.

| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---|---:|---:|---:|---:|---:|
| auctions | current | False | 1,517,936.57 | +0.00 | -550.47 | 0 / 0 | 588.4 |
| auctions | da_recent | False | 1,531,424.45 | +13,487.89 | -307.30 | 6 / 6 | 584.6 |
| auctions | da_recent_fixed_overnight | False | 1,513,691.87 | -4,244.69 | -560.68 | 1 / 11 | 632.7 |
| all_markets | current | False | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.1 |
| all_markets | da_recent | False | 361,778.25 | -86.51 | 1,383.56 | 1 / 1 | 935.2 |
| all_markets | da_recent_fixed_overnight | False | 361,377.17 | -487.59 | 371.49 | 0 / 2 | 955.2 |
| all_markets | current | True | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.2 |
| all_markets | da_recent | True | 361,778.25 | -86.51 | 1,383.56 | 1 / 1 | 935.3 |
| all_markets | da_recent_fixed_overnight | True | 361,377.17 | -487.59 | 371.49 | 0 / 2 | 955.3 |

The charge-matched policy failed at least one of the paired profit or worst-decile checks.

These are historical development comparisons on the registered calibration windows. See the [registered plan](forecast-coordination-plan.json), [monthly results](forecast-coordination-results-monthly.csv) and [market cash](forecast-coordination-results-markets.csv). Default change requires the [prospective evaluation](pilot-validation-plan.md) and owner approval.
