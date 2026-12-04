# Second-day forecast and carry comparison

The first-day forecast, operating settings, execution and market coverage are identical to the frozen control. The optimizer commits the first day and carries charge into the next solve. Both strategies' outside window charges match the control. Both activation orders are modeled alternatives.

## Forward forecast accuracy and DA-only dispatch

The price error uses confirmed second-day auction outcomes. The realized-forward diagnostic supplies prices from after the decision. It measures the effect of replacing one input with future information while holding the first-day forecast fixed. It is excluded from trading candidate selection and the hindsight bounds.

| Scope | Policy | Second-day MAE EUR/MWh | DA net EUR | Change EUR | Replay seconds |
|---|---|---:|---:|---:|---:|
| annual | current | 31.27 | 1,514,951.67 | +0.00 | 27.6 |
| annual | forward_aligned | 30.65 | 1,572,341.14 | +57,389.47 | 41.5 |
| annual | forward_recent | 28.79 | 1,503,473.22 | -11,478.45 | 32.5 |
| annual | forward_realized_diagnostic | — | 1,500,524.81 | -14,426.86 | 27.7 |
| summer | current | 31.10 | 358,112.47 | +0.00 | 5.1 |
| summer | forward_aligned | 33.40 | 364,256.51 | +6,144.04 | 4.6 |
| summer | forward_recent | 30.87 | 343,628.09 | -14,484.38 | 4.7 |
| summer | forward_realized_diagnostic | — | 326,489.40 | -31,623.07 | 4.6 |

[Charge handoffs](forward-horizon-results-carry.csv) report how often the overnight target changed and the size of the change in MWh. The last delivery day closes at the matched window charge.

## Portfolio performance

| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---|---:|---:|---:|---:|---:|
| auctions | current | False | 1,517,936.57 | +0.00 | -550.47 | 0 / 0 | 588.4 |
| auctions | forward_aligned | False | 1,573,976.01 | +56,039.45 | -634.75 | 11 / 1 | 595.0 |
| auctions | forward_recent | False | 1,508,593.00 | -9,343.57 | -54.06 | 7 / 5 | 585.5 |
| all_markets | current | False | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.1 |
| all_markets | forward_aligned | False | 367,212.82 | +5,348.07 | 1,539.18 | 2 / 0 | 1,056.1 |
| all_markets | forward_recent | False | 349,587.22 | -12,277.54 | 99.84 | 0 / 2 | 894.9 |
| all_markets | current | True | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.2 |
| all_markets | forward_aligned | True | 367,212.82 | +5,348.07 | 1,539.18 | 2 / 0 | 1,056.2 |
| all_markets | forward_recent | True | 349,587.22 | -12,277.54 | 99.84 | 0 / 2 | 895.0 |

Variants passing both historical net-profit and worst-decile checks are **None**.

The [liquidity diagnostic](forward-horizon-results-liquidity.csv) credits carried charge at the common frozen forward median less marginal export costs and adjusted for discharge efficiency. The final annual mark carries forward the previous available median. The diagnostic explains cash timing. Qualification uses the delivered cash tail.

The [registered plan](forward-horizon-plan.json) keeps these comparisons on development windows. The [monthly results](forward-horizon-results-monthly.csv) and [market cash](forward-horizon-results-markets.csv) show the distribution of gains. The [market conditions](forward-horizon-results-conditions.csv) use realized day-ahead spreads and aFRR eligibility for post-replay analysis. The [prospective evaluation](pilot-validation-plan.md) and owner approval remain required for promotion.
