# Cash screen for second-day forecast alignment

The screen compares the planned first-day cash of the aligned and original forward-price schedules from the same charge. It uses the frozen price scenarios available at the gate and the existing EUR 500 budget for this battery. Realized prices enter settlement. Both delivery windows and market rules match the original replay.

The screen selected the original forward curve on 20 annual dates and 1 summer dates. Exact schedule matches reused 352 audited auction days and 62 audited combined days. The reported replay seconds sum the measured replays for the chosen schedules, including the recorded donor runtime on reused dates.

| Scope | Policy | Export first | Net EUR | Gain EUR | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---|---:|---:|---:|---:|---:|
| auctions | current | False | 1,517,936.57 | +0.00 | -550.47 | 0 / 0 | 588.4 |
| auctions | forward_aligned | False | 1,573,976.01 | +56,039.45 | -634.75 | 11 / 1 | 595.0 |
| auctions | forward_cash_screen | False | 1,583,512.69 | +65,576.13 | -331.56 | 11 / 1 | 586.4 |
| all_markets | current | False | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.1 |
| all_markets | forward_aligned | False | 367,212.82 | +5,348.07 | 1,539.18 | 2 / 0 | 1,056.1 |
| all_markets | forward_cash_screen | False | 367,116.52 | +5,251.76 | 1,539.18 | 2 / 0 | 1,051.7 |
| all_markets | current | True | 361,864.76 | +0.00 | 368.68 | 0 / 0 | 891.2 |
| all_markets | forward_aligned | True | 367,212.82 | +5,348.07 | 1,539.18 | 2 / 0 | 1,056.2 |
| all_markets | forward_cash_screen | True | 367,116.52 | +5,251.76 | 1,539.18 | 2 / 0 | 1,051.9 |

The cash-screen policy passed the paired historical profit and delivered cash downside checks in both scopes.

See the [registered plan](forward-cash-screen-plan.json), [monthly results](forward-cash-screen-results-monthly.csv), [market cash](forward-cash-screen-results-markets.csv), [market conditions](forward-cash-screen-results-conditions.csv) and [inventory-marked diagnostic](forward-cash-screen-results-liquidity.csv). The [prospective evaluation](pilot-validation-plan.md) and owner approval remain required for promotion.
