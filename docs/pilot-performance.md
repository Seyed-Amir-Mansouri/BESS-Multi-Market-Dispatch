# Historical pilot performance

Each row uses the stated delivery window and shares opening and closing charge, asset limits, costs, and modeled market access with its comparison. Hindsight ranges span a verified feasible value and a solver upper bound. The annual auction floor uses the stronger verified feasible schedule from the original quote set, which is included in the rebuilt reference. Activation orders are alternative replays.

| Scope | Policy | Export first | Net EUR | Hindsight EUR | Gap EUR | Profit capture | Worst-decile daily EUR | Better / worse months | Replay seconds |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| day_ahead | current | False | 1,514,951.67 | 1,765,364.55–1,765,364.55 | 250,412.88–250,412.88 | 85.82–85.82% | -569.69 | 0 / 0 | 27.9 |
| day_ahead | da_recent | False | 1,530,666.14 | 1,765,364.55–1,765,364.55 | 234,698.41–234,698.41 | 86.71–86.71% | -321.84 | 6 / 6 | 28.2 |
| day_ahead | da_recent_fixed_overnight | False | 1,510,809.53 | 1,765,364.55–1,765,364.55 | 254,555.02–254,555.02 | 85.58–85.58% | -579.90 | 1 / 11 | 15.1 |
| day_ahead | forward_aligned | False | 1,572,341.14 | 1,765,364.55–1,765,364.55 | 193,023.41–193,023.41 | 89.07–89.07% | -661.22 | 11 / 1 | 41.5 |
| day_ahead | forward_cash_screen | False | 1,582,269.45 | 1,765,364.55–1,765,364.55 | 183,095.10–183,095.10 | 89.63–89.63% | -351.53 | 11 / 1 | 57.5 |
| day_ahead | forward_recent | False | 1,503,473.22 | 1,765,364.55–1,765,364.55 | 261,891.32–261,891.32 | 85.17–85.17% | -64.63 | 7 / 5 | 32.5 |
| day_ahead | one_day | False | 1,494,658.43 | 1,765,364.55–1,765,364.55 | 270,706.12–270,706.12 | 84.67–84.67% | 602.77 | 4 / 8 | 15.2 |
| auctions | all_recent | False | 1,531,436.79 | 2,452,724.45–2,604,429.40 | 921,287.66–1,072,992.61 | 58.80–62.44% | -308.48 | 6 / 6 | 584.8 |
| auctions | current | False | 1,517,936.57 | 2,452,724.45–2,604,429.40 | 934,787.88–1,086,492.84 | 58.28–61.89% | -550.47 | 0 / 0 | 588.4 |
| auctions | da_recent | False | 1,531,424.45 | 2,452,724.45–2,604,429.40 | 921,300.00–1,073,004.95 | 58.80–62.44% | -307.30 | 6 / 6 | 584.6 |
| auctions | da_recent_fixed_overnight | False | 1,513,691.87 | 2,452,724.45–2,604,429.40 | 939,032.58–1,090,737.53 | 58.12–61.71% | -560.68 | 1 / 11 | 632.7 |
| auctions | forward_aligned | False | 1,573,976.01 | 2,452,724.45–2,604,429.40 | 878,748.44–1,030,453.39 | 60.43–64.17% | -634.75 | 11 / 1 | 595.0 |
| auctions | forward_cash_screen | False | 1,583,512.69 | 2,452,724.45–2,604,429.40 | 869,211.76–1,020,916.71 | 60.80–64.56% | -331.56 | 11 / 1 | 586.4 |
| auctions | forward_recent | False | 1,508,593.00 | 2,452,724.45–2,604,429.40 | 944,131.45–1,095,836.40 | 57.92–61.51% | -54.06 | 7 / 5 | 585.5 |
| auctions | ida2_recent | False | 1,517,848.91 | 2,452,724.45–2,604,429.40 | 934,875.54–1,086,580.50 | 58.28–61.88% | -551.19 | 2 / 4 | 582.2 |
| auctions | ida3_recent | False | 1,517,767.54 | 2,452,724.45–2,604,429.40 | 934,956.91–1,086,661.86 | 58.28–61.88% | -555.28 | 2 / 4 | 576.5 |
| auctions | one_day | False | 1,500,903.23 | 2,452,724.45–2,604,429.40 | 951,821.22–1,103,526.17 | 57.63–61.19% | 606.01 | 4 / 8 | 663.2 |
| all_markets | all_recent | False | 361,778.25 | 503,104.29–690,491.12 | 141,326.05–328,712.87 | 52.39–71.91% | 1,383.56 | 1 / 1 | 878.4 |
| all_markets | current | False | 361,864.76 | 503,104.29–690,491.12 | 141,239.54–328,626.36 | 52.41–71.93% | 368.68 | 0 / 0 | 891.1 |
| all_markets | da_recent | False | 361,778.25 | 503,104.29–690,491.12 | 141,326.05–328,712.87 | 52.39–71.91% | 1,383.56 | 1 / 1 | 935.2 |
| all_markets | da_recent_fixed_overnight | False | 361,377.17 | 503,104.29–690,491.12 | 141,727.13–329,113.95 | 52.34–71.83% | 371.49 | 0 / 2 | 955.2 |
| all_markets | forward_aligned | False | 367,212.82 | 503,104.29–690,491.12 | 135,891.47–323,278.29 | 53.18–72.99% | 1,539.18 | 2 / 0 | 1,056.1 |
| all_markets | forward_cash_screen | False | 367,116.52 | 503,104.29–690,491.12 | 135,987.77–323,374.60 | 53.17–72.97% | 1,539.18 | 2 / 0 | 1,051.7 |
| all_markets | forward_recent | False | 349,587.22 | 503,104.29–690,491.12 | 153,517.08–340,903.90 | 50.63–69.49% | 99.84 | 0 / 2 | 894.9 |
| all_markets | ida2_recent | False | 361,864.76 | 503,104.29–690,491.12 | 141,239.54–328,626.36 | 52.41–71.93% | 368.68 | 0 / 0 | 880.0 |
| all_markets | ida3_recent | False | 361,864.76 | 503,104.29–690,491.12 | 141,239.54–328,626.36 | 52.41–71.93% | 368.68 | 0 / 0 | 871.9 |
| all_markets | one_day | False | 359,365.29 | 503,104.29–690,491.12 | 143,739.01–331,125.83 | 52.04–71.43% | 2,826.40 | 1 / 1 | 662.5 |
| all_markets | all_recent | True | 361,778.25 | 500,528.06–691,010.62 | 138,749.81–329,232.37 | 52.35–72.28% | 1,383.56 | 1 / 1 | 878.6 |
| all_markets | current | True | 361,864.76 | 500,528.06–691,010.62 | 138,663.30–329,145.86 | 52.37–72.30% | 368.68 | 0 / 0 | 891.2 |
| all_markets | da_recent | True | 361,778.25 | 500,528.06–691,010.62 | 138,749.81–329,232.37 | 52.35–72.28% | 1,383.56 | 1 / 1 | 935.3 |
| all_markets | da_recent_fixed_overnight | True | 361,377.17 | 500,528.06–691,010.62 | 139,150.89–329,633.45 | 52.30–72.20% | 371.49 | 0 / 2 | 955.3 |
| all_markets | forward_aligned | True | 367,212.82 | 500,528.06–691,010.62 | 133,315.23–323,797.79 | 53.14–73.37% | 1,539.18 | 2 / 0 | 1,056.2 |
| all_markets | forward_cash_screen | True | 367,116.52 | 500,528.06–691,010.62 | 133,411.54–323,894.10 | 53.13–73.35% | 1,539.18 | 2 / 0 | 1,051.9 |
| all_markets | forward_recent | True | 349,587.22 | 500,528.06–691,010.62 | 150,940.84–341,423.40 | 50.59–69.84% | 99.84 | 0 / 2 | 895.0 |
| all_markets | ida2_recent | True | 361,864.76 | 500,528.06–691,010.62 | 138,663.30–329,145.86 | 52.37–72.30% | 368.68 | 0 / 0 | 880.1 |
| all_markets | ida3_recent | True | 361,864.76 | 500,528.06–691,010.62 | 138,663.30–329,145.86 | 52.37–72.30% | 368.68 | 0 / 0 | 872.1 |
| all_markets | one_day | True | 359,365.29 | 500,528.06–691,010.62 | 141,162.77–331,645.33 | 52.01–71.80% | 2,826.40 | 1 / 1 | 662.6 |

Day-ahead and the four auctions cover 1 November 2025 through 31 October 2026. The combined comparison covers 1 July through 31 August 2026. Its one-day baseline uses the matched opening and closing charge on the boundary days and carries its usual fixed daily target on the interior days.

Daily downside and monthly changes measure delivered cash. Carrying stored energy can shift cash between days and months when policies set different overnight targets.

Cleared products with publication timestamps in the annual market archive cover 35,040 of 35,040 DA products (365 fully covered dates), 31,008 of 35,040 IDA1 products (323 fully covered dates), 34,656 of 35,040 IDA2 products (361 fully covered dates), 17,424 of 17,520 IDA3 products (363 fully covered dates).

The [calibration report](forecast-calibration-results.md) lists observed market coverage and forecast scores. [Market cash](pilot-performance-markets.csv) covers the registered auction and combined variants and both matched one-day baselines.

The [prospective evaluation](pilot-validation-plan.md) remains the policy review gate.

Day-ahead dispatch runtimes for the one-day baseline, two-day control, recent calibration and charge-matched calibration come from single-threaded replays of the frozen forecasts. Portfolio timings include market replay and checks. Some candidate dates use the recorded time of an identical replayed schedule. The hindsight ranges report solver bounds and feasible cash.

The timed one-day solve selected different schedules with the same daily forecast objective on 214 dates. It settled EUR -433.20 relative to the archived one-day net cash. The performance rows and capture calculations use the verified archived one-day dispatch.

The [charge-matched calibration](forecast-coordination-results.md) uses the original quote and execution choices and shares each daily endpoint with the two-day control. The same linked reference covers the full set of its feasible trades and the window charge.

The [second-day forecast comparison](forward-horizon-results.md) keeps the first-day forecast and market execution fixed. The rebuilt linked reference already contains the original market actions and lets its own schedule select intermediate charge. The realized-forward diagnostic is shown only in the second-day study.

The [cash-screen follow-up](forward-cash-screen-results.md) chooses between the two forecast-based schedules at the day-ahead gate. It keeps market permissions, physical limits and execution fixed, so it shares the same linked opportunity reference.

The [recovery-budget comparison](recovery-budget-results.md#hindsight-with-the-same-late-recovery-budget) uses separate hindsight bounds for the 2, 4 and 6 MWh late-stage limits. Those bounds are conditional on the archived two-day DA schedule and each day's opening and closing charge.

## Combined-market coverage and reserve attribution

The summer replay had 62 dates with continuous trade tape coverage and 24 dates that also supported the modeled aFRR capacity and activation replay. Capacity sizing and activated battery energy are modeled from the available market records.

On aFRR-eligible dates, the screened policy changed net cash by EUR -1,493.55. The paired energy-only replay changed by EUR -494.43. Adding the reserve workflow changed the comparison by another EUR -999.12, including EUR -956.15 in capacity cash and EUR -277.74 in activation cash. Net cash changed by EUR +6,745.31 on the 38 remaining dates.

The [attribution ledger](pilot-performance-reserve.csv) tracks both modeled activation orders, monthly changes and every combined-market cash component. The comparison groups dates by observed archive coverage. The historical screen used the same day-ahead information in both groups.
