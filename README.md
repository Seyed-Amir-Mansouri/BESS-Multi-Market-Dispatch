# BESS Optimizer

Local research platform for standalone battery dispatch in mainland Spain. Replay day-ahead and three intraday auctions, test continuous recovery against historical transactions, and inspect aFRR and mFRR forecasts.

## Open the dashboard

From PowerShell in the project directory:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

The dashboard opens at `http://127.0.0.1:8501`. Compare cumulative net trading P&L, downside CVaR, forecast coverage, interval dispatch, state of charge, and auction outcomes. The data and backtest outputs are stored under `data/` and `runs/`.

## Reproduce the first milestone

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e '.[analysis]'
.\.venv\Scripts\python.exe -m bess_optimizer.omie --start 2025-10-01 --end 2026-10-31
.\.venv\Scripts\python.exe -m bess_optimizer.fundamentals --start 2025-09-28 --end 2026-10-31
.\.venv\Scripts\python.exe -m bess_optimizer.backtest --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.backtest --solver highs --forecast-mode rolling --output runs/day_ahead_rolling
.\.venv\Scripts\python.exe -m bess_optimizer.ida1 --solver highs
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

The fundamentals command reads `ESIOS_API_KEY` from the process environment. OMIE and MIBGAS use public archives. Repeated runs reuse cached source files. Use `--refresh` to re-download.

- [OMIE archive](https://www.omie.es/en/file-access-list) and [file specifications](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137.pdf). The manifest records source URLs and SHA-256 hashes. UTC delivery times distinguish the two repeated local hours at the autumn clock change.
- Two older hourly clearing files are empty in the OMIE archive. With `ESIOS_API_KEY` available, the downloader recovers their Spanish prices from ESIOS after verifying the delivery periods and, for the hourly auction reported at quarter-hour resolution, that all four prices agree.
- [ESIOS forecast catalogue](https://www.esios.ree.es/es/previsiones-os) and [API documentation](https://api.esios.ree.es/). The backtest uses the dedicated D+1 demand, wind and photovoltaic forecast series. It assumes the scheduled publication before the day-ahead gate. The indicator response does not supply per-record forecast issue timestamps.
- [MIBGAS archive](https://www.mibgas.es/en/file-access) and [index publication timing](https://www.mibgas.es/index.php/es/cccontent/faqs). The gas feature uses the index for the previous delivery day relative to the power delivery date, to stay behind the power auction gate. The archive contains delivery dates and does not provide point-in-time revisions.

## Scope of the results

The holdout is August through October 2026. The model fits on October 2025 through May 2026 and uses June and July 2026 for calibration. The rolling variant then recalibrates using earlier cleared delivery dates. Scenario paths resample daily calibration residual ranks and apply the forecast quantiles.

The reference asset has 20 MW import and export, 40 MWh usable capacity, 95% efficiency each way, and the same 20 MWh state of charge at both ends of each delivery day. The day-ahead benchmark assumes price-taking execution and includes €5 per discharged MWh of indicative wear. Use `--import-cost` and `--export-cost` for grid charges and `--import-tax` and `--export-tax` for applicable flat per-MWh energy taxes in the basic day-ahead run. Each defaults to zero. The auction replay inherits these rates and reports energy tax separately from grid charges, market fees and wear.

For the forecast comparison, pass a local JSON file to `python -m bess_optimizer.day_ahead_study --asset-config`. It can contain `battery`, `costs` and `auction_assumptions` objects. The `costs` fields are `import_eur_mwh`, `export_eur_mwh`, `wear_eur_mwh_discharged`, `import_tax_eur_mwh` and `export_tax_eur_mwh`. The following auction comparison and fresh-date replay use the same saved assumptions. Supply verified rates for the specific connection and delivery period and keep taxes out of the separate grid rates to avoid double counting. Fixed charges, demand charges and taxes requiring a percentage or other billing basis need separate modeling before quoting an asset's net profit.

HiGHS runs the current backtest. Install the `gurobi` extra and supply a valid license to use Gurobi. The default solver selection checks Gurobi and falls back to HiGHS when unavailable.

## Day-ahead plus IDA1

The replay starts from the median-forecast day-ahead schedule. For the next day's delivery, it forecasts the IDA1 spread over the cleared day-ahead price. The 15:00 Madrid gate uses the day-ahead volume report's issue time as a proxy for when the associated prices were available. If that report was unavailable before the gate, the replay skips bidding. Lagged IDA1 spreads must pass the same issue-time check. [CNMC auction rules and schedule](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17570)

The original optimizer chooses adjustment quantities using the median spread. Both policies set buy limits €5/MWh above and sell limits €5/MWh below the resulting IDA1 forecast, rounded to cents. Simulated fills are capped at 1% of the opposite side's Spanish cleared volume, with 50% acceptance at the exact limit before applying the volume cap. Orders use 0.1 MW increments. These are configurable price-taker assumptions. Agent acceptance, local constraints, collateral, and the battery's actual bid-unit configuration require validation. [OMIE market description](https://www.omie.es/en/mercado-de-electricidad)

The offered quantities keep the cleared schedule within power and SOC limits for any partial fills. The dispatch restores the starting SOC as late as physically feasible using the cleared schedule. Positive and negative deviations are settled against historical ESIOS imbalance prices, which the dispatch policy does not see. The replay assumes the reference battery is its own balance-responsible portfolio for this calculation. [Spanish imbalance settlement rules](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17285)

The comparison applies an indicative €0.10/MWh IDA1 execution fee and the 2026 €0.04070/MWh final scheduled import charge under the direct-consumer assumption. Use `--fee` and `--final-import-fee` to match the applicable contract and delivery period. Physical import and export charges and wear come from the day-ahead run's configuration. The reference results still need asset-specific tax treatment and a check against actual settlements before commercial use. [2026 market operator remuneration order](https://boe.es/diario_boe/txt.php?id=BOE-A-2025-26705&lang=es)

Run the original and recovery-cost policies side by side with `--compare-recovery`. The recovery-cost policy estimates acceptance and cash flow from correlated IDA1 price scenarios and caps offers using the prior 31 days of auction liquidity available at the gate. It charges for terminal SOC shortfalls or surpluses in each scenario using the cleared late-day day-ahead prices, configured physical costs and adverse historical imbalance spreads. Historical imbalance prices enter this estimate only from delivery dates at least three days earlier. The ESIOS archive does not verify the publication time of each value or preserve its revisions. Realized imbalance cash flows are used to score the simulation. Operational recovery would need a tradable intraday route and applicable portfolio settlement terms.

The dashboard compares both policies against the same day-ahead schedule. August–October 2026 is the development comparison for this policy. November 1–12 is the subsequent holdout and ends on the last delivery date with complete imbalance prices at the time of the replay. The holdout keeps the original training and calibration cutoffs. To repeat the November comparison, pass auction, ESIOS and gas archives covering the original history through November 12 to both commands.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.omie --start 2026-11-01 --end 2026-11-13
.\.venv\Scripts\python.exe -m bess_optimizer.fundamentals --start 2026-11-01 --end 2026-11-13 --output data/fresh
.\.venv\Scripts\python.exe -m bess_optimizer.extend_data `
  --omie data/omie_2025-10-01_2026-10-31.csv data/omie_2026-11-01_2026-11-13.csv `
  --esios data/esios_2025-09-28_2026-10-31.csv data/fresh/esios_2026-11-01_2026-11-13.csv `
  --mibgas data/mibgas_2025-09-28_2026-10-31.csv data/fresh/mibgas_2026-11-01_2026-11-13.csv
$inputs = @('--auctions', 'data/fresh/omie_combined.csv', '--esios', 'data/fresh/esios_combined.csv', '--gas', 'data/fresh/mibgas_combined.csv')
.\.venv\Scripts\python.exe -m bess_optimizer.backtest @inputs --test-start 2026-11-01 --test-end 2026-11-12 --output runs/day_ahead_november --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.ida1 @inputs --compare-recovery --baseline runs/day_ahead_november --output runs/ida1_recovery_november --solver highs
```

## Sequential auction replay

Intraday training and fixed calibration use only cleared prices whose volume report has an offset-aware issue time at or after the auction closes and strictly before the respective model cutoff. Each cutoff is the decision gate for the delivery day after its training or calibration window. Lagged prices, earlier auction spreads, and historical liquidity also require a valid report time before the decision that uses them. The dashboard shows how many intervals were used and excluded. OMIE supplies the issue time of the volume report as a proxy for when the corresponding price became available. The archives do not verify receipt time or preserve every revision of the source feeds. [CNMC auction schedule](https://www.boe.es/buscar/doc.php?id=BOE-A-2025-4908) · [OMIE public file formats](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137_1.pdf)

Run `python -m bess_optimizer.auction_stack --solver highs` after preparing the November day-ahead baseline. For the development period, add `--baseline runs/day_ahead --output runs/auction_stack_development`. The report shows the contribution of each auction and the average profit in the worst 10% of delivery days. Each session sizes bids from correlated price paths and applies a configurable CVaR weight to the lower tail of modeled auction cash flow after inventory correction costs. IDA2 uses the 22:00 gate on the prior day. IDA3 uses the 10:00 gate and accepts only noon-to-midnight delivery. A later decision uses earlier prices or simulated fills only when their publication can be verified before that decision. [CNMC auction rules](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17570)

The hindsight auction benchmark uses the realized day-ahead and auction prices, per-interval liquidity caps, position power limits, fees and wear. It can plan across all markets in advance and must finish with the starting SOC and zero imbalance. The benchmark relaxes bid increments and sequential inventory constraints, so it measures the gap to an idealized auction schedule. The day-ahead hindsight benchmark uses the same physical costs and final import fee as the replay.

Use `--max-terminal-error-mwh 2` to test a policy that keeps scheduled end-of-day SOC within 2 MWh of the starting target under any subset of auction fills. This reduces reliance on residual recovery. Use `--volume-share 0.005` to test half the assumed market liquidity. Save each sensitivity to a separate `--output` folder to compare it in the dashboard.

## Testing morning and afternoon weather

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.weather --start 2025-10-01 --end 2026-11-12
.\.venv\Scripts\python.exe -m bess_optimizer.weather_replay --solver highs --diagnose
.\.venv\Scripts\python.exe -m bess_optimizer.weather_replay --solver highs --test-start 2026-08-01 --test-end 2026-11-12 --output runs/weather_august_november --diagnose
```

The Weather test tab compares the existing inputs, the same morning weather at both decisions, and the latest eligible weather at each decision. The weather features are hourly mean temperature, 100 m wind speed and sunlight across seven mainland Spain locations. The weather cutoff is 11:00 Madrid time for day-ahead and 14:55 for IDA1, both on the day before delivery. Raw forecast runs are cached by their UTC start time. The default makes a run eligible after 6 hours 45 minutes, which allows a buffer beyond scheduled ECMWF forecast dissemination. The archive does not verify historical arrival times at our endpoint. Test other release delays using `--lag-minutes` and a different output path. If the afternoon forecast has missing fields, reuse the complete morning forecast when available. Missing weather fields that cannot be filled from an eligible run stay blank for LightGBM. After an API quota error, rerun the archive command once the quota resets to reuse previously downloaded runs. [Open-Meteo Single Runs](https://open-meteo.com/en/docs/single-runs-api) · [ECMWF release schedule](https://confluence.ecmwf.int/pages/viewpage.action?pageId=600793086)

All variants use the same delivery dates, simulated fills, fees, wear and 2 MWh terminal SOC tolerance. The optional diagnostic supplies realized prices to one decision at a time and keeps the same bidding model. It estimates what better price information could do with that bidding model. It is distinct from the hindsight benchmark that can plan across all auctions simultaneously. August–November includes market dates used in prior research. Treat the comparison as evidence to confirm on a later untouched period.

## Day-ahead price shape study

Download November 1–15 with `bess_optimizer.omie` and `bess_optimizer.fundamentals` (use `--output data/fresh` for the fundamentals). Combine those files with the original exports through October 31 using `bess_optimizer.extend_data --output data/fresh/day_ahead_study`. Then run:

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.day_ahead_study --solver highs --check-ida1
```

The study compares the current LightGBM median price forecast with a model trained on the price of each quarter-hour relative to its day's median. The new model uses the shape of demand, renewable output and earlier prices already in the input archive. It preserves the current forecast's daily median, so the comparison isolates how prices differ within the day. The development comparison chooses between replacing the full daily shape and blending half of it into the current forecast. A candidate must increase profit without lowering the average on the worst 10% of development days to qualify. August–October is development, November 1–12 is a previously inspected comparison, and November 13–15 is the first new delivery window for this change. Three new delivery dates are insufficient to judge downside risk or approve a change to the default forecast.

The Day-ahead study tab shows the results and allows inspection of the dates with the biggest missed profit. The first hindsight comparison applies the same maximum daily discharged energy as the current schedule. The improvement over the current schedule measures the value of better scheduling within that limit. The remaining gain comes from lifting the limit. The optional IDA1 check applies the same bid policy to both day-ahead schedules on dates with complete imbalance prices. Forecast ranges and correlated scenarios in the default trading model are unchanged.

Run `python -m bess_optimizer.day_ahead_study --compare-refits --output runs/day_ahead_refits --solver highs` to add two risk-managed schedules. Both use nine LightGBM quantiles, 32 correlated daily price paths and a 10% CVaR weight. The fixed model freezes training and calibration before the August test. The monthly model retrains at the first tested decision of each month and reserves the same number of preceding calendar days for calibration. They use earlier clearing prices only when the volume report was issued before the relevant decision. Training and calibration exclude any day without a complete confirmed result before the applicable fit cutoff. The result records those cutoffs and reports after-cost profit, downside and forecast coverage. OMIE report issue times and the operator's scheduled D+1 forecasts provide availability proxies. [OMIE auction reports](https://www.omie.es/es/file-access-list?dir=Programa+total+negociado+en+mercado+en+el+mercado+diario&parents=%2FMercado+Diario%2F2.+Programas&realdir=pdbc_tot) · [ESIOS forecast publication schedule](https://www.esios.ree.es/es/previsiones-os?date=02-11-2026)

Run `python -m bess_optimizer.day_ahead_study --compare-shape-risk --output runs/day_ahead_shape_risk --solver highs` to test the 50% daily-shape correction with verified price history. Lagged auction prices require a report issued strictly before the evaluation gate. Training and calibration use complete days with results issued before their respective cutoffs. The shape correction shifts all nine quantiles together before recalibration. Thirty-two price paths sample the resulting daily rank patterns. The study compares the median schedule, CVaR on scenario profit, and CVaR on the profit difference against that same median schedule. Both risk objectives give 10% weight to the worst 10% of paths. The relative objective measures the risk of changing the schedule. Select `--test-end` and matching local market archives to extend the check. The Day-ahead study tab shows the shared forecast scores, after-cost profit and worst-day performance.

Run `python -m bess_optimizer.stack_study --solver highs` to replay the selected forecast and the current forecast with the same three intraday auction policies and a 2 MWh end-of-day scheduled charge tolerance. The August–October development period and the previously examined November 1–12 window appear separately in the Day-ahead study tab. The replay requires published imbalance prices in both directions for every tested interval. November 13–15 had day-ahead prices but lacked these inputs when tested. The report calculates a single all-auction hindsight benchmark per day for both policies, using the same benchmark definition as the sequential replay. It is an idealized reference with simpler inventory constraints.

For a paired comparison of any two recorded schedules, pass `--study runs/day_ahead_shape_risk --control "50% daily shape" --challenger "Verified-history daily shape"` (or choose a named risk policy) and write to a separate output folder. Use the same auction, gas and settlement files for both schedules.

Use `--compare-recent-shape --output runs/day_ahead_shape_recent` to test rolling recalibration of the same price model. Each decision uses up to 28 previous calendar days, with a minimum of ten complete cleared days confirmed before the gate. The offsets use 85% recent errors and 15% fixed calibration. With fewer than ten days, the fixed quantiles apply. Both policies sample identical daily rank patterns, so the scenario comparison isolates the change in calibration. The report records the actual issue cutoff and number of eligible prior days for every decision.

Use `--compare-spread-scale --output runs/day_ahead_shape_spreads` to also test the width of the within-day price shape. The multiplier uses the median ratio of realized to forecast daily interdecile spreads over the same confirmed dates. The calculation floors the forecast spread at €5/MWh, clips the ratio to 0.75–2.5, and moves 85% toward that ratio from 1. The adjustment preserves the forecast daily median and stretches or shrinks the price differences around it. The replay tests the adjusted median schedule with the same physical limits and costs.

The spread run also writes `day_ahead_price_gap_diagnostic.csv` and displays it in the Day-ahead study tab. The diagnostic supplies the realized daily median or the realized within-day price differences to the current 50% daily-shape schedule one at a time. It settles both schedules at actual prices. The two comparisons attribute sensitivity to different forecast errors and use hindsight.

Use `--compare-timing --output runs/day_ahead_timing` to test two LightGBM rankers for the cheapest and most expensive periods. Each confirmed delivery day is one training group. The labels are within-day price deciles and the rankers emphasize the first 16 quarter-hours on their respective sides of the curve. The candidate averages the new ranks with the existing forecast ranks and reorders the same day's forecast median prices. This holds the daily price level and spread fixed while changing their timing. The report compares after-cost profit and the observed price spread in the eight intervals selected at each end. Those eight-interval spreads are a forecast diagnostic. The battery replay applies the full power, energy, efficiency and settlement constraints. [LightGBM ranking parameters](https://lightgbm.readthedocs.io/en/stable/Parameters.html#lambdarank-truncation-level)

For the earlier timing check, add `--train-end 2026-02-28 --calibration-end 2026-04-30 --test-start 2026-05-01 --development-end 2026-05-31 --comparison-end 2026-06-30 --test-end 2026-07-15 --output runs/day_ahead_timing_early`. The ranking configuration stays fixed across both splits. The earlier split checks another set of delivery days with models fitted before those days.

Run `python -m bess_optimizer.day_ahead_horizon --start 2026-11-01 --end 2026-11-23 --study runs/day_ahead_shape_spreads --solver highs` to test carrying charge across midnight. Use the same `--auctions`, `--esios`, and `--gas` files that supplied the day-ahead study. All forecast policies use the verified price-shape forecast for the first delivery day. The rolling plans add a second day forecast built from calendar information and market prices already confirmed before the first day's auction. Each plan commits only the first day, carries its closing charge into the next solve, and restores the common starting charge on the last delivery day. Perfect foresight can carry charge across the same evaluation period. The ledger and Day-ahead study tab show after-cost simulated cash and end-of-day charge. This experiment covers day-ahead trading.

The aligned rolling plan adjusts the second-day price curve by the difference between the two models' medians for the first day. The forward model's own change between the two days is preserved. The optimizer records the correction in its decision ledger. Run against `runs/day_ahead_timing_early` with `--start 2026-06-01 --end 2026-06-30` and a separate output folder to check the same policy using the earlier training cutoff.

The charge-buffer comparison adds an overnight limit to the aligned rolling policy. It can move up or down by at most 25% of usable capacity from the starting charge level, within the battery's physical bounds. For the reference asset this gives a 10–30 MWh overnight range. Compare total profit and the worst-day cash average over the same start and finish. The worst-day cash metric includes the cost of buying energy that may be carried into the next day.

Add `--cash-guard-eur-per-mwh 12.5` to the horizon command and write to a separate folder to test a €500 first-day risk budget on the reference battery. The same charge range applies. The optimizer compares first-day cash with a day-ahead schedule that starts at the same charge and returns to the standard target. It limits the average shortfall in the worst 10% of 32 forecast scenarios. The scenarios use archived price history and recent calibration with a checked publication cutoff. The horizon ledger records the modeled cash shortfall used at each decision. The replay reserves the last day to reach the common end-of-window charge.

Run `python -m bess_optimizer.overnight_replay --hindsight-seconds 5 --solver highs` after preparing the November horizon report. It carries the day-ahead opening projection and closing commitment through the three intraday auctions. Each bid protects charge through arbitrary partial fills. The replay restores the committed target after the final continuous-market close, pricing any metered deviation at historical imbalance rates. It validates the charge handoff to the next delivery day. The optional hindsight benchmark keeps each policy's day-ahead position and overnight commitments fixed and uses realized intraday prices within the modeled execution caps. The daily report also values changes in carried charge at the second-day forecast median, adjusted for the recorded price-level correction, discharge efficiency and marginal export costs. The inventory mark shifts value between days and preserves total cash over the full evaluation window.

Pass `--cash-guard` and the separate cash-limit horizon folder to replay that plan through the intraday markets. Its limit applies at the day-ahead decision to forecast scenarios. The market results show realized simulated cash including subsequent trades and recovery.

Point `--horizon` at a contiguous August horizon report and add `--archive data/fresh/november24/trades_202608_with_prior.zip` to include timestamped continuous trades. The comparison requires the archive to cover every evaluated date. The Day-ahead study tab shows profit, worst-day cash, and the matched hindsight ceiling. The `reset` and `carry` subfolders retain the day-ahead and IDA1 ledgers with their charge endpoints. Use those subfolders as separate `--baseline` inputs to the reserve planner and reserve replay below. When replaying August continuous trading, also pass the matching subfolder as `--continuous-policy`. Recompute capacity offers and clearing for each schedule so the comparison accounts for different reserve headroom.

For the August 1–16 comparison, generate a horizon report ending August 16 and use `--recovery-quarters 8` when preparing both reserve plans. This matches the energy replay's late recovery window. After running both reserve replays with `--soc-feedback`, use `python -m bess_optimizer.overnight_reserve --reset runs/overnight_reserve_august_reset --carry runs/overnight_reserve_august_carry --output runs/overnight_replay_august`. The report pairs the same delivery date, historical utilization profile and within-quarter activation order. It tests whether each policy delivers and reaches its target. Cash uses days where both policies pass under both activation orders. The comparison measures incremental reserve cash against each policy's energy-only cash on the same dates, with the same charge endpoints. This accounts for energy carried across days when only a subset of reserve cases can be compared.

## Profit gap and coordination tests

Create the November paired comparison with `python -m bess_optimizer.stack_study --test-start 2026-11-01 --output runs/day_ahead_stack_november --solver highs`, then run:

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.gap_study --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --test quotes --output runs/auction_quotes_november --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --test inventory --terminal-error 4 --output runs/auction_inventory4_november --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --test tree --output runs/auction_tree_november --solver highs
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --test calibration --output runs/auction_calibration_november --solver highs
```

The Profit gap tab compares distinct hindsight tests. Supplying the true price at each gate keeps the existing risk rules, liquidity estimates, and simulated execution. The coordinated hindsight reference also knows realized market volumes and can plan orders together. It enforces battery limits after each stage, a balanced day-ahead schedule, the same interim terminal charge tolerance, and exact final charge. It assumes selected volumes clear and has no imbalance trades. The remaining difference from the original reference reflects its looser inventory constraints. These figures are diagnostic and should not be added together as potential gains.

The forward-planning test predicts later auction spreads before day-ahead using demand, renewable and calendar features. It uses earlier auction liquidity to cap possible future purchases and sales, assumes at most 2 MWh of gross trades per later auction, and charges a €10/MWh planning margin. Only the resulting day-ahead schedule enters the historical replay. The later bids still follow the existing sequential policy. The price limit test leaves the day-ahead schedule intact and uses the 75th price percentile for buys and the 25th percentile for sells. The charge tolerance test changes the maximum scheduled end-of-day SOC error. Its results compare profit, downside, and simulated imbalance volume to the existing 2 MWh policy. Results from these research tests do not change the default trading policy.

In the charge tolerance test, add `--volume-share 0.005` to run both policies with half the default share of market liquidity. Save it to a separate output folder. The Profit gap tab also lets you add an assumed cost per MWh of imbalance to each policy and compare net profit and downside again.

For sequential coordination, use `--test recourse` with its own output folder. Before IDA1 and IDA2, the test uses six jointly sampled paths for that auction and the following one. Both forecasts use information available at the earlier gate. The policy can keep, halve or skip the original order. The simulated later decision can react to earlier fills. Equal fills reuse the same quote without access to the future clearing price. The projections assume the earlier results arrive on time. The realized replay still skips the next bid if it cannot verify the previous result. These choices are compared after fees, wear and an adverse cost for correcting charge.

The `--test tree` policy optimizes bid sizes at IDA1 and IDA2 in a Pyomo model covering the remaining auctions. The LightGBM forecasts at each solve use information available at that gate. Eight price paths share sampled calibration dates across auctions. Later order quantities can differ across branches formed by previously cleared prices. Paths sharing an observation history share the same order, and the replay submits only the order chosen for the current gate. The model applies CVaR to scenario profit after costs and uses a conservative SOC bound to protect against arbitrary partial fills of each submitted order. It reuses forecast-based quote prices, estimates acceptance from price and historical liquidity, and rounds submitted sizes to 0.1 MW. Compare against the current policy and the hindsight reference with the same day-ahead schedule and interim charge limits. The hindsight reference assumes its selected volume clears and requires a balanced final schedule.

Run `python -m bess_optimizer.auction_quote_study --solver highs --start 2026-08-01 --end 2026-08-16` to compare fixed limits with joint optimization of quantities and limits. The fixed choices use the median forecast and its existing bid offset. The optimizer can use an additional matched buy and sell quantile at each interval with forecast acceptance levels of 25%, 75%, or 90%. It selects at most one order per interval, with its size and limit chosen together using forecast cash and CVaR. Both strategies share the same day-ahead position, charge limits, liquidity, 0.1 MW increments, and settlement. Set `--quote-seconds` to change the default five-second solver budget per auction. The policy can use a feasible bid found within that time. If it finds no feasible bid, it solves the fixed-limit policy. The report records solver outcomes and compares both strategies with a common hindsight ceiling using the same available bid limits and volumes. The ceiling allows fractional lots and knows future prices, fills, and late adjustment prices. Use `--baseline runs/auction_stack_november_inventory_cap --output runs/auction_quote_study_november` for the November comparison. Pass `--curve-data data/fresh/auction_curves_narrow.csv` and a separate output to check the effect of a €0.25/MWh curve-depth cap. An existing day-ahead stack study can also supply the starting schedule. The Profit gap tab shows profit, average profit on the worst 10% of days, and the gap to the ceiling. The bid ledger records cleared quantities, limits, and decision gates. Use `--adaptive-quotes` on `auction_stack` to carry this bidding policy into later replays.

Fixed limits remain the default. On November 13–23, 2026, adaptive limits reduced total simulated profit by €81 under the standard fill assumptions and by €203 when fills were capped using the €0.25/MWh curve-depth test.

Run `python -m bess_optimizer.coordination_study --test day-ahead-tree --output runs/day_ahead_tree_november --solver highs` to optimize the same day-ahead commitment across eight shared paths for day-ahead and all three auctions. The intraday spread models use earlier confirmed results and operator forecasts available by day-ahead. Forecast prices, quotes and historical volume estimates enter the plan. During replay, only the day-ahead position is carried forward. Each intraday auction sizes its own orders again with the information then available. Compare the result with the existing price-shape schedule, a schedule with the same day-ahead scenarios and CVaR, and balanced auction hindsight. The latter uses realized prices and market volumes, assumes its chosen quantities clear, and settles without imbalance. Set `--planning-seconds` for each day-ahead solve. The replay uses the scenario control if the solver fails to find a feasible improvement within that budget. The report records solver outcomes and forecast cutoffs, and `day_ahead_schedules.csv` records both scenario-based commitments.

Use `--test calibration` to compare fixed and recent calibration on identical auction policies. The recent variant adjusts the nine quantiles using errors from the previous 28 calendar days. It requires ten complete auction days outside the model’s training period. Every retained day must have a report issue time for every eligible product strictly before the current gate. Errors are scaled by forecast uncertainty, with a €5/MWh floor for the width of the middle 80% range. The variant applies 85% of the estimated correction to that range and the other quantiles. The forecast table shows coverage, width and loss alongside realized profit after simulated costs. The `price_forecasts.csv` ledger records the estimates, gates and reported outcomes by delivery interval. OMIE volume report issue times serve as publication proxies. Pass `--curve-data data/fresh/auction_curves_narrow.csv` to test both policies under the same tighter execution-volume assumption. Use `--auction-calibration recent` on the sequential `auction_stack` command to replay this variant directly.

To stress-test execution against published OMIE curves, run:

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.auction_curves --start 2026-11-01 --end 2026-11-12
.\.venv\Scripts\python.exe -m bess_optimizer.coordination_study --test curve --output runs/auction_curve4_november --solver highs
```

This test caps simulated fills using the volume of simple offers within €1/MWh on each side of the observed clearing price, excluding offers at the clearing price itself. These order curves are published after clearing and enter only the simulated execution, after orders are sized. Spain-only volumes are used when OMIE separates the markets. The coupled curves combine Spain and Portugal. This volume proxy excludes block orders and cannot establish actual fills, price impact or allocation priority. The curve importer currently supports days with 96 delivery intervals. [OMIE curve archive](https://www.omie.es/en/file-access-list?dir=Aggregate+supply+and+demand+curves+of+intraday+auction+market&parents=%2FIntraday+Auction+Market%2F3.+Curves&realdir=curva_pibc)

For a new holdout, refresh the source exports and merge them with `python -m bess_optimizer.extend_data`. Pass `--replace-from YYYY-MM-DD` when the new exports start on a delivery date already in the archive. They must extend through the end of the previous exports. Run `python -m bess_optimizer.fresh_validation --start 2026-11-13 --end 2026-11-23 --solver highs` with the refreshed `--auctions`, `--esios`, and `--gas` files. The command reports missing data per day and stops the replay window at the first incomplete date. It reruns the fixed forecast and compares charge tolerance, joint bid sizing, adaptive bid limits, day-ahead planning, and recent price calibration. The results appear under `runs/fresh_validation`. Add `--check-only` to see coverage without running the optimizers.

## Continuous market recovery

Download `trades_202608.zip` from the OMIE transaction archive and save it under `data/raw/continuous/`. Run `python -m bess_optimizer.continuous --solver highs`. The replay covers only delivery dates included in the archive and compares each against the corresponding auction-only result. It places short-lived limit orders for the final four quarter-hours using the known auction position, day-ahead price and physical battery headroom. Only timestamped trades in the order window, with both parties in the Spanish bidding zone and a price beyond the execution buffer, can contribute to a simulated fill. The fill cap is 1% of qualifying volume and settlement uses the order's own limit. Orders were simulated from 17:00 to 17:55 Madrid time across the four contracts, away from either gate regime. [OMIE transaction archive](https://www.omie.es/en/file-access-list?dir=Transacciones+realizadas+en+el+mercado+intradiario+continuo&parents=%2FMercado+Intradiario+Continuo%2F2.+Programas&realdir=trades)

Transaction prints establish that a trade occurred and show its time and price. They do not establish order-book queue position, bid–ask depth or whether a new order would have executed. Compare the sensitivity to `--limit-buffer`, `--slippage` and `--share` before relying on a continuous recovery policy. Residual inventory is modeled with ESIOS imbalance settlement even when a continuous order fails. The model needs an approved way to manage residual energy before use in live dispatch. [OMIE market description](https://www.omie.es/es/mercado-de-electricidad)

Use `--near-gate` to replay the final four recovery orders in consecutive ten-minute windows before their continuous close. Each window ends before the next order, so later decisions can incorporate earlier simulated fills. The pre-September 23, 2026 calendar closes the hour’s contracts together. The later calendar closes each quarter-hour contract one hour before delivery. The cutoff represents the normal timetable. A production replay also needs exchange outage and order-receipt records. [2025 CNMC timetable](https://www.boe.es/buscar/doc.php?id=BOE-A-2025-4908) · [2026 CNMC timetable](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17570) · [OMIE rollout notice](https://www.omie.es/sites/default/files/2026-08/instruccion-4-2026-puesta-en-funcionamiento-de-la-negociacion-del-mercado-intradiario-continuo-en-96-rondas.pdf)

Run `python -m bess_optimizer.rolling_continuous --solver highs` for the August 1–16 comparison. It replays the same day-ahead commitment and auction models with auctions alone and with two continuous trading policies. Both continuous policies estimate liquidity and price dispersion from the previous hour of timestamped trades. One centers the price estimate on the cleared day-ahead price. The other uses the prices of recent trades for that contract. Every 30 minutes, the solver can bid on contracts delivering within four hours. Orders expire before the next decision, next auction, or applicable contract close. After an auction, it waits for confirmed positions and fresh trade observations before quoting again. The auction and continuous policies use the same recovery rule and can correct terminal charge after the last continuous close.

The comparison uses the simulated order limit as the fill price. By default, modeled fills use 1% of qualifying Spain-to-Spain volume and a €2/MWh price buffer. The replay reads trades for each delivery day from both the current and preceding OMIE session files when available. The run records dates where the preceding file is missing. Independent verification requires the feed receipt times and actual order and fill records. Date-only records and ambiguous clock-change times are excluded. The run saves every order and its latest price observation in `orders.csv`. The dashboard uses the auctions-only replay for the profit comparison. Select a different replay with `--baseline` and `--archive`, or narrow the tested dates with `--start` and `--end`. [OMIE public file format](https://www.omie.es/sites/default/files/2025-09/formato_ficheros_inf_pub_137_1.pdf)

Run `python -m bess_optimizer.five_market_benchmark --solver highs --time-limit 12 --fractional-lots` to compare that replay against hindsight on identical August delivery dates and the same trade archive. One benchmark keeps the replay's day-ahead schedule. The other can plan the day-ahead schedule and all later trades together. Both use the replay's quote prices, order size caps, transaction timing and trading fees. They enforce the realized schedule's power, inventory and terminal charge limits after each trading window. Hindsight can select which modeled orders to fill and time a one-direction charge correction after the last market close. It needs to handle only the realized fill outcomes. The Profit gap tab reports certified profit ceilings under these assumptions. The time limit applies to each solve. Allow more solve time for a tighter ceiling. Omit `--fractional-lots` to require the actual lot increment. With divisible lots enabled, the report's `*_feasible_eur` values describe solutions to the relaxed model.

OMIE can extend the monthly files as additional sessions become public. Save each revision at a separate path to reproduce earlier reports. Pass the same `--archive` to `rolling_continuous` and `five_market_benchmark`. The benchmark checks the archive hash against the replay. When the solver has a range for the five-market hindsight result, the Profit gap tab shows the gap implied by the best solution found and by its upper bound.

## Balancing forecasts and physical reserve

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.balancing download --start 2025-10-01 --end 2026-11-12
.\.venv\Scripts\python.exe -m bess_optimizer.balancing forecast
```

The Balancing tab shows calibrated price and activation quantiles, observed coverage, and the battery's physical up/down headroom for an isolated 15-minute activation. Published day-ahead reports must precede the forecast decision to supply lagged prices. The indicators describe the system. mFRR prices refer to scheduled activation. Asset-level awards, control performance and settlement verification require qualification and unit records. [Red Eléctrica qualification process](https://www.ree.es/es/clientes/generador/participacion-en-servicios-de-balance/como-participar-en-los-servicios-de-balance)

Run `python -m bess_optimizer.reserve --solver highs` after preparing `runs/auction_stack_november_inventory_cap` with a 2 MWh terminal margin and running the balancing forecast. The planner uses the day-ahead and first intraday auction position when its publication is verifiable before the typical 16:00 Madrid reserve cutoff. Each solution allocates upward and downward reserve in 1 MW increments, weighted by the forecast reserve prices. It protects the existing energy schedule against one full activation of up to 15, 30 or 60 minutes in either direction, beginning at any quarter-hour on that delivery day. It checks power and charge through all remaining intervals and allows the ending charge to differ by at most 2 MWh by default. The longer durations are engineering stress cases. The comparison assumes one burst and a fixed energy schedule for the delivery day. Repeat activations, cross-day carryover and later trades need a rolling reserve-aware dispatch. The numbers are capacity estimates. The auction replay excludes reserve and activation revenues. [Reserve bid validation](https://api.esios.ree.es/documents/2399/download?locale=en) · [Reserve gate and settlement rules](https://www.boe.es/eli/es/res/2026/07/30/(4))

Use `--max-up-mw` and `--max-down-mw` for the qualified power at the site. The reference run uses the rated battery power as the cap in each direction. Use `--allow-mode-switch` for assets qualified to reverse between charging and discharging during activation. `--terminal-margin` sets the permitted difference from starting charge. The daily ledger records the minimum physical and terminal charge margins from the independent activation replay.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.reserve --solver highs --recovery-quarters 5 --output runs/reserve_recovery_november
.\.venv\Scripts\python.exe -m bess_optimizer.reserve_replay --solver highs --market-prices runs/balancing_november/intervals.csv
```

This test treats every modeled reserve offer as an award. It compares energy profit on the same dates with and without reserve protection at IDA2 and IDA3. When sizing an energy order, the optimizer preserves awarded power and charge even with partial fills and one full activation burst. The final 75 minutes stay free of reserve so the battery can restore charge. The replay prices the extra recovery energy at historical imbalance rates and applies metered charges and wear. Capacity and activation payments require separate unit records. The same reserve constraints are available to continuous order sizing. The November replay uses auctions because the local November inputs lack complete continuous trade records. [Reserve and imbalance settlement rules](https://www.boe.es/eli/es/res/2026/07/30/(4))

With `--market-prices`, the report also values full modeled reserve awards at the public up and down capacity prices. It tests the most costly modeled activation on each matched day and assumes zero activation payment. The break-even receipts include lost energy trading profit and the increase in metered expenses and imbalance cash cost relative to the protected schedule's dispatch with no activation. The report lists excluded dates when public reserve prices are incomplete. The comparison is conditional on modeled awards and carries no unit settlement evidence. `energy_only_control.csv` stores the interval-level control used in the replay.

### Replay capacity awards against public offer curves

Install `.[analysis,afrr]` for the legacy Red Eléctrica XLS files. With `ESIOS_API_KEY` available, run:

```powershell
python -m bess_optimizer.afrr_public download --start 2026-08-01 --end 2026-08-16
$afrrData = 'data/fresh/day_ahead_study'
python -m bess_optimizer.balancing forecast --baseline runs/auction_stack_development_inventory_cap --start 2026-08-01 --end 2026-08-16 --output runs/balancing_august `
  --auctions "$afrrData/omie_combined.csv" --esios "$afrrData/esios_combined.csv" --gas "$afrrData/mibgas_combined.csv"
python -m bess_optimizer.reserve --solver highs --baseline runs/auction_stack_development_inventory_cap --forecast runs/balancing_august `
  --auctions "$afrrData/omie_combined.csv" --recovery-quarters 5 --output runs/reserve_recovery_august
$afrrCurveFiles = @(Get-ChildItem data/afrr_public -Filter 'afrr_curves_*.xls' | Select-Object -ExpandProperty FullName)
$afrrClosingFiles = @(Get-ChildItem data/afrr_public -Filter 'afrr_closing_*.xml' | Select-Object -ExpandProperty FullName)
python -m bess_optimizer.afrr_public replay --curves $afrrCurveFiles --closing $afrrClosingFiles --offers runs/reserve_recovery_august/reserve_intervals.csv --forecast runs/balancing_august/intervals.csv
python -m bess_optimizer.reserve_replay --solver highs --baseline runs/auction_stack_development_inventory_cap --reserve runs/reserve_recovery_august `
  --capacity-awards runs/afrr_public_august/capacity_awards.csv --output runs/reserve_replay_august `
  --provider-activations runs/afrr_public_august/activation_by_provider.csv `
  --auctions "$afrrData/omie_combined.csv" --esios "$afrrData/esios_combined.csv" --gas "$afrrData/mibgas_combined.csv"
```

The capacity replay reconstructs the observed historical marginal price from public offers and assigned MW before inserting the reference battery's divisible bid. The bid uses a price forecast available before the reserve deadline. The simulator holds total awarded MW fixed, shares tied offers in proportion to volume, and recalculates the marginal price. This represents a small entrant under the observed awarded volume. The system operator can change the assigned total within its procurement rules. Conflicting clears, missing records or offer flags exclude the delivery day if they affect a submitted reserve bid. The later energy replay protects only the simulated awards and tests charge recovery with zero activation payment. [Red Eléctrica reserve allocation method](https://api.esios.ree.es/documents/2399/download?locale=en)

With `--provider-activations`, the replay also tests every complete historical daily activation profile with the same number of quarter-hours as the delivery day. It divides settled provider activation by public awarded capacity in each direction and applies that utilization to the modeled award. When the two fractions sum above one, it scales both proportionally and reports the count. The test processes charging and discharging separately within each quarter-hour, trying both orders, and tracks the battery throughout the day. The last five reserve-free intervals recover charge using the scheduled energy and the reachable terminal charge target. The simulated payments use directional volume-weighted prices. The replay records missed activation, residual energy deviations, terminal charge error and costs. It reports a margin above energy-only trading for fully delivered and recovered paths. `activation_replay_cases.csv` contains each tested case and `activation_replay_intervals.csv` contains the same-day meter and settlement calculations. The operator issues unit instructions from energy bids and measures performance using control signals and telemetry. The public data replay represents a utilization sensitivity and requires unit records for actual execution, penalties and cash reconciliation. [Red Eléctrica secondary regulation procedure](https://www.ree.es/sites/default/files/2024-11/PO_7_2_BOE-A-2024-11535.pdf)

To compare the larger bids sized for 15 or 30 minutes, pass `--minutes 15` or `--minutes 30` to both replay commands. Write the public replays to `runs/afrr_public_august_15m` or `runs/afrr_public_august_30m` and use their corresponding `capacity_awards.csv`. Keep the same `--provider-activations` file. Write the energy replays to `runs/reserve_replay_august_15m` or `runs/reserve_replay_august_30m` to make them available in the Balancing tab.

For the November holdout, use the public system activation volumes and prices with `--system-activations data/balancing.csv` when the historical provider closing files are unavailable. That path uses only full days with public awards, activation volumes and every price needed for an active direction. Prepare `runs/reserve_recovery_november` and `runs/balancing_november` before running the holdout:

```powershell
python -m bess_optimizer.afrr_public download --start 2026-11-01 --end 2026-11-12 --output data/afrr_public_november
$afrrCurveFiles = @(Get-ChildItem data/afrr_public_november -Filter 'afrr_curves_*.xls' | Select-Object -ExpandProperty FullName)
python -m bess_optimizer.afrr_public replay --curves $afrrCurveFiles --offers runs/reserve_recovery_november/reserve_intervals.csv `
  --forecast runs/balancing_november/intervals.csv --minutes 15 --output runs/afrr_public_november_15m
python -m bess_optimizer.reserve_replay --solver highs --minutes 15 --capacity-awards runs/afrr_public_november_15m/capacity_awards.csv `
  --system-activations data/balancing.csv --output runs/reserve_replay_november_15m
```

### Combine continuous trading and balancing reserve

Run the August 15-minute reserve replay with the timestamped continuous trade archive and the previously saved rolling policy.

```powershell
$afrrData = 'data/fresh/day_ahead_study'
python -m bess_optimizer.reserve_replay --solver highs --baseline runs/auction_stack_development_inventory_cap `
  --reserve runs/reserve_recovery_august --minutes 15 --capacity-awards runs/afrr_public_august_15m/capacity_awards.csv `
  --provider-activations runs/afrr_public_august/activation_by_provider.csv `
  --continuous-archive data/raw/continuous/trades_202608.zip --continuous-policy runs/rolling_continuous_august `
  --output runs/combined_reserve_august --hindsight-seconds 18 `
  --auctions "$afrrData/omie_combined.csv" --esios "$afrrData/esios_combined.csv" --gas "$afrrData/mibgas_combined.csv"
```

Both policies start from the same committed day-ahead and IDA1 schedule. The reserve policy protects the cleared awards in later auctions and continuous orders and waits until the normal prior-day 16:30 Madrid award publication time. This models publication timing where the historical receipt timestamp is unavailable. Both policies use the same charge recovery window after the last continuous close. `continuous_orders.csv` records the prices visible at each decision and the subsequent modeled fills. The replay applies repeated activations to the final energy schedule for a physical and economic stress test. Trading decisions during delivery still use the scheduled charge and single-burst reserve protection. [Red Eléctrica scheduling procedure](https://www.ree.es/sites/default/files/2025-07/BOE-A-2025-13076.pdf)

The optional hindsight comparison holds the initial energy schedule and awarded reserve fixed. It uses the same public fill assumptions, market timing, charge and discharge limits, and modeled same-day activation and cash. It enforces reserve power headroom after later trades and exact charge at the end of delivery. It optimizes for the realized fill and activation path using divisible lots and one-way charge recovery in the reserved window. The solver reports a certified ceiling and the best feasible profit it found, with the observed policy as a floor. Days with missing or physically undelivered activations or recovery in both directions are excluded and listed. Results are in `fixed_award_hindsight.csv` and the Balancing tab.

Add `--soc-feedback` to compare the same-day strategies when later trades can use updated battery charge. Use `--output runs/combined_reserve_feedback_august` with the August command, or `--output runs/reserve_feedback_november` with the November auction command. The replay reconstructs charge from completed quarter-hours and their modeled activations. The planner sees a quarter's charge only after the quarter ends. It carries forward committed trades and protects open awards against a future full call. If the revised charge leaves the existing position outside the reserve envelope, the replay records the condition and suspends new orders at that decision. An order can fail to fill, so the charge check cannot rely on it to restore feasibility. The profit comparison uses days when both approaches deliver and restore charge under both modeled activation orders. `soc_feedback_decisions.csv` records charge observations and checks. `soc_feedback_intervals.csv` records modeled metering and cash. Live use requires site telemetry and procedures for corrective trading or requesting a reserve reduction.

Add `--corrective-trades` alongside `--soc-feedback` to compare corrective bids with suspending bids after a charge alert. Write the August or November results to `runs/corrective_trades_august` or `runs/corrective_trades_november` for the Balancing tab. Corrective bids use the same eligible contracts, price limits, and volume estimates as ordinary orders. Any combination of fills must preserve power and leave every charge limit at least as well protected as it was before the orders. The optimizer gives priority to reducing the remaining forecast charge violations, then uses the fewest lots and favors cheaper execution for equally effective repairs. The decision ledger records submissions, actual modeled fills, and whether those fills restored the projected margin at the original charge reading. Unfilled bids leave the existing alert in place. The case ledger compares profit on paired days where both policies delivered all modeled calls and recovered charge.

Use `--cost-aware-correction` in place of `--corrective-trades` to distinguish delivery risk from the planning buffer. Write the comparison to `runs/cost_aware_joint_august` or `runs/cost_aware_correction_november`. When battery limits or reachability of the final charge target are at risk, the policy first seeks a feasible correction to those physical limits. When only the planning buffer is breached, an early correction needs a positive risk-adjusted gain versus waiting. The late price estimate adds the median signed spread from 31 through three days before delivery to the known day-ahead price for each recovery quarter. Buffer-only quotes require at least ten earlier prices for each recovery quarter and side. The cash comparison values the proposed orders together across the same fill paths, including trading and metering charges, model wear, and signed imbalance payments. It assumes no further activations when pricing the cash difference. The order limits preserve reserve headroom for a future full call and any independent partial fills. The same final charge target applies in all comparisons.

The closing importer preserves the issue time, activated energy and effective directional energy prices by provider. `activation_by_provider.csv` computes pre-penalty activation cash and the report compares aggregated provider quantities with the public system indicators. Provider records describe an aggregate participant. Unit meter and settlement data are needed for asset-level profit verification. [Red Eléctrica archive catalog](https://api.esios.ree.es/doc/archive/getting_a_list_of_archives_by_date.html)

## Commercial validation

The public ESIOS terms expressly prohibit commercial use of the site data and services. Before selling or operating the product commercially, verify whether a separate agreement covers the intended use or substitute an appropriately licensed feed. The replay commands accept local input files through `--auctions`, `--esios`, `--gas`, and the balancing command's `--data`. Keep downloaded archives, forecasts trained on research data, and research results out of customer distributions until the applicable rights are confirmed. OMIE's public information terms condition use on preservation of the original content. Review MIBGAS's terms separately for any gas feed used in the product. [ESIOS terms](https://www.esios.ree.es/es/aviso-legal-y-politica-de-privacidad) · [OMIE terms](https://www.omie.es/index.php/es/aviso-legal) · [MIBGAS terms](https://www.mibgas.es/en/cccontent/legal-notice)

Before live use, map the connection and metering arrangement to the applicable charges, taxes and exemptions. Obtain actual market and balance-responsible-party settlement files and verify modeled fills, import/export fees and cash flows. Configure wear from the battery's warranty or measured degradation and test against longer, untouched periods that include high volatility and outages. The reference €5/MWh wear cost is a throughput approximation. LSMC remains outside this version pending evidence that it improves an independent replay. [Spanish network toll methodology](https://www.boe.es/buscar/doc.php?id=BOE-A-2020-1066) · [Flexible access and storage exemptions](https://www.boe.es/buscar/doc.php?id=BOE-A-2026-17571)

### Verify simulated intraday fills against an operator record

Normalize the operator’s order history and trade settlement for one asset into a CSV with `market,delivery_utc,submitted_mw,limit_eur_mwh,filled_mwh,trade_eur,fee_eur`. Include every submitted order, including those with zero fills. Use signed volumes and trade cash, with positive for sales and negative for purchases at positive prices. Fees are positive charges. Each delivery timestamp must have a UTC offset. Supply one order per auction and delivery interval to match this replay’s bid structure.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.reconcile_execution `
  --model runs/day_ahead_stack_november/dispatch.csv --strategy '50% daily shape' `
  --stage 'Day-ahead + IDA1 + IDA2 + IDA3' --orders data/operator_orders.csv --output runs/execution_audit
```

The audit compares fill and trade cash only when the submitted volume, direction, limit, auction and delivery interval match. It reports missing and different orders separately.

For rolling continuous trading, use the replay's `orders.csv`. Replace the operator CSV's `market` field with `decision_utc,expiry_utc`. Use the decision timestamp recorded by the strategy and retain the expiry sent with the order. Sum all partial fills and their cash and fees into one row per order. Include zero-fill orders; the audit compares a fill only when the decision, contract, size, quote and expiry match.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.reconcile_execution --continuous `
  --model runs/rolling_continuous_august/orders.csv --strategy 'Continuous trading with recent prices' `
  --orders data/operator_continuous_orders.csv --output runs/continuous_execution_audit
```

### Verify metered charges against a settlement statement

For one asset and settlement revision, normalize the final schedule, meter readings and statement to one row per quarter-hour. Include `delivery_utc,scheduled_mwh,imported_mwh,exported_mwh,deviation_mwh,imbalance_eur,grid_charge_eur,energy_tax_eur,final_import_fee_eur`. Use offset-aware timestamps, nonnegative meter volumes, and positive signed schedule for net export. `deviation_mwh` is the deviation used by the operator, positive for overdelivery. Use positive cash for imbalance credits and positive values for charges. Enter zero when a confirmed charge was absent. Include only per-energy charges with the same billing scope as the asset configuration and keep fixed charges, balancing payments and unrelated portfolio allocations outside these fields. Enter only taxes borne by the asset on this basis.

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.reconcile_settlement `
  --statement data/operator_settlements.csv --prices data/fresh/esios_combined.csv `
  --settings runs/auction_stack_november/run.json --output runs/settlement_audit
```

Use the imbalance prices from the same settlement revision and saved settings with the applicable rates. The comparison applies the optimizer's settlement calculation to the actual meter and schedule, flags cash differences by charge type, and reports the deviation volume difference separately. The summary shows signed differences, total absolute errors and gaps in the input period. A discrepancy can reflect a different billing basis, a portfolio adjustment or a rate mismatch. Confirm the cause against the original statement.

### Verify actual aFRR payments and compare profit

Use the same single-asset statement and add `settled_reserve_up_mw,settled_reserve_down_mw,settled_activation_up_mwh,settled_activation_down_mwh,energy_market_eur,imbalance_adjustment_mwh,reserve_eur,activation_eur,afrr_penalties_eur`. Use nonnegative quantities for each direction, signed settlement cash and positive penalty debits. Enter reserve and activation cash before the separately recorded penalties. `energy_market_eur` is the energy trading cash after trading fees. `imbalance_adjustment_mwh` is the signed balancing adjustment used in the operator's imbalance reference, positive for an upward adjustment. `scheduled_mwh` is the energy-market schedule before that adjustment. The audit uses actual penalty line items and estimates wear from metered export.

In the same pricing CSV, add `reserve_up_eur_mw,reserve_down_eur_mw,activation_up_eur_mwh,activation_down_eur_mwh` with the applicable capacity price for the interval and the unit's effective directional activation rates. Use the same settlement revision as the volume and cash fields. The calculation takes reserve capacity payments as MW times the applicable €/MW, and activation cash as up MWh times its price less down MWh times its price. The balancing adjustment affects metered deviation. The scheduled import fee continues to use the energy-market schedule. [Official aFRR capacity and activation settlement formulas](https://www.boe.es/eli/es/res/2026/07/30/(4))

```powershell
.\.venv\Scripts\python.exe -m bess_optimizer.reconcile_settlement --afrr `
  --statement data/operator_afrr_statement.csv --prices data/operator_afrr_rates.csv `
  --settings runs/auction_stack_november_inventory_cap/run.json `
  --counterfactual runs/reserve_replay_november/energy_only_control.csv --output runs/afrr_settlement_audit
```

Supply `--counterfactual` only when its asset, market dates and modeled cost settings match the statement. The audit compares complete Madrid delivery days and reports unmatched days separately. It uses the observed cash, adjusted imbalance and modeled wear to show actual profit relative to the energy-only control and calculate the balancing payments needed to break even. The marginal public aFRR activation series is a system statistic. The weighted rates in the audit must apply to the provider and period being reconciled. [Red Eléctrica service settlement guide](https://api.esios.ree.es/documents/2399/download?locale=en)
